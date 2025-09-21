"""
This script provides a skeleton for reconstructing the 3D positions of your
LEDs using 3D Gaussian Splatting (3DGS).

It is set up to run with MOCK DATA, allowing you to test the training
pipeline. You will need to replace the `load_colmap_or_iphone_data` function
with your own data loader that provides the data in the same format.
"""

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import math
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image
import tyro  # For simple command-line argument parsing
from tqdm import tqdm  # For a nice progress bar
from scipy.spatial import KDTree # For initializing scales
import collections
from plyfile import PlyData, PlyElement

# --- Import our new helper functions ---
import vcvl_data_loader as data_loader
import vcvl_util as util

# Import the gsplat functions
from gsplat.project_gaussians import _ProjectGaussians
from gsplat.rasterize import _RasterizeGaussians


# --- Helper Functions ---

def inverse_sigmoid(x):
    """
    Inverse of the sigmoid function.
    Used to initialize parameters that will be passed through a sigmoid.
    """
    return torch.log(x / (1 - x))

# --- NEW FULL PLY SAVING FUNCTION ---

def construct_list_of_attributes(max_sh_degree):
    """
    Creates the attribute list for the PLY file header.
    This matches the original 3DGS format.
    """
    l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
    # Add DC color components (f_dc_0, f_dc_1, f_dc_2)
    for i in range(3):
        l.append('f_dc_{}'.format(i))
    # Add the "rest" SH components
    for i in range(1, (max_sh_degree + 1) ** 2):
        for j in range(3):
            l.append('f_rest_{}'.format((i-1)*3 + j))
            
    l.append('opacity')
    for i in range(3):
        l.append('scale_{}'.format(i))
    for i in range(4):
        l.append('rot_{}'.format(i))
    return l

def save_ply(model: 'GaussianModel', path: str):
    """
    Saves the Gaussian model in the full 3DGS PLY format.
    """
    print(f"Saving optimized PLY in 3DGS format to {path}...")
    
    # Define the max SH degree (for compatibility).
    # Our model only uses degree 0 (DC), but we save slots for degree 3.
    max_sh_degree = 3
    
    # Get all parameters from the model
    xyz = model.means3d.detach().cpu().numpy()
    normals = np.zeros_like(xyz) # Normals are not used
    
    # --- Colors (Spherical Harmonics) ---
    # Get our optimized logit RGB colors
    rgbs_logits = model.rgbs.detach()
    # Convert from 0-1 RGB to SH DC component
    # C0 = 0.28209479177387814
    # SH_DC = (RGB - 0.5) / C0
    rgbs_01 = torch.sigmoid(rgbs_logits).cpu().numpy()
    f_dc = (rgbs_01 - 0.5) / 0.28209479177387814
    f_dc = f_dc.reshape((f_dc.shape[0], 3, 1)) # (N, 3, 1)
    
    # Create empty "rest" SH components
    num_points = xyz.shape[0]
    sh_rest_count = (max_sh_degree + 1) ** 2 - 1
    f_rest = np.zeros((num_points, sh_rest_count, 3)) # (N, 15, 3)

    # Flatten for saving
    f_dc = f_dc.reshape((num_points, -1))     # (N, 3)
    f_rest = f_rest.reshape((num_points, -1)) # (N, 45)

    # --- Opacity, Scale, Rotation ---
    # Save the raw optimized parameters (logits / logs)
    opacities = model.opacities.detach().cpu().numpy()
    scales = model.scales.detach().cpu().numpy()
    rotations = model.quats.detach().cpu().numpy()

    # --- Create Structured Array ---
    dtype_full = [(attribute, 'f4') for attribute in construct_list_of_attributes(max_sh_degree)]
    
    elements = np.empty(num_points, dtype=dtype_full)
    attributes = np.concatenate((
        xyz,
        normals,
        f_dc,
        f_rest,
        opacities,
        scales,
        rotations
    ), axis=1)
    
    elements[:] = list(map(tuple, attributes))

    # --- Write PLY File ---
    el = PlyElement.describe(elements, 'vertex')
    with open(path, 'wb') as f:
        PlyData([el]).write(f)
        
    print(f"Successfully saved 3DGS PLY to {path}.")

# --- Data Loading ---

def load_colmap_or_iphone_data(data_dir: Path, image_dir: Path, debug: bool=False):
    """
    *** YOUR IMPLEMENTATION GOES HERE ***

    This function needs to parse your data from COLMAP or an iPhone scanning app
    and return it in the specified format.
    """
    if debug:
        print("Debug mode. Using MOCK data.")
        return load_mock_data(image_dir)
    
    print("Loading data from:", data_dir)

    # 1. Load the binary/text COLMAP files
    cameras = data_loader.read_cameras_binary(data_dir / "sparse" / "0" / "cameras.bin")
    images = data_loader.read_images_binary(data_dir / "sparse" / "0" / "images.bin")
    points3D = data_loader.read_points3D_binary(data_dir / "sparse" / "0" / "points3D.bin")
    
    # 2. Create the initial point cloud
    initial_points_list = []
    initial_colors_list = []
    for pid, point in points3D.items():
        initial_points_list.append(point.xyz)
        initial_colors_list.append(point.rgb)
    initial_points = np.array(initial_points_list)
    initial_colors = np.array(initial_colors_list) # Shape (N, 3), 0-255

    # 3. Create the 'camera_data' list
    camera_data_list = []
    znear, zfar = 0.01, 100.0

    for image in images.values():
        # Get the corresponding Camera object
        camera = cameras[image.camera_id]
        
        # --- Get Intrinsics ---
        if camera.model == "SIMPLE_PINHOLE":
            fx, fy = camera.params[0], camera.params[0]
            cx, cy = camera.params[1], camera.params[2]
        elif camera.model == "PINHOLE":
            fx, fy = camera.params[0], camera.params[1]
            cx, cy = camera.params[2], camera.params[3]
        else:
            print(f"Unsupported camera model: {camera.model}")
            continue
            
        width, height = camera.width, camera.height
        
        # --- Get View Matrix (World-to-Camera) ---
        # qvec (w,x,y,z) -> 3x3 R
        R = image.qvec2rotmat() 
        # tvec (x,y,z)
        t = image.tvec
        # Build 4x4 view matrix
        view_matrix = util.getWorld2ViewMatrix(R, t)

        # --- Get Projection Matrix ---
        FovX = util.focal2fov(fx, width)
        FovY = util.focal2fov(fy, height)
        projection_matrix = util.getProjectionMatrix(znear, zfar, FovX, FovY)
 
        # --- Load Ground Truth Image ---
        image_path = image_dir / image.name
        pil_image = Image.open(image_path)
        resized_image_PIL = pil_image.resize((width, height)) # Ensure size matches
        gt_image_np = np.array(resized_image_PIL) / 255.0
        # Keep as (H, W, 3)
        gt_image = torch.from_numpy(gt_image_np[:, :, :3]) # Use first 3 channels
        camera_data_list.append({
            'gt_image': gt_image.float(),
            'viewmat': view_matrix.float(),
            'projmat': projection_matrix.float(),
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
            'height': height, 'width': width
        })

    return initial_points, initial_colors, camera_data_list


def load_mock_data(image_dir: Path, num_points: int = 1000, num_cameras: int = 20):
    """
    Generates a mock dataset to make this script runnable.
    """
    # 1. Create mock initial points (a noisy 3D sphere)
    radius = 1.5
    points = np.random.randn(num_points, 3)
    points_norm = np.linalg.norm(points, axis=1, keepdims=True)
    points = radius * points / points_norm
    points += np.random.randn(num_points, 3) * 0.1  # Add noise
    initial_points = points.astype(np.float32)
    
    # 2. Create mock initial colors
    # Color based on position (e.g., x-coord)
    colors_norm = (points - points.min(0)) / (points.max(0) - points.min(0))
    initial_colors = (colors_norm * 255).astype(np.uint8) # 0-255 RGB

    # 3. Create mock camera data
    camera_data = []
    H, W = 480, 640
    fx, fy = 500.0, 500.0
    cx, cy = W / 2, H / 2
    znear, zfar = 0.01, 100.0
    
    FovX = util.focal2fov(fx, W)
    FovY = util.focal2fov(fy, H)
    projection_matrix = util.getProjectionMatrix(znear, zfar, FovX, FovY)

    os.makedirs(image_dir, exist_ok=True)
    
    for i in range(num_cameras):
        gt_image_np = np.zeros((H, W, 3), dtype=np.uint8)
        c1 = int(255 * (i / num_cameras))
        c2 = int(255 * (1 - (i / num_cameras)))
        c3 = int(255 * ((i * 0.5) % 1.0))
        gt_image_np[H//4:H*3//4, W//4:W*3//4, :] = [c1, c2, c3]
        
        img_name = f"mock_frame_{i:04d}.png"
        img_path = image_dir / img_name
        Image.fromarray(gt_image_np).save(img_path)
        
        gt_image_tensor = torch.tensor(gt_image_np, dtype=torch.float32) / 255.0 # (H, W, 3)
        
        angle = 2 * math.pi * i / num_cameras
        cam_x = 4.0 * math.sin(angle)
        cam_z = 4.0 * math.cos(angle)
        
        forward = torch.tensor([-cam_x, 0.0, -cam_z])
        forward = forward / torch.linalg.norm(forward)
        right = torch.cross(torch.tensor([0.0, 1.0, 0.0]), forward)
        right = right / torch.linalg.norm(right)
        up = torch.cross(forward, right)
        
        c2w = torch.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = forward
        c2w[:3, 3] = torch.tensor([cam_x, 0.0, cam_z])
        
        view_matrix = torch.linalg.inv(c2w) 

        camera_data.append({
            'gt_image': gt_image_tensor.float(), # Shape is [H, W, C]
            'viewmat': view_matrix.float(),
            'projmat': projection_matrix.float(),
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
            'height': H, 'width': W
        })
        
    return initial_points, initial_colors, camera_data


class CameraDataset(Dataset):
    """
    PyTorch Dataset to handle loading camera data one by one.
    """
    def __init__(self, camera_data: list, device: torch.device):
        self.camera_data = camera_data
        self.device = device

    def __len__(self):
        return len(self.camera_data)

    def __getitem__(self, idx):
        data = self.camera_data[idx]
        
        return {
            'gt_image': data['gt_image'].to(self.device),
            'viewmat': data['viewmat'].to(self.device),
            'projmat': data['projmat'].to(self.device),
            'fx': data['fx'], 'fy': data['fy'], 'cx': data['cx'], 'cy': data['cy'],
            'height': data['height'], 'width': data['width']
        }


class GaussianModel(nn.Module):
    """
    Holds all the optimizable parameters for the 3D Gaussians.
    """
    def __init__(self, initial_points: np.ndarray, initial_colors: np.ndarray):
        super().__init__()
        
        num_points = initial_points.shape[0]
        print(f"Initializing model with {num_points} points.")

        # --- 1. Initialize means (3D positions) ---
        self.means3d = nn.Parameter(torch.tensor(initial_points, dtype=torch.float32))
        
        # --- 2. Initialize scales (ellipsoid "radius") ---
        scales = self._init_scales(initial_points)
        self.scales = nn.Parameter(torch.log(torch.tensor(scales, dtype=torch.float32)))
        
        # --- 3. Initialize quaternions (rotation) ---
        quats = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).repeat(num_points, 1)
        self.quats = nn.Parameter(quats)
        
        # --- 4. Initialize colors (using initial_colors) ---
        # Normalize 0-255 colors to 0-1
        colors_normalized = torch.tensor(initial_colors, dtype=torch.float32) / 255.0
        # Clamp to avoid -inf/inf in inverse_sigmoid
        colors_clamped = torch.clamp(colors_normalized, 0.001, 0.999)
        # Initialize rgbs in "logit" space
        self.rgbs = nn.Parameter(inverse_sigmoid(colors_clamped))
        
        # --- 5. Initialize opacities ---
        opacities = torch.zeros(num_points, 1, dtype=torch.float32)
        self.opacities = nn.Parameter(opacities)

    def _init_scales(self, points: np.ndarray) -> np.ndarray:
        """
        Initializes scales based on the average distance to the 3 nearest neighbors.
        """
        print("Initializing scales based on 3-NN distance...")
        tree = KDTree(points)
        distances, _ = tree.query(points, k=4)
        avg_dist = distances[:, 1:].mean(axis=1) + 1e-8 # Add epsilon
        
        return np.tile(avg_dist[:, np.newaxis], (1, 3)).astype(np.float32)
    
    def save_model(self, path: str):
        """Saves the model's optimizable parameters."""
        print(f"Saving model parameters to {path}...")
        torch.save(self.state_dict(), path)
        print("Model saved.")

    def load_model(self, path: str):
        """Loads the model's optimizable parameters."""
        print(f"Loading model parameters from {path}...")
        self.load_state_dict(torch.load(path, map_location="cpu"))
        print("Model loaded.")


class Trainer:
    """
    Manages the training and optimization process.
    """
    def __init__(self, model: GaussianModel, dataset: CameraDataset, lr: float = 0.01):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.model = model.to(self.device)
        self.dataset = dataset
        self.dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        
        self.mse_loss = nn.MSELoss()
        
        self.optimizer = optim.Adam(
            [
                {'params': [self.model.means3d], 'lr': lr * 0.1, 'name': 'means3d'}, 
                {'params': [self.model.scales], 'lr': lr, 'name': 'scales'},
                {'params': [self.model.quats], 'lr': lr, 'name': 'quats'},
                {'params': [self.model.rgbs], 'lr': lr * 0.5, 'name': 'rgbs'},
                {'params': [self.model.opacities], 'lr': lr * 10, 'name': 'opacities'} 
            ],
            lr=lr
        )
        
        self.background = torch.ones(3, device=self.device, dtype=torch.float32)
        
        self.total_steps = 0

    def train(self, epochs: int = 100, output_dir: Path = Path("output"), save_every: int = 5):
        """
        Runs the main training loop.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        for epoch in range(epochs):
            print(f"--- Epoch {epoch + 1} / {epochs} ---")
            
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch + 1}")
            ema_loss_for_log = 0.0

            for i, cam_data in enumerate(pbar):
                self.total_steps += 1
                
                for key in cam_data:
                    if isinstance(cam_data[key], torch.Tensor):
                        cam_data[key] = cam_data[key].squeeze(0)
                        
                self.optimizer.zero_grad()
                
                W, H = cam_data['width'], cam_data['height']
                tile_bounds = (
                    (W + 15) // 16,
                    (H + 15) // 16,
                    1,
                )
                # --- FIX: Ensure all tensors are .contiguous() ---
                means3d = self.model.means3d.contiguous()
                scales = torch.exp(self.model.scales).contiguous()
                quats = (self.model.quats / torch.linalg.norm(self.model.quats, dim=-1, keepdim=True)).contiguous()
                viewmat = cam_data['viewmat'].contiguous()
                projmat = cam_data['projmat'].contiguous()
                
                xys, depths, radii, conics, num_tiles_hit, cov3d = _ProjectGaussians.apply(
                    means3d,
                    scales,
                    1.0, # glob_scale
                    quats,
                    viewmat,
                    projmat,
                    cam_data['fx'],
                    cam_data['fy'],
                    cam_data['cx'],
                    cam_data['cy'],
                    H,
                    W,
                    tile_bounds,
                )
                
                # --- FIX: Ensure all tensors are .contiguous() ---
                rgbs = torch.sigmoid(self.model.rgbs).contiguous()
                opacities = torch.sigmoid(self.model.opacities).contiguous()

                out_img = _RasterizeGaussians.apply(
                    xys.contiguous(),
                    depths.contiguous(),
                    radii.contiguous(),
                    conics.contiguous(),
                    num_tiles_hit.contiguous(),
                    rgbs,
                    opacities,
                    H, W, 
                    self.background.contiguous(),
                )

                gt_image = cam_data['gt_image'].contiguous()
                loss = self.mse_loss(out_img, gt_image)
                
                loss.backward()
                self.optimizer.step()
                
                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
                if self.total_steps % 10 == 0:
                    pbar.set_description(f"Epoch {epoch + 1}, Loss: {ema_loss_for_log:.6f}")

            # --- End of Epoch ---
            if (epoch + 1) % save_every == 0 or (epoch + 1) == epochs:
                checkpoint_path = output_dir / f"model_step_{self.total_steps}.ply"
                save_ply(self.model, str(checkpoint_path))


def main(
    data_dir: Path = Path("colmap_data"),
    image_dir: Path = Path("colmap_data/images"),
    epochs: int = 100,
    lr: float = 0.01,
    output_dir: Path = Path("output"),
    save_every: int = 5,
    debug: bool = False,
):
    """
    Main function to run the reconstruction.
    
    Args:
        data_dir (Path): Path to your COLMAP sparse model directory (e.g., 'sparse/0').
        image_dir (Path): Path to the directory containing the corresponding images.
        epochs (int): Total number of epochs to train.
        lr (float): Base learning rate for the optimizer.
        output_dir (Path): Directory to save checkpoints.
        save_every (int): Save a .ply checkpoint every N epochs.
        debug: If true, loading mock data.
    """
    
    # 1. Load data
    try:
        initial_points, initial_colors, camera_data_list = load_colmap_or_iphone_data(data_dir, image_dir, debug)
        if not camera_data_list:
            print("Data loading returned empty camera list. Using mock data.")
            raise NotImplementedError
    except (NotImplementedError, FileNotFoundError):
        print(f"'{data_dir}' or '{image_dir}' not found or parser not implemented. Using mock data.")
        mock_image_dir = Path("./mock_images")
        initial_points, initial_colors, camera_data_list = load_mock_data(mock_image_dir, num_cameras=50)

    print(f"Loaded {len(camera_data_list)} camera views.")
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dataset = CameraDataset(camera_data_list, device)
    
    # 4. Create Gaussian Model (now passing colors)
    model = GaussianModel(initial_points, initial_colors)
    
    # 5. Create Trainer and start training
    trainer = Trainer(model, dataset, lr=lr)
    trainer.train(epochs, output_dir, save_every)
    
    print("\n--- Training Complete ---")
    # Save the final .ply for viewing
    final_ply_path = output_dir / "final_model.ply"
    save_ply(model, str(final_ply_path))
    print(f"Final viewable model saved to {final_ply_path}")

    final_model_path = output_dir / "final_model.pt"
    model.save_model(str(final_model_path))
    print(f"Final model parameters saved to {final_model_path}")


if __name__ == "__main__":
    tyro.cli(main)
