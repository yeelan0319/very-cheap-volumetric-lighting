"""
STAGE 2: LED Address Mapper

This script loads the 3D model trained in Stage 1 and maps
LED addresses (0, 1, 2, ...) to their (x, y, z) coordinates.

It uses the SECOND dataset (blinking LED strip) to do this.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import math
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image
import tyro
from tqdm import tqdm
import collections
import json
from scipy.spatial import KDTree # Used in GaussianModel

# --- gsplat Imports ---
# We need these to run the forward pass
from gsplat.project_gaussians import _ProjectGaussians
from gsplat.rasterize import _RasterizeGaussians

import vcvl_data_loader as data_loader
import vcvl_util as util


class GaussianModel(nn.Module):
    """
    A simplified GaussianModel class for LOADING a trained model.
    """
    def __init__(self):
        super().__init__()
        # Initialize as empty; load_model will replace them.
        self.means3d = nn.Parameter(torch.empty(0))
        self.scales = nn.Parameter(torch.empty(0))
        self.quats = nn.Parameter(torch.empty(0))
        self.rgbs = nn.Parameter(torch.empty(0))
        self.opacities = nn.Parameter(torch.empty(0))

    def load_model(self, path: str, device: torch.device):
        """
        Loads the model's optimizable parameters by
        manually assigning them from the loaded state_dict.
        """
        print(f"Loading model parameters from {path}...")
        try:
            state_dict = torch.load(path, map_location="cpu")
            
            # --- THIS IS THE FIX ---
            # Manually create new nn.Parameters from the loaded tensors.
            # This bypasses the shape-checking error.
            self.means3d = nn.Parameter(state_dict["means3d"].to(device))
            self.scales = nn.Parameter(state_dict["scales"].to(device))
            self.quats = nn.Parameter(state_dict["quats"].to(device))
            self.rgbs = nn.Parameter(state_dict["rgbs"].to(device))
            self.opacities = nn.Parameter(state_dict["opacities"].to(device))
            # --- END OF FIX ---

            print(f"Model loaded. Found {self.means3d.shape[0]} points.")
        
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Please ensure 'final_model.pt' was saved from 'reconstruction.py' and contains the keys: 'means3d', 'scales', 'quats', 'rgbs', 'opacities'.")
            raise


class MappingCameraDataset(Dataset):
    """
    Dataset for loading the MAPPING data (blinking LEDs).
    """
    def __init__(self, camera_data: list, device: torch.device):
        self.camera_data = camera_data
        self.device = device

    def __len__(self):
        return len(self.camera_data)

    def __getitem__(self, idx):
        data = self.camera_data[idx]
        
        # We need to associate an LED ID with this frame.
        # We assume the frames are named sequentially, e.g., led_0000.png, led_0001.png
        led_id = data.get('led_id', -1) # Get LED ID if provided
        
        return {
            'gt_image': data['gt_image'].to(self.device),
            'viewmat': data['viewmat'].to(self.device),
            'projmat': data['projmat'].to(self.device),
            'fx': data['fx'], 'fy': data['fy'], 'cx': data['cx'], 'cy': data['cy'],
            'height': data['height'], 'width': data['width'],
            'led_id': led_id
        }


def load_mapping_data(data_dir: Path, image_dir: Path):
    """
    *** YOUR IMPLEMENTATION GOES HERE ***
    This function parses your MAPPING data (blinking LEDs).
    """
    print(f"Loading mapping data from: {data_dir}")
    # 1. Load the binary/text COLMAP files
    cameras = data_loader.read_cameras_binary(data_dir / "sparse" / "0" / "cameras.bin")
    images = data_loader.read_images_binary(data_dir / "sparse" / "0" / "images.bin")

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
            'led_id': 0,
            'gt_image': gt_image.float(),
            'viewmat': view_matrix.float(),
            'projmat': projection_matrix.float(),
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
            'height': height, 'width': width
        })
    return camera_data_list

def render_gsplat(model: GaussianModel, cam_data: dict, bg_color: torch.Tensor):
    """
    Performs a single forward pass of the 3DGS model.
    """
    W, H = torch.from_numpy(cam_data['width']), torch.from_numpy(cam_data['height'])
    tile_bounds = ((W + 15) // 16, (H + 15) // 16, 1)
    
    # Project
    xys, depths, radii, conics, num_tiles_hit, cov3d = _ProjectGaussians.apply(
        model.means3d,
        torch.exp(model.scales),
        1.0, # glob_scale
        model.quats / torch.linalg.norm(model.quats, dim=-1, keepdim=True),
        cam_data['viewmat'],
        cam_data['projmat'],
        cam_data['fx'],
        cam_data['fy'],
        cam_data['cx'],
        cam_data['cy'],
        H,
        W,
        tile_bounds,
    )
    
    # Rasterize
    out_img = _RasterizeGaussians.apply(
        xys, depths, radii, conics, num_tiles_hit,
        torch.sigmoid(model.rgbs),
        torch.sigmoid(model.opacities),
        H, W, bg_color,
    )
    return out_img

def project_points_to_2d(model: GaussianModel, cam_data: dict):
    """
    Projects all 3D points from the model into a 2D camera view.
    Returns the (N, 2) tensor of 2D pixel coordinates.
    """
    for key in cam_data:
        if not isinstance(cam_data[key], torch.Tensor):
            cam_data[key] = np.array(cam_data[key])
            cam_data[key] = torch.from_numpy(cam_data[key])
        cam_data[key] = cam_data[key].squeeze(0)
    print(cam_data)
    W, H = cam_data['width'], cam_data['height']
    tile_bounds = ((W + 15) // 16, (H + 15) // 16, 1)

    means3d = model.means3d.contiguous()
    scales = torch.exp(model.scales).contiguous()
    quats = (model.quats / torch.linalg.norm(model.quats, dim=-1, keepdim=True)).contiguous()
    viewmat = cam_data['viewmat'].contiguous()
    projmat = cam_data['projmat'].contiguous()
    
    xys, _, _, _, _, _ = _ProjectGaussians.apply(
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
    return xys

def find_brightest_spot_2d(gt_image, rendered_unlit_image, diff_threshold=0.2):
    """
    Finds the 2D pixel coordinate of the lit LED by
    subtracting the unlit render from the ground truth.
    """
    # gt_image and rendered_unlit_image are [H, W, 3]
    diff_image = gt_image - rendered_unlit_image
    
    # Convert to grayscale to find brightness
    diff_grayscale = diff_image.mean(dim=-1) # [H, W]
    
    # Find the brightest pixel
    max_brightness = diff_grayscale.max()
    
    if max_brightness < diff_threshold:
        # This image is probably a dud (e.g., LED was occluded)
        return None, None
        
    brightest_pixel_index = torch.argmax(diff_grayscale)
    
    # Convert flat index to 2D (y, x) coordinates
    y_coord = brightest_pixel_index // diff_grayscale.shape[1]
    x_coord = brightest_pixel_index % diff_grayscale.shape[1]
    
    # Return as (x, y)
    return torch.tensor([x_coord, y_coord], device=gt_image.device, dtype=torch.float32), max_brightness

def find_closest_3d_point_idx(all_2d_points, target_2d_point):
    """
    Finds the index of the 3D point that is closest in 2D space.
    
    Args:
        all_2d_points (Tensor): [N, 2] tensor of all projected 3D points.
        target_2d_point (Tensor): [2] tensor of the bright spot (x, y).
    """
    distances = torch.linalg.norm(all_2d_points - target_2d_point, dim=1)
    closest_index = torch.argmin(distances)
    return closest_index.item(), distances[closest_index].item()


    """
    The main logic for Stage 2.
    """
    print("Running LED mapping pipeline...")
    device = model.means3d.device
    
    # This will be our final map: { led_id: [x, y, z] }
    led_map_by_address = {}
    
    # This tracks which 3D point has been assigned
    assigned_point_indices = set()
    
    # Background color should match the one from `reconstruction.py`
    bg_color = torch.zeros(3, device=device, dtype=torch.float32)
    
    # We don't need gradients for any of this
    with torch.no_grad():
        
        # 1. Project all 3D points *once* for each camera.
        # This is a big pre-computation to speed things up.
        print("Pre-projecting all 3D points for all camera views...")
        projections_by_cam_idx = {}
        for idx in tqdm(range(len(dataset.camera_data)), desc="Projecting points"):
            cam_data = dataset.camera_data[idx]
            # Squeeze a dummy "gt_image" to make the dict compatible
            cam_data_squeezed = {k: v for k, v in cam_data.items() if k != 'gt_image'}
            cam_data_squeezed['gt_image'] = cam_data['gt_image'].squeeze(0)
            
            projected_xys = project_points_to_2d(model, cam_data_squeezed)
            projections_by_cam_idx[idx] = projected_xys
            
        print("Pre-rendering unlit strip for all camera views...")
        # 2. Render the *unlit* strip from every camera angle.
        renders_by_cam_idx = {}
        for idx in tqdm(range(len(dataset.camera_data)), desc="Rendering unlit model"):
            cam_data = dataset.camera_data[idx]
            # Squeeze a dummy "gt_image" to make the dict compatible
            cam_data_squeezed = {k: v for k, v in cam_data.items() if k != 'gt_image'}
            cam_data_squeezed['gt_image'] = cam_data['gt_image'].squeeze(0)
            
            rendered_image = render_gsplat(model, cam_data_squeezed, bg_color)
            renders_by_cam_idx[idx] = rendered_image

        # 3. Create a DataLoader to iterate through the mapping frames
        # We don't shuffle! We want to process them in order if possible.
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        
        print("Finding and mapping lit LEDs...")
        # This dictionary will store all *potential* matches
        # { led_id: [ (point_idx_A, distance), (point_idx_B, distance), ... ] }
        candidate_map = collections.defaultdict(list)

        for i, cam_data in enumerate(tqdm(dataloader, desc="Mapping LEDs")):
            # Squeeze batch dimension
            for key in cam_data:
                if isinstance(cam_data[key], torch.Tensor):
                    cam_data[key] = cam_data[key].squeeze(0)
            
            led_id = cam_data['led_id'].item()
            if led_id == -1:
                print(f"Warning: Frame {i} has no LED ID. Skipping.")
                continue

            # a) Get the pre-rendered unlit image
            rendered_unlit_image = renders_by_cam_idx[i]
            
            # b) Find the bright spot in the ground truth image
            target_2d_point, brightness = find_brightest_spot_2d(
                cam_data['gt_image'], 
                rendered_unlit_image
            )
            
            if target_2d_point is None:
                # LED was not visible or too dim in this shot
                continue
                
            # c) Get the pre-projected 2D locations of all 3D points
            all_2d_points = projections_by_cam_idx[i]
            
            # d) Find the closest 3D point to this 2D bright spot
            closest_3d_idx, distance = find_closest_3d_point_idx(
                all_2d_points, 
                target_2d_point
            )
            
            # e) Add this as a "vote" for this LED ID
            candidate_map[led_id].append( (closest_3d_idx, distance, brightness.item()) )

        # 4. Consolidate the votes
        print("Consolidating votes to create final map...")
        final_led_map = {}
        
        for led_id, votes in tqdm(candidate_map.items(), desc="Consolidating"):
            # votes is a list of (point_idx, distance, brightness)
            
            # Find the most-voted-for 3D point index
            point_votes = collections.defaultdict(float)
            for point_idx, distance, brightness in votes:
                # We weight votes by brightness and inverse distance
                # This is a simple heuristic, you can tune this
                weight = brightness / (distance + 1e-6)
                point_votes[point_idx] += weight
                
            if not point_votes:
                print(f"Warning: LED {led_id} received no votes. Was it ever visible?")
                continue
                
            # Find the point_idx with the highest total weight
            best_point_idx = max(point_votes, key=point_votes.get)
            
            if best_point_idx in assigned_point_indices:
                # This 3D point was already assigned to another LED.
                # This indicates a problem (e.g., occlusion, bad COLMAP)
                print(f"Warning: Point {best_point_idx} already assigned. Skipping LED {led_id}.")
                continue

            # This is a solid match!
            assigned_point_indices.add(best_point_idx)
            
            # Get the actual 3D coordinate
            coord = model.means3d[best_point_idx].detach().cpu().numpy()
            final_led_map[led_id] = coord.tolist()

    print(f"Successfully mapped {len(final_led_map)} LEDs.")
    
    # 5. Save the final map
    map_file_path = output_dir / "led_map.json"
    os.makedirs(output_dir, exist_ok=True)
    with open(map_file_path, 'w') as f:
        json.dump(final_led_map, f, indent=2, sort_keys=True)
        
    print(f"Final LED map saved to {map_file_path}")


def run_mapping_pipeline(model: GaussianModel, dataset: MappingCameraDataset, output_dir: Path):
    """
    The main logic for Stage 2.
    """
    print("Running LED mapping pipeline...")
    device = model.means3d.device
    
    led_map_by_address = {}
    assigned_point_indices = set()
    
    bg_color = torch.zeros(3, device=device, dtype=torch.float32)

    with torch.no_grad():
        
        print("Pre-calculating projections and renders for all unique camera poses...")
        
        # # 1. Find unique camera poses
        # unique_cameras = {} # cam_idx -> cam_data
        # for cam_data in dataset.camera_data:
        #     # Use 'cam_idx' from our mock loader
        #     cam_idx = cam_data.get('cam_idx') 
        #     if cam_idx not in unique_cameras:
        #         # We only need the camera parameters, not the gt_image for this
        #         cam_params = {k: v for k, v in cam_data.items() if k != 'gt_image'}
        #         unique_cameras[cam_idx] = cam_params
        
        # print(f"Found {len(unique_cameras)} unique camera poses.")

        # 2. Pre-compute projections (FIXED LOOP)
        projections_by_cam_idx = {}

        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")

        for cam_idx, cam_data in enumerate(pbar):
            projected_xys = project_points_to_2d(model, cam_data)
            projections_by_cam_idx[cam_idx] = projected_xys
            
        # 3. Pre-compute renders (FIXED LOOP)
        renders_by_cam_idx = {}
        for cam_idx, cam_data in tqdm(unique_cameras.items(), desc="Rendering unlit model"):
            rendered_image = render_gsplat(model, cam_data, bg_color)
            renders_by_cam_idx[cam_idx] = rendered_image

        # 4. Create a DataLoader to iterate through the mapping frames
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        
        print("Finding and mapping lit LEDs...")
        candidate_map = collections.defaultdict(list)

        for i, cam_data in enumerate(tqdm(dataloader, desc="Mapping LEDs")):
            # Squeeze batch dimension (DataLoader adds it)
            for key in cam_data:
                if isinstance(cam_data[key], torch.Tensor):
                    cam_data[key] = cam_data[key].squeeze(0)
            
            led_id = cam_data['led_id'].item()
            if led_id == -1:
                continue
                
            cam_idx = cam_data['cam_idx'].item()

            rendered_unlit_image = renders_by_cam_idx[cam_idx]
            
            target_2d_point, brightness = find_brightest_spot_2d(
                cam_data['gt_image'], 
                rendered_unlit_image
            )
            
            if target_2d_point is None:
                continue
                
            all_2d_points = projections_by_cam_idx[cam_idx]
            
            closest_3d_idx, distance = find_closest_3d_point_idx(
                all_2d_points, 
                target_2d_point
            )
            
            candidate_map[led_id].append( (closest_3d_idx, distance, brightness.item()) )

        # 5. Consolidate the votes
        print("Consolidating votes to create final map...")
        final_led_map = {}
        
        for led_id, votes in tqdm(candidate_map.items(), desc="Consolidating"):
            point_votes = collections.defaultdict(float)
            for point_idx, distance, brightness in votes:
                weight = brightness / (distance + 1e-6)
                point_votes[point_idx] += weight
                
            if not point_votes:
                continue
                
            best_point_idx = max(point_votes, key=point_votes.get)
            
            if best_point_idx in assigned_point_indices:
                print(f"Warning: Point {best_point_idx} already assigned. Skipping LED {led_id}.")
                continue

            assigned_point_indices.add(best_point_idx)
            
            coord = model.means3d[best_point_idx].detach().cpu().numpy()
            final_led_map[led_id] = coord.tolist()

    print(f"Successfully mapped {len(final_led_map)} LEDs.")
    
    # 6. Save the final map
    map_file_path = output_dir / "led_map.json"
    os.makedirs(output_dir, exist_ok=True)
    sorted_map = {k: final_led_map[k] for k in sorted(final_led_map.keys())}
    with open(map_file_path, 'w') as f:
        json.dump(sorted_map, f, indent=2)
        
    print(f"Final LED map saved to {map_file_path}")


def main(
    model_path: Path,
    data_dir: Path,
    image_dir: Path,
    output_dir: Path = Path("mapping_output"),
):
    """
    Main function to run the LED mapping.
    
    Args:
        model_path (Path): Path to the trained 'final_model.pt' from Stage 1.
        data_dir (Path): Path to your MAPPING dataset (blinking LEDs).
        image_dir (Path): Path to the images for the MAPPING dataset.
        output_dir (Path): Directory to save the final 'led_map.json'.
    """
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # 1. Load the trained 3D model
    model = GaussianModel()
    model.load_model(str(model_path), device)
    model.to(device)
    model.eval() # Set to evaluation mode (no gradients)

    # 2. Load the mapping dataset (blinking LEDs)
    camera_data_list = load_mapping_data(data_dir, image_dir)
    if not camera_data_list:
        raise NotImplementedError

    print(f"Loaded {len(camera_data_list)} mapping frames.")

    dataset = MappingCameraDataset(camera_data_list, device)
    
    # 3. Run the mapping pipeline
    run_mapping_pipeline(model, dataset, output_dir)


if __name__ == "__main__":
    tyro.cli(main)
