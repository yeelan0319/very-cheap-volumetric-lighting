"""Util functions for very cheap volumetric lighting."""
import math
import numpy as np
import torch


def focal2fov(focal, pixels):
    """
    Convert focal length (in pixels) to field of view (in radians).
    Source: utils/graphics_utils.py
    """
    return 2 * math.atan(pixels / (2 * focal))


def getProjectionMatrix(znear, zfar, fovX, fovY):
    """
    Constructs a 4x4 OpenGL-style projection matrix.
    Source: utils/graphics_utils.py
    """
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    
    # Note: The original repo transposes this matrix in the Camera class
    # (self.projection_matrix = getProjectionMatrix(...).transpose(0,1).cuda())
    # The gsplat-mps library's project_gaussians function expects the
    # projection matrix *without* the transpose. So we return it as-is.
    return P


def getWorld2ViewMatrix(R, t):
    """
    Constructs a 4x4 World-to-View matrix from COLMAP R (3x3) and t (3x1).
    This is the "view_matrix".
    
    Note: The original repo's `getWorld2View2` function includes
    scene scaling and translation, which we've omitted here for clarity.
    This function creates the fundamental view matrix.
    """
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return torch.tensor(Rt, dtype=torch.float32)