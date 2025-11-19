from __future__ import annotations
import numpy as np
import cv2


def backproject_stereo_points(K: np.ndarray, baseline: float, pts_left: np.ndarray, pts_right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Backproject matched rectified stereo points to 3D (in left camera frame).

    Inputs:
    - K: 3x3 intrinsics
    - baseline: float, meters
    - pts_left: Nx2
    - pts_right: Nx2 (corresponding points)

    Returns: (points_3d, mask)
    - points_3d: Nx3
    - mask: boolean mask of valid points (disparity > 0, finite)
    """
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    uL = pts_left[:, 0]
    vL = pts_left[:, 1]
    uR = pts_right[:, 0]
    disp = (uL - uR)

    # Avoid divide-by-zero; require positive disparity
    valid = disp > 0.1
    z = np.empty_like(disp)
    z[valid] = fx * baseline / disp[valid]
    z[~valid] = np.nan

    x = (uL - cx) * z / fx
    y = (vL - cy) * z / fy

    pts3d = np.stack([x, y, z], axis=1)
    mask = np.isfinite(pts3d).all(axis=1) & valid
    return pts3d, mask


def transform_points(T_w_c: np.ndarray, pts_c: np.ndarray) -> np.ndarray:
    """Transform Nx3 points from camera to world using 4x4 pose T_w_c."""
    N = pts_c.shape[0]
    pts_h = np.hstack([pts_c, np.ones((N, 1))])
    out = (T_w_c @ pts_h.T).T
    return out[:, :3] / out[:, 3:4]


def rvec_tvec_to_T(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti
