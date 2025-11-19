from __future__ import annotations
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, List, Tuple
from .geometry import backproject_stereo_points, rvec_tvec_to_T, invert_T


@dataclass
class VOConfig:
    max_features: int = 1500
    lk_win_size: int = 21
    lk_max_level: int = 3
    lk_term_count: int = 30
    lk_term_eps: float = 0.01
    vertical_tolerance: float = 1.5  # pixels for rectified stereo match filter


class VisualOdometry:
    def __init__(self, K: np.ndarray, baseline: float, cfg: VOConfig = VOConfig()):
        self.K = K
        self.baseline = baseline
        self.cfg = cfg
        self.fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
        # State
        self.prev_left = None
        self.prev_keypoints = None  # Nx2
        self.prev_points3d = None   # Nx3
        self.pose_w_c = np.eye(4)
        self.trajectory: List[np.ndarray] = [self.pose_w_c.copy()]
        self.pointcloud_world: List[np.ndarray] = []

    def _good_features(self, img: np.ndarray, max_n: int) -> np.ndarray:
        kps = self.fast.detect(img)
        # sort by response and keep top N
        kps = sorted(kps, key=lambda k: -k.response)[:max_n]
        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        return pts

    def _track_lk(self, img1: np.ndarray, img2: np.ndarray, pts1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lk_params = dict(winSize=(self.cfg.lk_win_size, self.cfg.lk_win_size),
                         maxLevel=self.cfg.lk_max_level,
                         criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                                   self.cfg.lk_term_count,
                                   self.cfg.lk_term_eps))
        pts2, st, err = cv2.calcOpticalFlowPyrLK(img1, img2, pts1, None, **lk_params)
        st = st.reshape(-1).astype(bool)
        return pts2[st], st

    def initialize(self, left: np.ndarray, right: np.ndarray):
        # Detect and match across stereo to get initial 3D
        pts_left = self._good_features(left, self.cfg.max_features)
        pts_right, st = self._track_lk(left, right, pts_left)
        pts_left = pts_left[st]
        # Filter by small vertical motion (rectified)
        vert_ok = np.abs(pts_left[:, 1] - pts_right[:, 1]) < self.cfg.vertical_tolerance
        pts_left = pts_left[vert_ok]
        pts_right = pts_right[vert_ok]
        pts3d, mask = backproject_stereo_points(self.K, self.baseline, pts_left, pts_right)
        pts_left = pts_left[mask]
        pts3d = pts3d[mask]

        self.prev_left = left
        self.prev_keypoints = pts_left
        self.prev_points3d = pts3d
        # Add to world cloud (first frame == world)
        self.pointcloud_world.append(pts3d)

    def process(self, left: np.ndarray, right: np.ndarray) -> dict:
        if self.prev_left is None:
            self.initialize(left, right)
            return {"initialized": True}

        # Track previous keypoints to current left
        next_left_pts, st = self._track_lk(self.prev_left, left, self.prev_keypoints)
        prev_pts = self.prev_keypoints[st]
        pts3d_prev = self.prev_points3d[st]

        # PnP to get pose of current camera wrt previous camera frame
        success, rvec, tvec, inliers = cv2.solvePnPRansac(pts3d_prev.astype(np.float32),
                                                          next_left_pts.astype(np.float32),
                                                          self.K,
                                                          distCoeffs=None,
                                                          flags=cv2.SOLVEPNP_ITERATIVE)
        if not success or inliers is None or len(inliers) < 10:
            # Reinitialize if tracking failed
            self.initialize(left, right)
            return {"reinitialized": True}

        Tincr_cam_next_prev = rvec_tvec_to_T(rvec, tvec)  # transforms points in prev-cam to next-cam
        # Update world pose: T_w_c_next = T_w_c_prev * inv(T_next_prev)
        Tincr_prev_next = np.linalg.inv(Tincr_cam_next_prev)
        self.pose_w_c = self.pose_w_c @ Tincr_prev_next
        self.trajectory.append(self.pose_w_c.copy())

        # Generate fresh 3D features for this frame from stereo
        pts_left = self._good_features(left, self.cfg.max_features)
        pts_right, st_lr = self._track_lk(left, right, pts_left)
        pts_left = pts_left[st_lr]
        vert_ok = np.abs(pts_left[:, 1] - pts_right[:, 1]) < self.cfg.vertical_tolerance
        pts_left = pts_left[vert_ok]
        pts_right = pts_right[vert_ok]
        pts3d, mask = backproject_stereo_points(self.K, self.baseline, pts_left, pts_right)
        pts_left = pts_left[mask]
        pts3d = pts3d[mask]

        # Save new state
        self.prev_left = left
        self.prev_keypoints = pts_left
        self.prev_points3d = pts3d

        # Transform these 3D points into world and append
        ones = np.ones((pts3d.shape[0], 1))
        pts_h = np.hstack([pts3d, ones])
        pts_w_h = (self.pose_w_c @ pts_h.T).T
        pts_w = pts_w_h[:, :3] / pts_w_h[:, 3:4]
        self.pointcloud_world.append(pts_w)

        return {
            "inliers": int(len(inliers)),
            "num_points3d": int(pts3d.shape[0])
        }

    def get_trajectory(self) -> np.ndarray:
        # Return Nx3 positions (camera centers)
        poses = np.stack(self.trajectory, axis=0)
        centers = poses[:, :3, 3]
        return centers

    def get_pointcloud(self) -> np.ndarray:
        if not self.pointcloud_world:
            return np.zeros((0, 3))
        return np.vstack(self.pointcloud_world)
