# Stereo Visual Odometry (Python + OpenCV)

This project estimates egomotion from stereo images and projects both the camera trajectory and the triangulated FAST features as a point cloud.

- Input: KITTI-style rectified stereo sequence under `data/` with `calib.txt`, `image_0/`, `image_1/`.
- Calibration: Reads `P0` and `P1` from `calib.txt` to get intrinsics and baseline. Depth is computed via disparity using rectified stereo.
- VO pipeline:
  - FAST keypoints on left image
  - Track left→right with LK to get disparity and triangulate 3D points in left frame
  - Track previous left→current left with LK
  - Estimate camera motion with PnP (RANSAC) using 3D points from previous frame and 2D tracks in current frame
  - Compose world pose, accumulate trajectory, and aggregate per-frame 3D points into a point cloud

## How to run

Create a Python environment and install dependencies, then run the main script.

```bash
# From repo root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --root . --out outputs --max-frames 225
```

Artifacts:
- `outputs/pointcloud.ply`: aggregated 3D points
- `outputs/trajectory_topdown.png`: top-down path (x vs z)
- `outputs/trajectory.txt`: camera centers over time

## Notes
- This assumes rectified images (KITTI projection matrices `P0` and `P1`). The baseline is derived as `baseline = -P1[0,3]/fx`.
- If tracking drops too low, the system reinitializes features on the current frame.
- For better robustness, consider adding bucketing for features, ORB descriptors, and loop-closure (not implemented here).
To show the interactive plot: 

```bash
# From repo root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python show_cloud.py --viewer mpl outputs/pointcloud.ply 
python show_cloud.py --viewer open3d outputs/pointcloud.ply 
```