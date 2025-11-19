from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from src.stereo_vo.calib import load_kitti_calib
from src.stereo_vo.dataset import KittiStereoDataset
from src.stereo_vo.vo import VisualOdometry, VOConfig
from src.stereo_vo.vis import write_ply, plot_trajectory


def run(data_root: Path, out_dir: Path, max_frames: int | None = None):
    calib = load_kitti_calib(data_root / 'data' / 'calib.txt')
    print(f"Loaded calib: fx={calib.K[0,0]:.1f}, fy={calib.K[1,1]:.1f}, cx={calib.K[0,2]:.1f}, cy={calib.K[1,2]:.1f}, baseline={calib.baseline:.3f} m")

    dataset = KittiStereoDataset(data_root)
    vo = VisualOdometry(calib.K, calib.baseline, VOConfig())

    n = len(dataset)
    if max_frames is not None:
        n = min(n, max_frames)
    print(f"Processing {n} frames…")

    for i in range(n):
        left, right = dataset.read_frame_gray(i)
        info = vo.process(left, right)
        if i % 10 == 0:
            centers = vo.get_trajectory()
            pos = centers[-1]
            print(f"Frame {i:04d}: pose=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}), info={info}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pts = vo.get_pointcloud()
    # Limit to a reasonable number for saving
    if pts.shape[0] > 500000:
        idx = np.random.choice(pts.shape[0], 500000, replace=False)
        pts = pts[idx]
    write_ply(out_dir / 'pointcloud.ply', pts)
    centers = vo.get_trajectory()
    plot_trajectory(centers, out_dir / 'trajectory_topdown.png')
    np.savetxt(out_dir / 'trajectory.txt', centers)
    print(f"Saved outputs to {out_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stereo Visual Odometry (FAST + LK + PnP)')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1], help='Project root containing data/')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'outputs', help='Output directory')
    parser.add_argument('--max-frames', type=int, default=None, help='Process only first N frames')
    args = parser.parse_args()
    run(Path(args.root), Path(args.out), args.max_frames)
