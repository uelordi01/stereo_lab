from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from src.stereo_vo.vis import read_ply_points, plot_pointcloud_mpl


def main():
    parser = argparse.ArgumentParser(description='Visualize a PLY point cloud')
    parser.add_argument('ply', type=Path, help='Path to PLY file (ASCII)')
    parser.add_argument('--viewer', type=str, default='mpl', choices=['mpl', 'open3d'], help='Viewer backend')
    parser.add_argument('--save', type=Path, default=None, help='Save PNG to this path instead of interactive view')
    parser.add_argument('--sample', type=int, default=200_000, help='Max points to plot (sampling if larger)')
    args = parser.parse_args()

    pts, cols = read_ply_points(args.ply)
    if args.viewer == 'open3d':
        try:
            import open3d as o3d
        except Exception:
            print('Open3D not available; falling back to matplotlib.')
            args.viewer = 'mpl'
        else:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
            if cols is not None:
                # normalize to [0,1]
                colors = (cols.astype(np.float32) / 255.0)
                pcd.colors = o3d.utility.Vector3dVector(colors)
            if args.save is not None:
                print('Saving with Open3D is not implemented here; using matplotlib fallback to save PNG.')
            else:
                o3d.visualization.draw_geometries([pcd])
                return

    # Matplotlib path
    plot_pointcloud_mpl(pts, save_path=args.save, sample=args.sample)


if __name__ == '__main__':
    main()
