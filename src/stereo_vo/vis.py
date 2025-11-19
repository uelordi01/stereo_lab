from __future__ import annotations
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None):
    path = Path(path)
    points = points.astype(np.float32)
    if colors is not None:
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    with path.open('wb') as f:
        header = [
            'ply',
            'format ascii 1.0',
            f'element vertex {len(points)}',
            'property float x',
            'property float y',
            'property float z',
        ]
        if colors is not None:
            header += ['property uchar red', 'property uchar green', 'property uchar blue']
        header += ['end_header']
        f.write(('\n'.join(header) + '\n').encode('ascii'))
        if colors is None:
            for p in points:
                f.write(f"{p[0]} {p[1]} {p[2]}\n".encode('ascii'))
        else:
            for p, c in zip(points, colors):
                f.write(f"{p[0]} {p[1]} {p[2]} {int(c[0])} {int(c[1])} {int(c[2])}\n".encode('ascii'))


def plot_trajectory(centers: np.ndarray, out_path: str | Path):
    out_path = Path(out_path)
    xs, ys, zs = centers[:, 0], centers[:, 1], centers[:, 2]
    plt.figure(figsize=(6, 5))
    plt.plot(xs, zs, '-o', markersize=2)
    plt.xlabel('x [m]')
    plt.ylabel('z [m]')
    plt.title('Estimated trajectory (top-down)')
    plt.grid(True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def read_ply_points(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read ASCII PLY file written by write_ply and return (points, colors?)."""
    path = Path(path)
    with path.open('r') as f:
        header = []
        line = f.readline().strip()
        if line != 'ply':
            raise ValueError('Not a PLY file')
        header.append(line)
        has_color = False
        n_vertices = 0
        while True:
            line = f.readline()
            if not line:
                raise ValueError('Unexpected EOF in PLY header')
            line = line.strip()
            header.append(line)
            if line.startswith('element vertex'):
                n_vertices = int(line.split()[-1])
            if line == 'property uchar red':
                has_color = True
            if line == 'end_header':
                break
        pts = []
        cols = [] if has_color else None
        for _ in range(n_vertices):
            parts = f.readline().strip().split()
            if has_color:
                x, y, z, r, g, b = parts
                pts.append([float(x), float(y), float(z)])
                cols.append([int(r), int(g), int(b)])
            else:
                x, y, z = parts[:3]
                pts.append([float(x), float(y), float(z)])
        pts = np.asarray(pts, dtype=np.float32)
        if has_color:
            cols = np.asarray(cols, dtype=np.uint8)
        return pts, cols


def _set_axes_equal(ax):
    """Set 3D axes to equal scale for proper aspect."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def plot_pointcloud_mpl(points: np.ndarray, save_path: str | Path | None = None, sample: int = 200_000, s: float = 0.5):
    """Scatter plot of a point cloud using matplotlib 3D.

    - If save_path is provided, saves a PNG instead of showing a window.
    - If number of points exceeds `sample`, a random subset is plotted.
    """
    if points.size == 0:
        raise ValueError('Empty point cloud')
    if points.shape[1] != 3:
        raise ValueError('points must be Nx3')
    pts = points
    if pts.shape[0] > sample:
        idx = np.random.choice(pts.shape[0], sample, replace=False)
        pts = pts[idx]
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c='k', s=s)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.view_init(elev=20, azim=-60)
    _set_axes_equal(ax)
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()
