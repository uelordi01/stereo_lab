from __future__ import annotations
from pathlib import Path
from typing import Iterator, Tuple, List
import cv2
import numpy as np


class KittiStereoDataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.left_dir = self.root / "data" / "image_0"
        self.right_dir = self.root / "data" / "image_1"
        self.times_path = self.root / "data" / "times.txt"
        if not self.left_dir.exists() or not self.right_dir.exists():
            raise FileNotFoundError("Expected data/image_0 and data/image_1 under dataset root")
        # Determine frame file list from left_dir; KITTI uses zero-padded frame indices
        self.frames = sorted([p for p in self.left_dir.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg"}])
        # Fallback: if empty, include all files
        if not self.frames:
            self.frames = sorted(list(self.left_dir.iterdir()))

    def __len__(self):
        return len(self.frames)

    def frame_path_pair(self, idx: int) -> Tuple[Path, Path]:
        left_path = self.frames[idx]
        right_path = self.right_dir / left_path.name
        return left_path, right_path

    def read_frame_gray(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        l_path, r_path = self.frame_path_pair(idx)
        left = cv2.imread(str(l_path), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(r_path), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            raise FileNotFoundError(f"Could not read images: {l_path}, {r_path}")
        return left, right

    def iter_pairs(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        for i in range(len(self)):
            yield self.read_frame_gray(i)
