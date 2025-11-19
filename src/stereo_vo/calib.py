from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from pathlib import Path


@dataclass
class StereoCalibration:
    K: np.ndarray  # 3x3 intrinsics (assumed same for left/right when rectified)
    baseline: float  # meters
    P0: np.ndarray  # 3x4
    P1: np.ndarray  # 3x4


def _parse_projection(line: str) -> np.ndarray:
    # Line format: "P0: v1 v2 ... v12"
    parts = line.strip().split()
    # discard label like "P0:" and cast the rest
    vals = [float(x) for x in parts[1:]]
    P = np.array(vals, dtype=np.float64).reshape(3, 4)
    return P


def load_kitti_calib(calib_path: str | Path) -> StereoCalibration:
    calib_path = Path(calib_path)
    text = calib_path.read_text().strip().splitlines()
    mats = {}
    for ln in text:
        if not ln.strip():
            continue
        key = ln.split(":", 1)[0]
        mats[key] = _parse_projection(ln)

    if "P0" not in mats or "P1" not in mats:
        raise ValueError("Expected P0 and P1 in calib.txt")

    P0 = mats["P0"]
    P1 = mats["P1"]
    # Intrinsics from P0 (rectified): P0 = K [I|0]
    K = P0[:, :3].copy()

    # Baseline from P1: P1 = K [I | [Tx, 0, 0]^T], where Tx = P1[0,3]
    # Because P = K [R|t], for rectified R=I and the 4th column is K @ t.
    # With t = [Tx, 0, 0]^T, we get p14 = K[0,0]*Tx => Tx = P1[0,3]/K[0,0]
    fx = K[0, 0]
    Tx = P1[0, 3] / fx
    baseline = -Tx  # Right camera is translated along -x w.r.t left when Tx is negative

    return StereoCalibration(K=K, baseline=baseline, P0=P0, P1=P1)
