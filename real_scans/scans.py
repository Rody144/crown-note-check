"""Shared parts for the tests on real scans: reading STL files and moving one scan onto another."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE.parent / "data"


def read_stl(path):
    """Points and triangles of a binary STL file."""
    raw = Path(path).read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84 + 50 * count:
        raise ValueError(f"{path} is not a complete binary STL file")
    rows = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)
    points, index = np.unique(rows["v"].reshape(-1, 3).astype(float).round(5), axis=0, return_inverse=True)
    return points, index.reshape(-1, 3)


def normals(points, faces):
    """Outward direction at each point, from the triangles around it."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    cross, out = np.cross(b - a, c - a), np.zeros_like(points)
    for k in range(3):
        np.add.at(out, faces[:, k], cross)
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]


def step(moved, target, direction, use, most):
    """One small turn and shift of `moved` towards `target` (point to plane)."""
    gap = np.einsum("ij,ij->i", target - moved, direction)
    x = np.linalg.lstsq(np.c_[np.cross(moved[use], direction[use]), direction[use]], gap[use], rcond=None)[0]
    x[:3] *= min(1, most / max(np.linalg.norm(x[:3]), 1e-9))
    move = np.eye(4)
    move[:3, :3], move[:3, 3] = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:]
    return move


def apply(move, points):
    return points @ move[:3, :3].T + move[:3, 3]
