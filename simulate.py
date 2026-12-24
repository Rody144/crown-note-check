"""Grind a crown on the computer and rescan it with errors, to test grind.py.

There are no real scans of ground crowns in this project. The sizes of the scan errors are guesses.
"""
import numpy as np
from scipy.spatial import cKDTree


def bend(points, rng, size):
    """Slow bending of the surface, as scanners and milling can give."""
    waves, phase, weight = rng.normal(0, 0.25, (6, 3)), rng.uniform(0, 6.28, 6), rng.normal(0, 1, 6)
    f = np.cos(points @ waves.T + phase) @ weight
    return size * f / max(f.std(), 1e-9)


def facet(points, normals, at, depth, rng, reach=1.6):
    """Material taken away when a flat facet is cut at point number `at`."""
    n = normals[at] + rng.normal(0, 0.12, 3)
    n /= np.linalg.norm(n)
    near = np.linalg.norm(points - points[at], axis=1) < reach
    height = (points - points[at]) @ n
    level = height[near].max() - depth
    return np.where(near & (normals @ n > 0.3), np.maximum(height - level, 0), 0)


def rescan(points, normals, rng, noise=0.012):
    """Other points on the same surface, with noise, bending, a hole and a random move."""
    s = points + normals * (bend(points, rng, 0.015) + bend(points, rng, 0.010))[:, None]
    m = int(len(s) * 0.8)
    near = cKDTree(s).query(s[rng.choice(len(s), m)], 4)[1]
    s = np.einsum("ij,ijk->ik", rng.dirichlet(np.ones(4), m), s[near]) + rng.normal(0, noise, (m, 3))
    s = s[np.linalg.norm(s - s[rng.integers(m)], axis=1) > 0.8]
    turn = rng.normal(0, 0.06, 3)
    angle = np.linalg.norm(turn)
    k = turn / angle
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return s @ (np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross).T + rng.normal(0, 0.3, 3)
