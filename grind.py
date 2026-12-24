"""Find where a crown was ground down, by comparing the design with a later scan of the crown.

The later scan is moved onto the design first. Only points that still agree are used for that, so the
ground part does not pull the scan out of place.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from measure import patch_normals

LEAST = 0.10          # mm, less than this is treated as noise. Chosen on real scans of printed crowns, see real_scans/
SMALLEST = 0.3        # mm2, smaller spots are ignored


def outward(points, up=np.array([0, 0, 1.0])):
    """Surface directions of the outside of a crown, pointing away from its middle."""
    n = patch_normals(points, np.arange(len(points)))
    away = points - (points.mean(0) - 2.0 * up)
    return n * np.where(np.einsum("ij,ij->i", n, away) < 0, -1, 1)[:, None]


def align(scan, design, normals, rounds=40, keep=0.7):
    """Rigid move of the scan onto the design (point to plane, using the best-fitting part)."""
    tree, moved = cKDTree(design), scan.copy()
    for i in range(rounds):
        dist, idx = tree.query(moved)
        n, p = normals[idx], design[idx]
        gap = np.einsum("ij,ij->i", p - moved, n)
        use = (dist < max(0.25, 1.5 - 0.1 * i))
        use &= abs(gap) <= np.quantile(abs(gap[use]), keep)
        a = np.c_[np.cross(moved[use], n[use]), n[use]]
        x = np.linalg.lstsq(a, gap[use], rcond=None)[0]
        angle = np.linalg.norm(x[:3])
        if angle > 1e-12:
            k = x[:3] / angle
            cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            moved = moved @ (np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross).T
        moved = moved + x[3:]
        if angle < 1e-6 and np.linalg.norm(x[3:]) < 1e-5:
            break
    return moved


def removed(design, normals, scan, reach=0.35, far=0.9):
    """How much is missing at each design point, in mm. NaN where the scan has no data."""
    dist, idx = cKDTree(scan).query(design, 8, distance_upper_bound=far)
    seen = np.isfinite(dist)
    offset = np.einsum("ijk,ik->ij", np.r_[scan, [[0, 0, 0]]][idx] - design[:, None], normals)
    side = np.sqrt(np.maximum(np.where(seen, dist, np.inf) ** 2 - offset ** 2, 0))
    ok = seen & (side < 0.3)
    loss = np.where(ok.sum(1) >= 3, -np.where(ok, offset, 0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)
    near = cKDTree(design).query_ball_point(design, reach)          # calm down the scan noise
    return np.array([np.nanmedian(loss[i]) if np.isfinite(loss[i]).any() else np.nan for i in near])


def spots(design, loss, normals, least=LEAST, smallest=SMALLEST):
    """Separate ground places on the biting side: centre, deepest loss and area."""
    upper = design[:, 2] > np.percentile(design[:, 2], 35)
    hit = np.where((loss > least) & upper & (normals[:, 2] > 0.3))[0]
    if not len(hit):
        return []
    area = np.median(cKDTree(design).query(design, 7)[0][:, 6]) ** 2 * np.pi / 7
    pairs = cKDTree(design[hit]).query_pairs(0.3, output_type="ndarray")
    part = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(hit),) * 2), directed=False)[1]
    out = []
    for k in np.unique(part):
        i = hit[part == k]
        if len(i) * area >= smallest:
            out.append({"at": np.average(design[i], axis=0, weights=loss[i]), "depth": float(np.quantile(loss[i], 0.95)), "area": float(len(i) * area)})
    return sorted(out, key=lambda s: -s["depth"] * s["area"])
