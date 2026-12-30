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
EXTRA = 0.07          # mm more than expected, for small_spots. Chosen on 16 printed crowns, tested on the other 16
WIDE = 3.0            # mm2, spots this large are also taken from spots()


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


def missing_here(design, normals, scan, far=0.9):
    """Missing material at each design point from the few scan points around it, in mm. NaN without data."""
    dist, idx = cKDTree(scan).query(design, 8, distance_upper_bound=far)
    seen = np.isfinite(dist)
    offset = np.einsum("ijk,ik->ij", np.r_[scan, [[0, 0, 0]]][idx] - design[:, None], normals)
    side = np.sqrt(np.maximum(np.where(seen, dist, np.inf) ** 2 - offset ** 2, 0))
    ok = seen & (side < 0.3)
    return np.where(ok.sum(1) >= 3, -np.where(ok, offset, 0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)


def removed(design, normals, scan, reach=0.35, far=0.9):
    """How much is missing at each design point, in mm. NaN where the scan has no data."""
    loss = missing_here(design, normals, scan, far)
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


def biting_side(design, normals):
    return np.where((design[:, 2] > np.percentile(design[:, 2], 35)) & (normals[:, 2] > 0.3))[0]


def side_walls(design, normals):
    """The part of the walls where a crown can touch the teeth beside it: steep, and neither at the edge nor at the cusps."""
    high = (design[:, 2] - design[:, 2].min()) / np.ptp(design[:, 2])
    return np.where((abs(normals[:, 2]) < 0.35) & (high > 0.4) & (high < 0.88))[0]


def spacing(design):
    """How far apart the points are around each point, in mm. A design is dense on some parts and thin on others."""
    return np.minimum(cKDTree(design).query(design, 7)[0][:, 6], 0.5)


def stands_out(design, normals, at):
    """How far the design stands out of its surroundings at each point, at four sizes."""
    some = design[::3]
    dist, idx = cKDTree(some).query(design[at], min(300, len(some)))
    height, out = np.einsum("ijk,ik->ij", design[at][:, None] - some[idx], normals[at]), []
    for size in (0.4, 0.7, 1.1, 1.6):
        near = dist < size
        mean = (height * near).sum(1) / np.maximum(near.sum(1), 1)
        out += [np.maximum(mean, 0), np.minimum(mean, 0)]
    return np.stack(out, 1)


def more_than_expected(design, normals, scan, at=None, really=True):
    """Missing material that the crown's own shape does not explain. Returns (missing, extra), in mm.

    A printed and scanned crown is a little rounder than its design: some is "missing" on every cusp and
    ridge without any grinding. That part is estimated from the crown itself and taken away, together with
    slow changes over the surface and a scan that is not placed perfectly. What is left is much calmer, so
    small ground places show. A ground place also has to be `really` missing, not only more than its surroundings.
    `at`: the points to look at, the biting side if not given.
    """
    at, loss = biting_side(design, normals) if at is None else at, missing_here(design, normals, scan)
    dist, idx = cKDTree(design).query(design, 12)
    near = np.where((dist < 0.22) & np.isfinite(loss[idx]), loss[idx], 0)
    count = ((dist < 0.22) & np.isfinite(loss[idx])).sum(1)
    calm = near.sum(1) / np.maximum(count, 1)
    some = design[::8]
    around = cKDTree(some).query(design[at], min(140, len(some)), distance_upper_bound=2.2)[1]
    rest = calm[at] - np.nanmedian(np.r_[calm[::8], np.nan][around], axis=1)
    known = np.c_[stands_out(design, normals, at), normals[at], np.cross(design[at], normals[at]), np.ones(len(at))]
    weight = np.ones(len(at))
    for _ in range(12):                                             # ground points get little weight
        fit = np.linalg.lstsq(known * weight[:, None], rest * weight, rcond=None)[0]
        left = rest - known @ fit
        weight = 1 / np.sqrt(1 + (left / max(2.5 * 1.48 * np.median(abs(left)), 1e-6)) ** 2)
    extra = np.full(len(design), np.nan)
    extra[at] = np.where(count[at] > 0, np.minimum(left, calm[at]) if really else left, np.nan)
    return np.where(count > 0, calm, np.nan), extra


def side_spots(design, normals, scan, least=0.07, edge=0.025, smallest=0.4):
    """Ground places on the side walls, such as a contact that was too tight. Returns (spots, extra).

    A side contact is ground only a little, and a scan placed 0.02 mm to one side already looks like grinding there. So
    only what is missing compared with the wall around it counts. Limits set on real scans of 16 printed crowns.
    """
    at = side_walls(design, normals)
    extra, out = np.full(len(design), np.nan), []
    if len(at) < 100:
        return out, extra
    left = more_than_expected(design, normals, scan, at, really=False)[1]
    at = at[np.isfinite(left[at])]
    extra[at] = [left[at[k]].mean() for k in cKDTree(design[at]).query_ball_point(design[at], 0.35)]
    hit = at[extra[at] > edge]
    area = spacing(design) ** 2 * np.pi / 7
    if len(hit):
        pairs = cKDTree(design[hit]).query_pairs(0.4, output_type="ndarray")
        part = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(hit),) * 2), directed=False)[1]
        for k in np.unique(part):
            i = hit[part == k]
            deepest = np.sort(extra[i])[-8:].mean()
            if deepest >= least and area[i].sum() >= smallest:
                out.append({"at": np.average(design[i], axis=0, weights=extra[i]), "depth": float(deepest), "area": float(area[i].sum())})
    return sorted(out, key=lambda s: -s["depth"]), extra


def small_spots(design, normals, scan, loss, least=EXTRA, smallest=0.2, edge=0.04):
    """Ground places on the biting side, small ones too. `loss` comes from removed(). Returns (spots, extra, missing)."""
    missing, extra = more_than_expected(design, normals, scan)
    hit = np.where(np.nan_to_num(extra) > edge)[0]
    apart, out = spacing(design), []
    area = apart ** 2 * np.pi / 7                                      # mm2 that each point stands for
    if len(hit):
        pairs = cKDTree(design[hit]).query_pairs(0.5, output_type="ndarray")
        far = np.linalg.norm(design[hit[pairs[:, 0]]] - design[hit[pairs[:, 1]]], axis=1)
        pairs = pairs[far <= np.maximum(0.25, apart[hit[pairs]].max(1))]
        part = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(hit),) * 2), directed=False)[1]
        for k in np.unique(part):
            i = hit[part == k]
            if area[i].sum() >= smallest and np.sort(extra[i])[-8:].mean() >= least:
                out.append({"at": np.average(design[i], axis=0, weights=extra[i]), "depth": float(np.quantile(missing[i], 0.95)), "area": float(area[i].sum())})
    for s in spots(design, loss, normals):                          # a wide place can hide in its own surroundings
        if s["area"] >= WIDE and all(np.linalg.norm(s["at"] - o["at"]) > 1.5 for o in out):
            out.append(s)
            near = np.linalg.norm(design - s["at"], axis=1) < 2.2
            extra[near] = np.fmax(extra[near], loss[near])
    return sorted(out, key=lambda s: -s["depth"] * s["area"]), extra, missing
