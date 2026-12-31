"""Does the crown sit where it was planned, or higher?

A crown can feel too high although its design is right, when it didn't go all the way down. A scan of the crown in place
shows this, if the teeth beside it are compared with the jaw scan the crown was designed on: line up the
teeth, and see where the crown ended up.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

AS_PLANNED = 0.1      # mm, less than this is not called higher
AROUND = 14           # mm from the middle of the crown, the teeth that are used


def beside(points, crown):
    """The teeth beside the crown: outside its outline, and not lower than its lower third, to keep the gum out."""
    low = np.percentile(crown[:, 2], 35)
    flat = np.linalg.norm(points[:, :2] - (crown[:, :2].max(0) + crown[:, :2].min(0)) / 2, axis=1)
    keep = np.where((flat < AROUND) & (points[:, 2] > low))[0]
    return keep[cKDTree(crown[:, :2]).query(points[keep][:, :2])[0] > 0.8]


def line_up(points, target, normals, rounds=60, keep=0.7):
    """Move `points` onto a surface. The worst third is ignored each time. Returns (turn, shift, left over in mm, share that fits)."""
    turn, shift, tree = np.eye(3), np.zeros(3), cKDTree(target)
    for k in range(rounds):
        now = points @ turn.T + shift
        dist, idx = tree.query(now, distance_upper_bound=max(1.5 * 0.85 ** k, 0.25))
        good = np.isfinite(dist)
        if good.sum() < 200:
            return turn, shift, np.inf, 0.0
        good &= dist <= np.quantile(dist[good], keep)
        a, b, n = now[good], target[idx[good]], normals[idx[good]]
        middle = a.mean(0)
        step = np.linalg.lstsq(np.c_[np.cross(a - middle, n), n], -np.einsum("ij,ij->i", a - b, n), rcond=None)[0]
        small = Rotation.from_rotvec(step[:3]).as_matrix()
        turn, shift = small @ turn, small @ (shift - middle) + middle + step[3:]
    now = points @ turn.T + shift
    dist, idx = tree.query(now)
    off = abs(np.einsum("ij,ij->i", now - target[idx], normals[idx]))
    return turn, shift, float(np.median(off[dist < 0.4])) if (dist < 0.4).any() else np.inf, float((dist < 0.4).mean())


def height(crown, scan, jaw, jaw_normals, most=15000):
    """How much higher than planned the crown sits, in mm (below zero: deeper). None if the teeth don't match.

    `crown`: outside of the design. `scan`: the later scan, placed so that its crown lies on the design. `jaw`: the scan
    the crown was designed on. All in the same position, with the biting side up.
    """
    a, b = beside(scan, crown), beside(jaw, crown)
    if len(a) < 500 or len(b) < 500:
        return None
    turn, shift, left, share = line_up(scan[a[::max(1, len(a) // most)]], jaw[b], jaw_normals[b])
    if left > 0.08 or share < 0.7:
        return None
    return float(np.median((crown @ turn.T + shift - crown)[:, 2]))
