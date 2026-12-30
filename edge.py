"""Is a piece missing from the edge of the crown?

The edge is the thinnest part of a crown, and it has to close the gap to the tooth. This compares the edge of the made
crown with the edge of its design, all the way around. A printed or milled edge is a little shorter and rounder
everywhere, so only a place that is clearly shorter than the edge around it is reported.

It needs a scan of the crown alone that also shows its inside. It says nothing about the tooth itself.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

STEPS = 240           # directions around the crown
SHORT = 0.15          # mm shorter than the edge around it
WIDE = 0.35           # mm along the edge


def rim(points, middle, width=2.5):
    """Lowest point near the outline in each direction around `middle`, as (x, y, z). NaN where there is none.

    Only the outer 1.5 mm count: on some crowns the floor of the hollow reaches as low as the edge.
    """
    x, y = (points[:, :2] - middle).T
    angle = np.degrees(np.arctan2(y, x)) % 360
    order = np.argsort(angle)
    angle, points = angle[order], points[order]
    angle, points = np.r_[angle - 360, angle, angle + 360], np.tile(points, (3, 1))
    out = np.full((STEPS, 3), np.nan)
    for k in range(STEPS):
        a, b = np.searchsorted(angle, [k * 360 / STEPS - width / 2, k * 360 / STEPS + width / 2])
        if b - a >= 5:
            here = points[a:b]
            far = np.linalg.norm(here[:, :2] - middle, axis=1)
            here = here[far > far.max() - 1.5]
            out[k] = here[here[:, 2].argmin()]
    return out


def shortfall(design, scan):
    """How far the scan stays away from the design's edge, more than from the edge around it. Also returns that edge.

    This is a distance and not a difference in height: where the edge climbs steeply, a crown placed a little to
    the side would look much too short otherwise.
    """
    want = rim(design, (design[:, :2].max(0) + design[:, :2].min(0)) / 2)
    there = np.isfinite(want[:, 0])
    if there.mean() < 0.95:
        return None, want
    short = np.full(STEPS, np.nan)
    short[there] = cKDTree(scan).query(want[there])[0]
    if np.nanmedian(short) > 0.4:                                      # the scan ends above the edge
        return None, want
    short[~there] = np.nanmedian(short)
    around = median_filter(short, size=STEPS // 5, mode="wrap")        # 72 degrees
    return short - around, want


def chips(design, scan):
    """Places where a piece of the edge is missing, the deepest first. None if the scan doesn't show the edge."""
    short, want = shortfall(design, scan)
    if short is None:
        return None
    step = np.linalg.norm(np.roll(want, -1, 0) - want, axis=1)
    hit = short > SHORT / 2
    if hit.all() or not hit.any():
        return []
    start, out = int(np.argmin(hit)), []
    run = []
    for k in [*((start + i) % STEPS for i in range(STEPS)), start]:
        if hit[k]:
            run.append(k)
        elif run:
            if short[run].max() >= SHORT and np.nansum(step[run]) >= WIDE:
                out.append({"at": want[run[int(np.argmax(short[run]))]], "depth": float(short[run].max()), "width": float(np.nansum(step[run]))})
            run = []
    return sorted(out, key=lambda s: -s["depth"])
