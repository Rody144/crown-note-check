"""Does the bite explain why a crown was ground?

If a crown is too high, the opposing teeth reach the closest places first. So after grinding, no untouched part of the
crown should be clearly closer to the opposing teeth than the ground place. If one is, the bite alone is not the reason.

Uses the opposing teeth in the position of the design file, teeth closed. It knows nothing about sideways movement.
"""
import numpy as np
from scipy.spatial import cKDTree

AGREES, SPEAKS_AGAINST = 0.20, 0.30     # mm an untouched place may be closer than a ground place. Set on half of the test crowns
ALIKE, MOST, FEWEST = 0.08, 0.8, 5      # mm, share and number of crowns for one shared cause. Set on half of the test crowns
SOME = 12             # points, so that one bad scan point decides nothing


def gaps(points, opposing, reach=0.35):
    """Straight up from each point to the opposing teeth, in mm. NaN where there is nothing above."""
    dist, idx = cKDTree(opposing[:, :2]).query(points[:, :2], 6, distance_upper_bound=reach)
    there = np.isfinite(dist)
    high = np.where(there, np.r_[opposing[:, 2], 0][idx], np.inf)
    first = high < high.min(1)[:, None] + 0.6                          # the surface that is met first
    weight = np.where(there & first, 1 / np.maximum(dist, 0.02), 0)
    total = weight.sum(1)
    return np.where(there.sum(1) >= 3, (weight * np.where(there, high, 0)).sum(1) / np.maximum(total, 1e-9) - points[:, 2], np.nan)


def smallest(gap):
    gap = np.sort(gap[np.isfinite(gap)])
    return float(np.median(gap[:SOME])) if len(gap) >= SOME else None


def in_place(design, normals, opposing):
    """False when the opposing teeth are clearly not where they should be: right above the crown."""
    gap = gaps(design[normals[:, 2] > 0.3], opposing)
    low = smallest(gap)
    return low is not None and -1.0 < low < 1.5 and np.isfinite(gap).mean() > 0.4


def height(design, normals, opposing, found):
    """What one crown says about the height of the bite: `closer` is how much closer the teeth came than in the files.

    A crown that wasn't ground says only that the teeth didn't come closer than its smallest gap, `room`.
    """
    high = [r["now"] for r in found if r["bite"]]
    return {"closer": max(high) if high else None, "ground": bool(found), "room": smallest(gaps(design[normals[:, 2] > 0.3], opposing))}


def shared_cause(crowns):
    """Did the teeth come closer by about the same amount on most crowns? Then one cause is likelier than many.

    `crowns`: results of height(). Crowns ground for another reason say nothing and are left out.
    """
    high = [c["closer"] for c in crowns if c["closer"] is not None]
    room = [c["room"] for c in crowns if not c["ground"] and c["room"] is not None]
    out = {"high": len(high), "of": len(high) + len(room), "enough": len(high) >= FEWEST, "shared": False, "agree": 0, "closer": None}
    if not high:
        return out
    fits = lambda h: [x for x in high if abs(x - h) <= ALIKE]
    agree = lambda h: len(fits(h)) + sum(r >= h - 0.1 for r in room)       # grinding under 0.1 mm is not found
    best = max(high, key=lambda h: (agree(h), -sum(abs(x - h) for x in fits(h))))
    out.update(agree=len(fits(best)), closer=float(np.median(fits(best))))
    out["shared"] = bool(len(fits(best)) >= FEWEST and agree(best) >= MOST * out["of"])
    return out


def verdict(was, now, rest):
    """True: the bite explains it. False: it doesn't. None: too close to say, or no opposing tooth there."""
    if was is None or now is None or rest is None or AGREES < now - rest < SPEAKS_AGAINST:
        return None
    return now - rest <= AGREES


def reasons(design, normals, cut, spots, opposing):
    """For each ground place: gap in the design, gap now, and whether the bite explains it (None if it can't be said)."""
    biting = normals[:, 2] > 0.3
    before = np.where(biting, gaps(design, opposing), np.nan)
    after = np.where(biting, gaps(design - normals * cut[:, None], opposing), np.nan)
    at = np.array([s["at"] for s in spots]).reshape(-1, 3)
    part = np.linalg.norm(design[:, None] - at[None], axis=2).argmin(1) if len(at) else np.zeros(len(design), int)
    ground = cut > 0.03
    rest = smallest(after[(cut < 0.01) & (cKDTree(design[ground]).query(design)[0] > 0.4 if ground.any() else True)])
    out = []
    for k in range(len(at)):
        here = ground & (part == k)
        was, now = smallest(before[here]), smallest(after[here])
        out.append({"was": was, "now": now, "rest": rest, "bite": verdict(was, now, rest)})
    return out
