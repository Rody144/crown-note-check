"""Compare several crowns with their later scans and find a place that is ground again and again.

check_scan.py finds the ground places of one crown. Here each place gets a name, such as "front, cheek
side", so crowns can be counted together. For that a person marks the cheek side on a picture of the crown
and gives the tooth number. Everything else follows from these two.
"""
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binom

ZONES = ["front-cheek", "back-cheek", "front-tongue", "back-tongue", "middle"]
FEWEST = 5            # crowns, with less than this no pattern is reported
MOST = 12             # crowns in one go
PX = 28               # pixels per mm in the picture
DESIGN, SCAN, OPPOSING = r"design|cad", r"scan|after|ground", r"opposing|antagonist"


def pair_files(paths):
    """Match designs and scans by name: "3_design.stl" belongs to "3_scan.stl", and "3_opposing.stl" may be added.

    Returns (name, design, scan, opposing or None) for each crown, and the names left over.
    """
    pairs, left = {}, []
    for path in map(Path, paths):
        stem = path.stem.lower()
        kinds = [k for k, words in (("design", DESIGN), ("scan", SCAN), ("opposing", OPPOSING)) if re.search(words, stem)]
        if kinds == ["scan", "opposing"]:                              # such as "3_opposing_scan"
            kinds = ["opposing"]
        key = re.sub(r"[\W_]+", "", re.sub(f"{DESIGN}|{SCAN}|{OPPOSING}", "", stem))
        if len(kinds) != 1 or kinds[0] in pairs.get(key, {}):
            left.append(path.name)
        else:
            pairs.setdefault(key, {})[kinds[0]] = path
    whole = {k: (p["design"], p["scan"], p.get("opposing")) for k, p in pairs.items() if "design" in p and "scan" in p}
    left += [q.name for k, p in pairs.items() if k not in whole for q in p.values()]
    in_order = sorted(whole, key=lambda k: [int(t) if t.isdigit() else 0 for t in re.findall(r"\d+", k)] or [0])
    return [(k, *whole[k]) for k in in_order], sorted(left)


def picture(points, colours, seen):
    """The crown from above. `colours` are linear light, as in the 3D file. Also returns the middle of the picture in mm."""
    top, light = points[seen], np.clip(colours[seen], 0, 1) ** (1 / 2.2)
    middle, half = (top[:, :2].max(0) + top[:, :2].min(0)) / 2, np.ptp(top[:, :2], axis=0).max() / 2 + 0.8
    ticks = np.arange(-half, half, 1 / PX)
    x, y = np.meshgrid(ticks, -ticks)
    dist, near = cKDTree(top[:, :2] - middle).query(np.c_[x.ravel(), y.ravel()], 3)
    weight = 1 / (dist + 0.02)
    image = (light[near] * weight[..., None]).sum(1) / weight.sum(1)[:, None]
    image[dist[:, 0] > 0.3] = 1
    return (image.reshape(*x.shape, 3) * 255).astype(np.uint8), middle


def front(cheek, tooth):
    """Direction of the front (towards the middle of the smile), seen from the biting side. `tooth` is 1 to 32."""
    side = 1 if 9 <= tooth <= 16 or 25 <= tooth <= 32 else -1
    return side * np.array([-cheek[1], cheek[0]])


def zone(x, y):
    """Part of the biting surface. x: -1 back to 1 front, y: -1 tongue to 1 cheek."""
    if max(abs(x), abs(y)) < 0.25:
        return "middle"
    return ("front" if x > 0 else "back") + "-" + ("cheek" if y > 0 else "tongue")


def name_places(outline, at, cheek, tooth):
    """Names of the places `at` (mm, from above) on a crown with this outline, with the cheek in direction `cheek`."""
    cheek = np.asarray(cheek, float) / np.linalg.norm(cheek)
    axes = np.c_[front(cheek, tooth), cheek]
    flat, spots = outline @ axes, np.reshape(at, (-1, 2)) @ axes
    middle, half = (flat.max(0) + flat.min(0)) / 2, np.ptp(flat, axis=0) / 2
    return [zone(*s) for s in (spots - middle) / half]


def pattern(crowns):
    """Count the ground places over all crowns. `crowns`: for each one a list of (zone, depth), empty if not ground.

    A place counts as repeated only if that many crowns would rarely share it by chance.
    """
    n = len(crowns)
    count = {z: sum(any(z == name for name, _ in c) for c in crowns) for z in ZONES}
    top = max(ZONES, key=count.get)
    depths = [max(d for name, d in c if name == top) for c in crowns if any(name == top for name, _ in c)]
    share = (sum(count.values()) - count[top] + 1) / (3 * n + 2)         # how often the other places are ground
    chance = 4 * binom.sf(count[top] - 1, n, share) if count[top] else 1.0
    return {"crowns": n, "count": count, "top": top, "depth": float(np.mean(depths)) if depths else 0.0,
            "enough": n >= FEWEST, "repeated": bool(n >= FEWEST and chance < 0.05)}
