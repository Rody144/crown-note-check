"""Draw the crown between its neighbours, seen from above.

python picture.py CASE.zip      writes results/crown.png (no names, no case number)
"""
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from measure import read_points


def draw(crown, prep, opposing, px=26, half=(15.5, 9.0)):
    centre = crown.mean(0)
    up = np.linalg.svd(prep[::20] - prep[::20].mean(0), full_matrices=False)[2][2]
    up = up * np.sign((opposing.mean(0) - prep.mean(0)) @ up)
    level = prep - centre
    level = level - np.outer(level @ up, up)
    ring = level[(np.linalg.norm(level, axis=1) > 6) & (np.linalg.norm(level, axis=1) < 11) & ((prep - centre) @ up > 0)]
    row = np.linalg.svd(ring, full_matrices=False)[2][0]           # direction of the row of teeth
    row = row * np.sign((prep.mean(0) - centre) @ row)
    axes = np.c_[row, np.cross(up, row), up]
    points = (np.vstack([prep, crown]) - centre) @ axes
    is_crown = np.r_[np.zeros(len(prep)), np.ones(len(crown))]
    keep = (abs(points[:, 0]) < half[0]) & (abs(points[:, 1]) < half[1])
    points, is_crown = points[keep], is_crown[keep]
    order = np.argsort(points[:, 2])
    ij = ((points[:, :2] + half) * px).astype(int)[order]
    height = np.full((int(2 * half[1] * px) + 1, int(2 * half[0] * px) + 1), -50, np.float32)
    label = np.zeros_like(height)
    height[ij[:, 1], ij[:, 0]] = points[order, 2]
    label[ij[:, 1], ij[:, 0]] = is_crown[order]
    height = cv2.morphologyEx(height, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    label = cv2.medianBlur(cv2.morphologyEx(label, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), 5)
    filled = cv2.morphologyEx(height, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
    count, part, stats, _ = cv2.connectedComponentsWithStats((height <= -49).astype(np.uint8))
    small = np.isin(part, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] < 900])
    height = np.where(small, filled, height)                        # fill pin holes in the scan
    solid = height > -49
    smooth = cv2.GaussianBlur(np.where(solid, height, points[:, 2].min()).astype(np.float32), (0, 0), 2.6)
    gy, gx = np.gradient(smooth * px * 0.6)
    light = np.clip((-0.4 * gx + 0.5 * gy + 1) / np.sqrt(gx ** 2 + gy ** 2 + 1) * 0.78 + 0.14, 0, 1)
    tint = cv2.GaussianBlur((label > 0.5).astype(np.float32), (0, 0), 1.5)[..., None]
    colour = tint * [0.66, 0.90, 1.0] + (1 - tint) * [0.80, 0.78, 0.76]
    image = np.where(solid[..., None], light[..., None] * colour, np.array([247, 250, 250]) / 255)
    return (image[::-1][:-26] * 255).astype(np.uint8)             # the last rows are the ragged edge of the crop


if __name__ == "__main__":
    case = zipfile.ZipFile(sys.argv[1])
    files = [next(n for n in case.namelist() if re.search(p, n)) for p in
             (r"/CAD/Crown \d+\.dcm$", r"/Raw Preparation scan\.dcm$", r"/Raw Antagonist scan\.dcm$")]
    out = Path(__file__).with_name("results") / "crown.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), draw(*(read_points(case.read(n)) for n in files)))
    print("saved", out.name)
