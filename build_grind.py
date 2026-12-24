"""Prepare the "after the dentist" part of the web page.

python build_grind.py CASES.json      CASES.json: ["case.zip", ...]

Every crown is ground on the computer. In six of the eight the same place is ground on purpose, and the
page shows only what grind.py found in the simulated scans. Names and case numbers are not copied.
"""
import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PX, HALF, CELL = 26, (15.5, 9.0), 6
PLAN = [["front-cheek"], ["front-cheek", "back-tongue"], [], ["front-cheek"], ["back-cheek"], ["front-cheek"], ["front-cheek", "back-cheek"], ["front-cheek"]]


def zone(x, y):
    """Part of the biting surface. x: -1 back to 1 front, y: -1 tongue to 1 cheek."""
    if max(abs(x), abs(y)) < 0.25:
        return "middle"
    return ("front" if x > 0 else "back") + "-" + ("cheek" if y > 0 else "tongue")


def job(args):
    import cv2
    from scipy.spatial import cKDTree
    import grind
    import simulate
    from measure import layers, outline_mask, read_points
    from picture import CUT, draw, view
    k, path = args
    case = zipfile.ZipFile(path)
    name = [next(n for n in case.namelist() if re.search(p, n)) for p in (r"/CAD/Crown \d+\.dcm$", r"/Raw Preparation scan\.dcm$", r"/Raw Antagonist scan\.dcm$")]
    crown, prep, opposing = (read_points(case.read(n)) for n in name)
    centre, axes = view(crown, prep, opposing)
    c, p = (crown - centre) @ axes, (prep - centre) @ axes
    cheek = -np.sign(p[:, 1].mean())                                  # away from the middle of the arch
    die = p[outline_mask(c[:, :2], p[:, :2])]
    flat, covered = layers(c)
    out = np.where((cKDTree(die).query(c)[0] > 0.45) & ~(flat & covered))[0]
    out = out[c[out, 2] > np.percentile(c[out, 2], 8)]
    d = c[out]
    n = grind.outward(d)
    middle, half = (d[:, :2].max(0) + d[:, :2].min(0)) / 2, np.ptp(d[:, :2], axis=0) / 2
    where = (d[:, :2] - middle) / half * [1, cheek]
    rng, loss = np.random.default_rng(40 + k), np.zeros(len(d))
    for z in PLAN[k]:
        sx, sy = (1 if z.startswith("front") else -1), (1 if z.endswith("cheek") else -1)
        ok = np.where((where[:, 0] * sx > 0.25) & (where[:, 0] * sx < 0.7) & (where[:, 1] * sy > 0.25) & (where[:, 1] * sy < 0.7) & (n[:, 2] > 0.5))[0]
        loss = np.maximum(loss, simulate.facet(d, n, ok[np.argmax(d[ok, 2])], rng.uniform(0.18, 0.34), rng))
    scan = simulate.rescan(d - n * loss[:, None], n, rng)
    missing = grind.removed(d, n, grind.align(scan, d, n))            # from here on only the scan is used
    found = grind.spots(d, missing, n)
    after = c.copy()
    after[out] = d - n * loss[:, None]
    letter = "abcdefgh"[k]
    for tag, shape in (("before", crown), ("after", after @ axes.T + centre)):
        cv2.imwrite(str(HERE / "web" / "ground" / f"{letter}-{tag}.jpg"), draw(shape, prep, opposing), [cv2.IMWRITE_JPEG_QUALITY, 88])
    pixel = lambda q: np.c_[(q[:, 0] + HALF[0]) * PX, 2 * HALF[1] * PX - (q[:, 1] + HALF[1]) * PX]
    width, height = int(2 * HALF[0] * PX) + 1, int(2 * HALF[1] * PX) + 1 - CUT
    cols, rows = width // CELL + 1, height // CELL + 1
    show = np.zeros((rows, cols))
    near = np.isfinite(missing) & (missing > 0.04) & (np.min([np.linalg.norm(d - s["at"], axis=1) for s in found], axis=0) < 1.7 if found else False)
    xy = (pixel(d[near]) / CELL).astype(int)
    np.maximum.at(show, (xy[:, 1], xy[:, 0]), missing[near])
    spots = [{"zone": zone(*((s["at"][:2] - middle) / half * [1, cheek])), "depth": round(s["depth"], 2), "at": [round(float(v)) for v in pixel(s["at"][None])[0]]} for s in found]
    return {"id": letter, "tooth": int(re.search(r"Crown (\d+)\.dcm$", name[0]).group(1)), "size": [width, height], "cell": CELL, "cols": cols, "cheek_on_top": bool(cheek > 0),
            "loss": [int(round(v * 100)) for v in show.ravel()], "spots": spots, "planned": PLAN[k]}


if __name__ == "__main__":
    (HERE / "web" / "ground").mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(job, enumerate(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))))
    for r in rows:
        print(r["id"], "#", r["tooth"], "ground:", r["planned"], "| found:", [(s["zone"], s["depth"]) for s in r["spots"]])
    for r in rows:
        del r["planned"]                                              # the page gets only what was found
    text = re.sub(r"\[[\d,\s]+\]", lambda m: re.sub(r"\s+", "", m.group(0)), json.dumps(rows, indent=1))
    (HERE / "web" / "ground.js").write_text("const GROUND = " + text + ";\n", encoding="utf-8", newline="\n")
