"""Test grind.py on real scans of 32 printed crowns.

python real_scans/crowns.py untouched     compare each printed crown with its design
python real_scans/crowns.py choose        grind the scans of crowns 2, 4, 6, 8 on the computer, try several limits
python real_scans/crowns.py test 0.10     the same on crowns 1, 3, 5, 7, with the chosen limit

Data: 01_Raw_Scans.zip from https://figshare.com/articles/dataset/34067511 (He et al., CC BY 4.0),
unpacked into data/printed_crowns/raw.
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

from scans import DATA, Rotation, apply, cKDTree, normals, np, read_stl, step

import grind

RAW, SAVED = DATA / "printed_crowns/raw/01_Raw_Scans", DATA / "printed_crowns/placed.pkl"
LIMITS = (0.06, 0.08, 0.10, 0.12, 0.14)


def fill(points, faces):
    """More points on the same surface: the middle of every triangle and edge."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    return np.r_[points, points[faces].mean(1), (a + b) / 2, (b + c) / 2, (c + a) / 2]


def outside(points, cloud, looks=60, cell=0.35, slack=0.3):
    """True for points visible from above or the side. The hollow inside is visible only from below."""
    k = np.arange(looks) + 0.5
    z, turn, seen = k / looks, k * 2.399963, np.zeros(len(points), bool)
    for d in np.c_[np.cos(turn) * np.sqrt(1 - z * z), np.sin(turn) * np.sqrt(1 - z * z), z]:
        a = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0])
        a /= np.linalg.norm(a)
        flat = np.c_[a, np.cross(d, a)]
        low = (cloud @ flat).min(0)
        q = ((cloud @ flat - low) / cell).astype(int)
        nearest = np.full((q[:, 0] * 4096 + q[:, 1]).max() + 9000, -1e9)
        np.maximum.at(nearest, q[:, 0] * 4096 + q[:, 1], cloud @ d)
        g = np.clip(((points @ flat - low) / cell).astype(int), 0, 4000)
        seen |= points @ d > nearest[np.minimum(g[:, 0] * 4096 + g[:, 1], len(nearest) - 1)] - slack
    return seen


def pull(points, design, direction, tree, move, rounds):
    for _ in range(rounds):
        moved = apply(move, points)
        dist, idx = tree.query(moved)
        move = step(moved, design[idx], direction[idx], dist <= np.quantile(dist, 0.8), 0.3) @ move
    dist = np.sort(tree.query(apply(move, points))[0])[:int(0.8 * len(points))]
    return float(np.sqrt(np.mean(dist ** 2))), move


def place(scan, design, direction):
    """The scans lie in any direction, so try 160 starting turns and keep the best fit."""
    some = scan[np.random.default_rng(0).choice(len(scan), 700)]
    tree, starts = cKDTree(design), []
    for turn in Rotation.random(160, random_state=0).as_matrix():
        move = np.eye(4)
        move[:3, :3], move[:3, 3] = turn, design.mean(0) - turn @ scan.mean(0)
        starts.append((pull(some, design, direction, tree, move, 12)[0], move))
    best = sorted(starts, key=lambda s: s[0])[:6]
    return min((pull(some, design, direction, tree, m, 60) for _, m in best), key=lambda r: r[0])[1]


def untouched(name):
    group, number = name
    points, faces = read_stl(RAW / f"Reference_Models/DG-{group}-C.stl")
    direction, points = normals(points, faces), points - points.mean(0)
    middle = np.linalg.norm(points[:, :2], axis=1) < 1.5
    up = 1 if points[middle, 2].mean() > 0 else -1
    points, direction = points * [1, up, up], direction * [1, up, up]
    out = outside(points, fill(points, faces))
    scan, scan_faces = read_stl(RAW / f"Main_Specimens/{group}/{group}-R-{number}-C.stl")
    cloud = fill(apply(place(scan, points, direction), scan), scan_faces)
    cloud = cloud[outside(cloud, cloud)]
    keep = out & (points[:, 2] > np.percentile(points[out, 2], 8))
    design, direction = points[keep], direction[keep]
    placed = grind.align(cloud, design, direction)
    return {"id": f"{group}-{number}", "design": design, "normals": direction, "scan": placed, "loss": grind.removed(design, direction, placed)}


def cut(scan, direction, rng, places):
    """Grind flat facets into high places of the scan. Returns what was taken away and where."""
    area = np.median(cKDTree(scan).query(scan[::9], 7)[0][:, 6]) ** 2 * np.pi / 7
    top = np.where((direction[:, 2] > 0.5) & (scan[:, 2] > np.percentile(scan[:, 2], 55)))[0]
    loss, true = np.zeros(len(scan)), []
    for _ in range(places):
        for _ in range(40):
            i = rng.choice(top)
            near = np.where(np.linalg.norm(scan - scan[i], axis=1) < 1)[0]
            i = near[np.argmax(scan[near, 2])]
            if all(np.linalg.norm(scan[i] - t["at"]) > 3 for t in true):
                break
        depth, n = rng.uniform(0.08, 0.35), direction[i] + rng.normal(0, 0.12, 3)
        n /= np.linalg.norm(n)
        near = (np.linalg.norm(scan - scan[i], axis=1) < 1.6) & (direction @ n > 0.3)
        height = (scan - scan[i]) @ n
        gone = np.where(near, np.maximum(height - height[near].max() + depth, 0), 0)
        loss = np.maximum(loss, gone)
        true.append({"at": np.average(scan[gone > 0], axis=0, weights=gone[gone > 0]), "depth": depth, "area": float((gone > 0.06).sum() * area)})
    return loss, true


def ground(args):
    crown, seed, limits = args
    scan, design, n = crown["scan"], crown["design"], crown["normals"]
    direction, out = grind.outward(scan), []
    for round_ in range(5):                                            # round 0: nothing is ground
        rng = np.random.default_rng([seed, round_])
        loss, true = cut(scan, direction, rng, 1 + (round_ - 1) % 2) if round_ else (np.zeros(len(scan)), [])
        later = (scan - direction * loss[:, None]) @ Rotation.from_rotvec(rng.normal(0, 0.06, 3)).as_matrix().T + rng.normal(0, 0.3, 3)
        missing = grind.removed(design, n, grind.align(later, design, n))
        for limit in limits:
            found, used, rows = grind.spots(design, missing, n, least=limit), set(), []
            for t in true:
                far = {j: np.linalg.norm(f["at"] - t["at"]) for j, f in enumerate(found) if j not in used}
                j = min(far, key=far.get, default=None)
                hit = j is not None and far[j] < 1.2
                if hit:
                    used.add(j)
                rows.append({"area": t["area"], "found": hit, "off": far[j] if hit else None, "error": found[j]["depth"] - t["depth"] if hit else None})
            out.append((limit, round_, rows, len(found) - len(used)))
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "untouched":
        with ProcessPoolExecutor(6) as pool:
            crowns = list(pool.map(untouched, [(f"G{g}", k) for g in range(1, 5) for k in range(1, 9)]))
        SAVED.write_bytes(pickle.dumps(crowns))
        for limit in LIMITS:
            print(f"limit {limit:.2f} mm: {sum(bool(grind.spots(c['design'], c['loss'], c['normals'], least=limit)) for c in crowns)} of {len(crowns)} untouched crowns marked")
    else:
        even, limits = what == "choose", LIMITS if what == "choose" else (float(sys.argv[2]),)
        crowns = [c for c in pickle.loads(SAVED.read_bytes()) if (int(c["id"][-1]) % 2 == 0) == even]
        with ProcessPoolExecutor(6) as pool:
            done = [x for part in pool.map(ground, [(c, (1000 if even else 5000) + k, limits) for k, c in enumerate(crowns)]) for x in part]
        for limit in limits:
            part = [x for x in done if x[0] == limit]
            rows = [r for x in part for r in x[2]]
            large, hit = [r for r in rows if r["area"] >= 0.5], [r for r in rows if r["found"]]
            small = [r for r in rows if r["area"] < 0.5]
            print(f"limit {limit:.2f} mm | untouched, wrongly marked: {sum(x[3] > 0 for x in part if x[1] == 0)} of {len(crowns)} | places of 0.5 mm2 or more: {sum(r['found'] for r in large)} of {len(large)}"
                  f" | smaller: {sum(r['found'] for r in small)} of {len(small)} | extra places on ground crowns: {sum(x[3] for x in part if x[1])} | off {np.median([r['off'] for r in hit]):.2f} mm, depth {np.median([r['error'] for r in hit]):+.2f} mm")
