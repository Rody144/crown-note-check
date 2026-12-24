"""Compare real teeth three years apart with what other researchers measured on the same teeth.

python real_scans/teeth.py match        find each side of the jaw again in the later scan, by shape
python real_scans/teeth.py measure      material lost on the second molars, next to the published values
python real_scans/teeth.py picture      draw docs/real_teeth.png

Data: 8 scans of 4 baboons from https://zenodo.org/records/11801183 (CC0) in data/baboons.
Published values: supplement of https://doi.org/10.7717/peerj.17614 (CC BY).
The tooth ranges below were read from pictures of the scans before anything was measured.
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

from scans import DATA, HERE, apply, cKDTree, normals, np, read_stl, step

import grind

FOLDER, SAVED = DATA / "baboons", DATA / "baboons/matched.pkl"
ANIMALS = ("826", "443", "656", "362")
# animal, side in the 1999 file, jaw, from-to along the jaw in mm, published: deepest loss (um), volume lost (mm3)
TEETH = [("826", 2, "lower", -5, 7, 908.3, 15.94), ("826", 0, "upper", 1, 12, 743.8, 14.68),
         ("443", 2, "lower", -7, 4, 754.2, 8.54), ("443", 1, "upper", -4, 6.5, 560.3, 2.78),
         ("656", 2, "lower", -8, 4, 248.5, 3.76), ("656", 0, "upper", -6, 6, 519.9, 3.40),
         ("362", 3, "lower", -6, 6, 918.4, 15.63), ("362", 1, "upper", 0, 12, 1119.6, 32.25)]


def sides(animal, year):
    """Each file holds separate pieces, one for every scanned side of the jaw. Lay each one flat."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    path = next(p for p in sorted(FOLDER.glob(f"W {animal} cast *.stl")) if p.stem.endswith(year))
    points, faces = read_stl(path)
    direction = normals(points, faces)
    edges = np.r_[faces[:, :2], faces[:, 1:]]
    piece = connected_components(coo_matrix((np.ones(len(edges)), edges.T), (len(points),) * 2), directed=False)[1]
    out = []
    for k in np.where(np.bincount(piece) > 0.05 * len(points))[0]:
        p, n = points[piece == k], direction[piece == k]
        axes = np.linalg.svd(p[::20] - p.mean(0), full_matrices=False)[2]
        up = axes[2] * np.sign((n @ axes[2]).mean())
        turn = np.c_[axes[0], np.cross(up, axes[0]), up]
        out.append(((p - p.mean(0)) @ turn, n @ turn))
    return out


def fit(points, target, direction, tree, move, rounds, keep, start, end):
    for i in range(rounds):
        moved = apply(move, points)
        dist, idx = tree.query(moved)
        use = dist < max(end, start * 0.85 ** i)
        if use.sum() < 60:
            return 0.0, move
        gap = abs(np.einsum("ij,ij->i", target[idx] - moved, direction[idx]))
        move = step(moved, target[idx], direction[idx], use & (gap <= np.quantile(gap[use], keep)), 0.2) @ move
    return float((tree.query(apply(move, points))[0] < 0.25).mean()), move


def match(args):
    animal, i, j, (later, _), (first, direction) = args
    rng = np.random.default_rng(0)
    few, rough, rough_n = later[rng.choice(len(later), 1200)], first[::6], direction[::6]
    tree, tries = cKDTree(rough), []
    for flip in (1.0, -1.0):
        for shift in np.arange(-24, 25, 3.0):
            move = np.diag([flip, flip, 1.0, 1.0])
            move[0, 3] = shift
            tries.append(fit(few, rough, rough_n, tree, move, 22, 0.8, 4, 0.6))
    move = max(tries, key=lambda t: t[0])[1]
    return animal, i, j, *fit(later[rng.choice(len(later), 8000)], first, direction, cKDTree(first), move, 25, 0.7, 0.6, 0.3)


def measure(tooth):
    first, later, move, start, end = tooth
    d, n = first
    here = (d[:, 0] > start + 0.3) & (d[:, 0] < end - 0.3)
    top = np.percentile(d[here, 2], 98)
    here &= d[:, 2] > top - 5
    d, n = d[here], n[here]
    q = apply(move, later[0])
    q = q[(q[:, 0] > start - 1) & (q[:, 0] < end + 1) & (q[:, 2] > top - 7)]
    q = grind.align(q[cKDTree(d).query(q)[0] < 1.5], d, n)
    loss = grind.removed(d, n, q, far=2.0)                             # teeth lose more than crowns
    biting = loss[(n[:, 2] > 0.3) & (d[:, 2] > top - 4) & np.isfinite(loss)]
    area = np.median(cKDTree(d).query(d[::9], 7)[0][:, 6]) ** 2 * np.pi / 7
    return float(np.quantile(biting, 0.995) * 1000), float(np.maximum(biting, 0).sum() * area)


def picture(jaws, pairs):
    import cv2
    px, low, rows = 0.07, np.array([-29, -9.0]), []

    def draw(p, n, loss=None):
        g = ((p[:, :2] - low) / px).astype(int)
        wide, high = int(58 / px), int(18 / px)
        o = np.where((g >= 0).all(1) & (g[:, 0] < wide) & (g[:, 1] < high))[0]
        o = o[np.argsort(p[o, 2])]
        colour = np.clip(60 + 185 * (n @ [0.3, 0.4, 0.87]), 0, 255)[:, None] * np.ones(3)
        if loss is not None:
            t = np.clip((np.nan_to_num(loss) - 0.1) / 0.5, 0, 1)[:, None]
            colour = np.where(t > 0, colour * (0.55 - 0.55 * t) + np.array([0, 40, 255]) * (0.45 + 0.55 * t) * 0.9, colour)
        image = np.full((high, wide, 3), 35, np.uint8)
        image[g[o, 1], g[o, 0]] = colour[o]
        return cv2.medianBlur(cv2.dilate(image, np.ones((2, 2)))[::-1].copy(), 3)

    for animal, i, start, end in (("826", 0, -10, 24), ("362", 1, -11, 23)):
        (d, n), (j, move) = jaws[animal][0][i], pairs[animal, i]
        q, m = jaws[animal][1][j]
        q, m = apply(move, q), m @ move[:3, :3].T
        dist, idx = cKDTree(q).query(d)
        loss = np.where((dist < 1.5) & (n[:, 2] > 0.25), -np.einsum("ij,ij->i", q[idx] - d, n), 0)
        row = [draw(d, n), draw(q, m), draw(d, n, loss)]
        for k, text in enumerate(("1999", "2002", "Red = worn away")):
            part = cv2.resize(row[k][:, int((start + 29) / px):][:, :485], None, fx=1.3, fy=1.3, interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(part, (0, 0), (18 * len(text) + 12, 38), (35, 35, 35), -1)
            cv2.putText(part, text, (10, 27), 0, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            row[k] = np.pad(part, ((4, 4), (4, 4), (0, 0)), constant_values=255)
        rows.append(np.hstack(row))
    cv2.imwrite(str(HERE.parent / "docs/real_teeth.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "match":
        jaws, pairs = {a: (sides(a, "1999"), sides(a, "2002")) for a in ANIMALS}, {}
        with ProcessPoolExecutor(6) as pool:
            tried = list(pool.map(match, [(a, i, j, q, d) for a in ANIMALS for i, d in enumerate(jaws[a][0]) for j, q in enumerate(jaws[a][1])]))
        for a in ANIMALS:
            for i in range(len(jaws[a][0])):
                _, _, j, share, move = max((t for t in tried if t[:2] == (a, i)), key=lambda t: t[3])
                if share == max(t[3] for t in tried if t[0] == a and t[2] == j):
                    pairs[a, i] = (j, move)
                    print(f"animal {a}: side {i} in 1999 is side {j} in 2002 ({share:.0%} of the surface within 0.25 mm)")
        SAVED.write_bytes(pickle.dumps((jaws, pairs)))
    else:
        jaws, pairs = pickle.loads(SAVED.read_bytes())
        if what == "picture":
            picture(jaws, pairs)
            sys.exit()
        with ProcessPoolExecutor(6) as pool:
            ours = list(pool.map(measure, [(jaws[a][0][i], jaws[a][1][pairs[a, i][0]], pairs[a, i][1], s, e) for a, i, _, s, e, _, _ in TEETH]))
        print("second molar    volume lost, mm3 (here / published)    deepest loss, um (here / published)")
        for (a, _, jaw, _, _, deep, volume), (d, v) in zip(TEETH, ours):
            print(f"{a} {jaw}       {v:5.1f} / {volume:5.1f}                          {d:5.0f} / {deep:5.0f}")
        ours, theirs = np.array(ours), np.array([[t[5], t[6]] for t in TEETH])
        print(f"correlation: volume {np.corrcoef(ours[:, 1], theirs[:, 1])[0, 1]:.2f}, deepest {np.corrcoef(ours[:, 0], theirs[:, 0])[0, 1]:.2f}")
