"""Compare the design of a crown with a later scan of the same crown, both as STL files in any position.

The parts that find the ground places are in grind.py. This file reads the files, turns the design so the
biting side is up, finds the scan's position by itself, and refuses pairs that don't fit together.
"""
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import bite
import edge
import grind
import seat

MOST_TRIANGLES = 1_500_000
KEEP = 24_000                    # points of the design that are compared
SAME = 0.72                      # share of the surface within 0.15 mm. Right pairs gave 0.82 or more, wrong pairs 0.62 or less


class Problem(ValueError):
    """Something about the files that the user can fix. The text is a key, see texts in space/app.py."""


def read_stl(path):
    """Points and triangles of an STL file, binary or text."""
    raw = Path(path).read_bytes()
    count = struct.unpack("<I", raw[80:84])[0] if len(raw) >= 84 else 0
    if count and len(raw) >= 84 + 50 * count:
        if count > MOST_TRIANGLES:
            raise Problem("too_big")
        corners = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)["v"].reshape(-1, 3)
    elif raw[:300].lstrip().lower().startswith(b"solid"):
        rows = [line.split()[1:4] for line in raw.splitlines() if line.split()[:1] == [b"vertex"]]
        try:
            corners = np.array(rows, float).reshape(-1, 3)
        except ValueError:
            raise Problem("not_stl") from None
    else:
        raise Problem("not_stl")
    if len(corners) < 3000 or len(corners) % 3 or not np.isfinite(corners).all():
        raise Problem("not_stl" if len(corners) < 3 or len(corners) % 3 else "too_few")
    points, index = np.unique(corners.astype(float).round(4), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    return points, faces[good]


def normals(points, faces):
    a, b, c = (points[faces[:, k]] for k in range(3))
    cross, out = np.cross(b - a, c - a), np.zeros_like(points)
    for k in range(3):
        np.add.at(out, faces[:, k], cross)
    length = np.linalg.norm(out, axis=1)
    flat = length > 1e-9                                               # a folded spot in a low-detail file has no direction of its own
    out[flat] /= length[flat][:, None]
    if flat.any() and not flat.all():
        out[~flat] = out[flat][cKDTree(points[flat]).query(points[~flat])[1]]
    return out


def refine(points, faces, longest=0.4):
    """Split large triangles, so a simple file still has enough points to compare and colour."""
    for _ in range(6):
        corner = points[faces]
        big = np.linalg.norm(corner - np.roll(corner, 1, axis=1), axis=2).max(1) > longest
        if not big.any() or len(faces) > 400_000:
            break
        a, b, c = faces[big].T
        pairs = np.sort(np.r_[np.c_[a, b], np.c_[b, c], np.c_[c, a]], axis=1)
        edges, index = np.unique(pairs, axis=0, return_inverse=True)
        ab, bc, ca = (index.reshape(-1) + len(points)).reshape(3, -1)
        points = np.r_[points, points[edges].mean(1)]
        faces = np.r_[faces[~big], np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]]
    return points, faces


def fill(points, faces, spacing=0.13):
    """Points spread over the surface, at most about `spacing` mm apart, whatever the triangle size."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    many = np.minimum(np.ceil(area / spacing ** 2 * 1.5), 400).astype(int)
    which, rng = np.repeat(np.arange(len(faces)), many), np.random.default_rng(0)
    u, v = rng.random((2, len(which)))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    cloud = np.r_[points, a[which] + u[:, None] * (b - a)[which] + v[:, None] * (c - a)[which]]
    return cloud[np.unique((cloud / (spacing * 0.6)).round().astype(int), axis=0, return_index=True)[1]]


def sphere(count):
    k = np.arange(count) + 0.5
    z, turn = 1 - 2 * k / count, k * 2.399963
    return np.c_[np.cos(turn) * np.sqrt(1 - z * z), np.sin(turn) * np.sqrt(1 - z * z), z]


def across(d):
    a = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0])
    a /= np.linalg.norm(a)
    return np.c_[a, np.cross(d, a)]


def visible(points, cloud, d, cell=0.35, slack=0.3):
    """True for points that nothing covers when looking from direction d."""
    flat = across(d)
    low = np.minimum((cloud @ flat).min(0), (points @ flat).min(0))
    q, g = ((cloud @ flat - low) / cell).astype(int), ((points @ flat - low) / cell).astype(int)
    nearest = np.full(np.maximum(q.max(0), g.max(0)) + 1, -1e9)
    np.maximum.at(nearest, (q[:, 0], q[:, 1]), cloud @ d)
    return points @ d > nearest[g[:, 0], g[:, 1]] - slack


def lower_edge(points, cloud, ways):
    """Points on the edge of the crown, where the outside meets the hollow inside."""
    out = np.any([visible(points, cloud, d) for d in ways[::max(1, len(ways) // 60)]], axis=0)
    near = cKDTree(points[~out]).query(points[out])[0] < 0.25
    edge = points[out][near]
    if len(edge) < 50:
        raise Problem("not_hollow")
    return edge


def biting_side_up(cloud):
    """Turn the design so the hollow side is down: the inside is then hidden from above and from every side."""
    ways, some = sphere(400), cloud[np.random.default_rng(0).choice(len(cloud), min(6000, len(cloud)), replace=False)]
    seen = np.array([visible(some, cloud, d) for d in ways])
    hidden = np.array([1 - seen[ways @ up >= 0].any(0).mean() for up in ways])
    if hidden.max() < 0.2:
        raise Problem("not_hollow")
    up = ways[hidden > hidden.max() - 0.01].mean(0)                    # the middle of all equally good directions
    up /= np.linalg.norm(up)
    few = cloud[np.random.default_rng(1).choice(len(cloud), min(40_000, len(cloud)), replace=False)]
    for _ in range(4):                                                 # then stand it straight on its edge
        edge = lower_edge(few, cloud, ways[ways @ up >= 0])
        flat = np.linalg.svd(edge - edge.mean(0), full_matrices=False)[2][2]
        up = flat * np.sign(flat @ up)
    turn = np.c_[across(up), up].T
    if np.linalg.det(turn) < 0:
        turn[0] *= -1
    return turn


def outside(points, cloud, looks=60):
    """True for points visible from above or the side. The hollow inside is visible only from below."""
    return np.any([visible(points, cloud, d) for d in sphere(2 * looks)[:looks]], axis=0)


def apply(move, points):
    return points @ move[:3, :3].T + move[:3, 3]


def pull(points, target, direction, tree, move, rounds, keep=0.8):
    for _ in range(rounds):
        moved = apply(move, points)
        dist, idx = tree.query(moved)
        use, p, n = dist <= np.quantile(dist, keep), target[idx], direction[idx]
        gap = np.einsum("ij,ij->i", p - moved, n)
        x = np.linalg.lstsq(np.c_[np.cross(moved[use], n[use]), n[use]], gap[use], rcond=None)[0]
        x[:3] *= min(1, 0.3 / max(np.linalg.norm(x[:3]), 1e-9))
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:]
        move = step @ move
    dist = np.sort(tree.query(apply(move, points))[0])[:int(keep * len(points))]
    return float(np.sqrt(np.mean(dist ** 2))), move


def place(scan, design, direction, starts=160):
    """The files can lie in any direction, so try many starting turns and keep the best fit."""
    some = scan[np.random.default_rng(0).choice(len(scan), min(700, len(scan)), replace=False)]
    tree, tries = cKDTree(design), []
    for turn in Rotation.random(starts, random_state=0).as_matrix():
        move = np.eye(4)
        move[:3, :3], move[:3, 3] = turn, design.mean(0) - turn @ scan.mean(0)
        tries.append(pull(some, design, direction, tree, move, 12))
    best = sorted(tries, key=lambda t: t[0])[:6]
    return min((pull(some, design, direction, tree, m, 60) for _, m in best), key=lambda t: t[0])


def find(design, scan, direction):
    """Find the crown inside a scan that also shows other teeth. `direction` belongs to the scan.

    The design is dropped at many places on the scan and in many turns, and the best fits are improved.
    """
    rng = np.random.default_rng(0)
    some = design[rng.choice(len(design), min(900, len(design)), replace=False)]
    spots, left = [], scan[rng.choice(len(scan), min(6000, len(scan)), replace=False)]
    inward = direction[cKDTree(scan).query(left)[1]]
    centres = left - 3.0 * inward                                      # about the middle of a tooth under this surface
    while len(centres) and len(spots) < 90:
        spots.append(centres[0])
        centres = centres[np.linalg.norm(centres - centres[0], axis=1) > 3.0]
    thin = rng.choice(len(scan), min(12000, len(scan)), replace=False)
    small, small_n = scan[thin], direction[thin]
    tree, tries, middle = cKDTree(small), [], some.mean(0)
    for turn in Rotation.random(120, random_state=0).as_matrix():
        for c in spots:
            move = np.eye(4)
            move[:3, :3], move[:3, 3] = turn, c - turn @ middle
            tries.append(pull(some[:110], small, small_n, tree, move, 4, 0.7))
    tries = sorted(tries, key=lambda t: t[0])[:150]
    tries = sorted((pull(some[:300], small, small_n, tree, m, 12, 0.7) for _, m in tries), key=lambda t: t[0])[:8]
    tree = cKDTree(scan)
    return min((pull(some, scan, direction, tree, m, 40, 0.7) for _, m in tries), key=lambda t: t[0])


def opposing_teeth(path, result):
    """The opposing teeth, turned like the design. The file has to be in the same position as the design file."""
    points, faces = read_stl(path)
    points = (fill(points, faces, 0.2) - result["middle"]) @ result["turn"].T
    points = points[np.linalg.norm(points[:, :2], axis=1) < 12]
    way = result["compared"]
    if len(points) < 200 or not bite.in_place(result["points"][way], result["direction"][way], points):
        raise Problem("opposing_place")
    return points


def follow(before, after, points):
    """Move `points` the same way as the points `before` were moved to `after`."""
    a, b = before.mean(0), after.mean(0)
    u, _, v = np.linalg.svd((before - a).T @ (after - b))
    turn = (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v).T
    return (points - a) @ turn.T + b


def sitting(path, result):
    """How much higher than planned the crown sits, in mm. `path`: the jaw scan the crown was designed on, in the same position."""
    points, faces = read_stl(path)
    points = (points - result["middle"]) @ result["turn"].T
    points, faces = refine(points, faces)
    up = seat.height(result["points"][result["compared"]], result["whole"], points, normals(points, faces))
    if up is None:
        raise Problem("jaw_place")
    return up


def compare(design_file, scan_file):
    """Everything the page shows. Raises Problem when the two files can't be compared."""
    points, faces = read_stl(design_file)
    scan, scan_faces = read_stl(scan_file)
    for p, who in ((points, "design"), (scan, "scan")):
        size = np.sort(np.ptp(p @ np.linalg.svd(p[::max(1, len(p) // 5000)] - p.mean(0), full_matrices=False)[2].T, axis=0))
        if size[2] < 4 or size[0] > 40:
            raise Problem("size_" + who)
        if size[2] > (19 if who == "design" else 100):
            raise Problem("more_than_crown" if who == "design" else "size_scan")
        alone = size[2] <= 19
    file, middle = (points, faces), points.mean(0)
    points, faces = refine(points - middle, faces)
    cloud = fill(points, faces)
    turn = biting_side_up(cloud)
    points, cloud = points @ turn.T, cloud @ turn.T
    direction = normals(points, faces)
    rest = fill(scan, scan_faces)
    out = np.where(outside(points, cloud))[0]
    if alone:
        fit, move = place(rest, points, direction)
        whole = apply(move, rest)
        rest = whole[outside(whole, whole)]
    else:
        fit, back = find(points[out], scan, normals(scan, scan_faces))
        whole = apply(np.linalg.inv(back), rest)
        rest = whole[cKDTree(points[out]).query(whole, distance_upper_bound=1.5)[0] < 1.5]
    out = out[points[out, 2] > np.percentile(points[out, 2], 8)]
    if len(out) > KEEP:
        out = np.sort(np.random.default_rng(0).choice(out, KEEP, replace=False))
    d, n = points[out], direction[out]
    placed = grind.align(rest, d, n)
    loss = grind.removed(d, n, placed)
    top = d[:, 2] > np.percentile(d[:, 2], 35)
    seen = float(np.isfinite(loss[top]).mean())
    close = float((abs(loss[np.isfinite(loss)]) < 0.15).mean()) if np.isfinite(loss).any() else 0.0
    if close < SAME or seen < 0.6:
        raise Problem("different")
    spots, extra, missing = grind.small_spots(d, n, placed, loss)
    side, side_extra = grind.side_spots(d, n, placed) if alone else (None, None)      # between teeth the side contacts are hidden
    chips = edge.chips(cloud, follow(rest, placed, whole)) if alone else None
    hidden = cloud[~outside(cloud, cloud)]                             # the hollow: seen from below only
    inside = hidden[np.any([visible(hidden, cloud, way) for way in -sphere(120)[:60]], axis=0)]
    return {"points": points, "faces": faces, "compared": out, "loss": loss, "extra": extra, "missing": missing, "spots": spots, "chips": chips, "whole": None if alone else follow(rest, placed, whole), "side": side, "side_extra": side_extra, "direction": direction, "scan": placed, "inside": inside, "turn": turn, "middle": middle, "file": file, "fit": fit, "seen": seen, "close": close, "alone": alone, "move": move if alone else np.linalg.inv(back)}
