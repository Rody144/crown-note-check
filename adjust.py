"""Turn what was ground off a crown into a change of its design, and see how thick the crown would still be.

The change is only a proposal for the designer: the same crown, lowered where the scan shows missing material.
It doesn't know why the crown was ground, or what the teeth around it look like.
"""
import numpy as np
from scipy.spatial import cKDTree

REACH = 2.2           # mm around the middle of a ground place


def exact(design, normals, scan, missing, at, rounds=2):
    """Way from the design points `at` straight down to the scan surface, in mm. A small flat patch is fitted to the scan."""
    tree, p, n, way = cKDTree(scan), design[at], normals[at], np.nan_to_num(missing[at]).copy()
    a = np.cross(n, np.where(abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(n, a)
    for _ in range(rounds):
        near = scan[tree.query(p - n * way[:, None], 10)[1]] - p[:, None]
        x, y, h = (np.einsum("ijk,ik->ij", near, v) for v in (a, b, n))
        w = np.exp(-(x * x + y * y) / 0.18 ** 2) + 1e-6
        m = np.stack([np.ones_like(x), x, y], 2)
        left = np.einsum("ijk,ij,ijl->ikl", m, w, m) + np.diag([1e-9, 1e-3, 1e-3])
        way = -np.linalg.solve(left, np.einsum("ijk,ij,ij->ik", m, w, h)[..., None])[:, 0, 0]
    return np.where(np.isfinite(way), way, 0)


def lowering(design, missing, extra, spots, start=0.02, full=0.06):
    """How much to lower each design point, in mm. Zero outside the ground places."""
    if not spots:
        return np.zeros(len(design))
    at = np.array([s["at"] for s in spots])
    near = np.linalg.norm(design[:, None] - at[None], axis=2).min(1) < REACH
    share = np.clip((np.nan_to_num(extra) - start) / (full - start), 0, 1)      # fades out at the border
    return np.where(near, share * np.maximum(np.nan_to_num(missing), 0), 0)


def carry(points, design, value, reach=0.3):
    """Values at the compared points, carried over to any points on the design."""
    dist, idx = cKDTree(design).query(points, 4)
    weight = np.where(dist < reach, 1 / np.maximum(dist, 1e-3), 0)
    return (weight * value[idx]).sum(1) / np.maximum(weight.sum(1), 1e-9)


def thickness(at, inside):
    """Shortest way from each point in `at` to the inside surface, in mm."""
    return cKDTree(inside).query(at)[0]


def finer(points, faces, middle, reach=REACH + 0.5, longest=0.2, rounds=7):
    """Split long edges near `middle`. Neighbouring triangles are split together, so the surface stays closed."""
    for _ in range(rounds):
        edges, index = np.unique(np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1), axis=0, return_inverse=True)
        index = index.reshape(3, -1).T
        half = points[edges].mean(1)
        length = np.linalg.norm(np.diff(points[edges], axis=1)[:, 0], axis=1)
        split = (length > longest) & (np.linalg.norm(half[:, None] - middle[None], axis=2).min(1) < reach + length / 2)
        if not split.any() or len(faces) > 600_000:
            break
        new = np.where(split, len(points) + np.cumsum(split) - 1, -1)[index]
        points, count = np.r_[points, half[split]], (new >= 0).sum(1)
        out = [faces[count == 0]]
        for k in range(3):                                             # turn each triangle so its split edges come first
            (a, b, c), (ab, bc, ca) = (np.roll(x, -k, axis=1).T for x in (faces, new))
            one, two = (count == 1) & (ab >= 0), (count == 2) & (ca < 0)
            out += [np.c_[a, ab, c][one], np.c_[ab, b, c][one], np.c_[a, ab, c][two], np.c_[ab, bc, c][two], np.c_[ab, b, bc][two]]
        (a, b, c), (ab, bc, ca) = faces.T, new.T
        out += [q[count == 3] for q in (np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca])]
        faces = np.concatenate(out)
    return points, faces


def propose(result):
    """Changed design in the position of the uploaded file, and the thickness at each ground place before and after."""
    design, n = result["points"][result["compared"]], result["direction"][result["compared"]]
    at = np.array([s["at"] for s in result["spots"]]).reshape(-1, 3)
    if not len(at):
        return None
    near = np.where(np.linalg.norm(design[:, None] - at[None], axis=2).min(1) < REACH)[0]
    down = np.zeros(len(design))
    down[near] = exact(design, n, result["scan"], result["missing"], near)
    cut = lowering(design, down, result["extra"], result["spots"])
    changed, rows = design - n * cut[:, None], []
    for k in range(len(at)):
        here = np.where((cut > 0.02) & (np.linalg.norm(design[:, None] - at[None], axis=2).argmin(1) == k))[0]
        if not len(here):
            here = np.array([np.argmin(np.linalg.norm(design - at[k], axis=1))])
        rows.append({"before": float(thickness(design[here], result["inside"]).min()), "after": float(thickness(changed[here], result["inside"]).min())})
    turn, middle = result["turn"], result["middle"]
    points, faces = finer(*result["file"], at @ turn + middle)
    here = (points - middle) @ turn.T
    dist, idx = cKDTree(design).query(here)
    value = np.where(dist < 0.3, carry(here, design, cut), 0)
    direction = carry(here, design, n[:, 0]), carry(here, design, n[:, 1]), carry(here, design, n[:, 2])
    way = np.stack(direction, 1)
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    return {"points": points - (way * value[:, None]) @ turn, "faces": faces, "cut": value, "lowered": cut, "places": rows}


def stl(points, faces):
    """The bytes of a binary STL file."""
    corner = points[faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    data = np.zeros(len(faces), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    data["n"], data["v"] = normal, corner
    return b"changed design".ljust(80, b" ") + np.uint32(len(faces)).tobytes() + data.tobytes()
