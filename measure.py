"""Measure a crown against its neighbours, the opposing teeth and its own inside surface.

python measure.py CASE.zip      writes results/measured.json (numbers only, no names)

Works on the scan points. Each point gets a small flat patch fitted to its neighbours, so a
distance is measured to the surface and not just to the nearest point.
Side contacts are looked for in the upper 60% of the crown, to keep the gum out.
Only open scan files are read. Locked ones must be exported from the design program.
"""
import base64
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def read_points(data):
    text = data.decode("latin-1")
    if "<Schema>CA</Schema>" not in text:
        raise ValueError("this file is locked, export it from the design program instead")
    count, body = re.search(r'<Vertices[^>]*?vertex_count="(\d+)"[^>]*>([^<]*)<', text).groups()
    return np.frombuffer(base64.b64decode(body), "<f4")[: int(count) * 3].reshape(-1, 3).astype(float)


def patch_normals(points, at, k=12):
    """Direction of the surface at the points with index `at` (sign is arbitrary)."""
    near = points[cKDTree(points).query(points[at], k)[1]]
    near = near - near.mean(1, keepdims=True)
    return np.linalg.svd(near, full_matrices=False)[2][:, 2]


def signed_gap(crown, other, toward, limit=1.5):
    """Gap from each crown point to the other surface. Below zero means they overlap.

    `toward` is the direction from the other surface to the crown. Patches that are nearly
    side-on to it are left out, because their front and back cannot be told apart safely.
    """
    dist, idx = cKDTree(other).query(crown, distance_upper_bound=limit)
    keep = np.isfinite(dist)
    if not keep.any():
        return np.empty(0), np.empty((0, 3))
    q, idx = crown[keep], idx[keep]
    used, back = np.unique(idx, return_inverse=True)
    normal = patch_normals(other, used)[back]
    p = other[idx]
    facing = normal @ (toward / np.linalg.norm(toward))
    normal = normal * np.sign(facing)[:, None]
    along = np.einsum("ij,ij->i", q - p, normal)
    side = np.linalg.norm((q - p) - along[:, None] * normal, axis=1)
    ok = (side < 0.2) & (abs(facing) > 0.4)                                                               # ignore scan edges
    return along[ok], q[ok]


def lowest(gap):
    """A steady minimum: the median of the 15 smallest values."""
    return float(np.median(np.sort(gap)[:15])) if len(gap) else None


def outline_mask(crown_xy, xy, shrink=0.6, cell=0.2):
    """True for points under the crown (inside its outline, shrunk a little)."""
    from scipy.ndimage import binary_closing, binary_erosion, binary_fill_holes
    low = crown_xy.min(0) - 2
    size = np.ceil((crown_xy.max(0) + 2 - low) / cell).astype(int) + 1
    grid = np.zeros(size, bool)
    grid[tuple(((crown_xy - low) / cell).astype(int).T)] = True
    grid = binary_erosion(binary_fill_holes(binary_closing(grid, iterations=2)), iterations=round(shrink / cell))
    ij = ((xy - low) / cell).astype(int)
    ok = ((ij >= 0) & (ij < size)).all(1)
    inside = np.zeros(len(xy), bool)
    inside[ok] = grid[tuple(ij[ok].T)]
    return inside


def layers(crown, radius=0.13, step=0.12):
    """Which points lie on fairly flat surface, and which have another layer of crown above them."""
    normal = patch_normals(crown, np.arange(len(crown)))
    normal = normal * np.where(normal[:, 2] < 0, -1, 1)[:, None]
    pairs = cKDTree(crown[:, :2]).query_pairs(radius, output_type="ndarray")
    pairs = np.vstack([pairs, pairs[:, ::-1]])
    a, b = pairs[:, 0], pairs[:, 1]
    above = np.einsum("ij,ij->i", crown[b] - crown[a], normal[a]) > step
    covered = np.zeros(len(crown), bool)
    covered[a[above]] = True
    return normal[:, 2] > 0.5, covered


def measure(crown, prep, opposing, where=None):
    """Measure the crown. Pass a dict as `where` to also get the places the results come from."""
    where = {} if where is None else where
    centre = crown.mean(0)
    up = np.linalg.svd(prep[::20] - prep[::20].mean(0), full_matrices=False)[2][2]
    up = up * np.sign((opposing.mean(0) - prep.mean(0)) @ up)
    x = prep.mean(0) - centre
    x = x - x @ up * up
    x /= np.linalg.norm(x)                                 # roughly towards the middle of the arch
    turn = np.c_[x, np.cross(up, x), up]
    crown, prep, opposing = ((v - centre) @ turn for v in (crown, prep, opposing))

    def back(points):
        return points @ turn.T + centre                    # to the coordinates of the scan files

    gap, spots = signed_gap(crown, opposing, np.array([0, 0, -1.0]))
    result = {"bite_gap_mm": lowest(gap)}
    if len(gap):
        where["bite"] = back(spots[np.argsort(gap)[:15]]).mean(0)

    bottom, top = crown[:, 2].min(), crown[:, 2].max()
    near = np.linalg.norm(prep[:, :2], axis=1) < 13
    neighbours = prep[near & ~outline_mask(crown[:, :2], prep[:, :2]) & (prep[:, 2] > bottom + 0.4 * (top - bottom))]
    to_prep = cKDTree(prep[outline_mask(crown[:, :2], prep[:, :2])]).query(crown)[0]
    outside = crown[to_prep > 0.5]
    sides = {}
    if len(neighbours):
        dist = cKDTree(outside).query(neighbours)[0]
        angle = np.degrees(np.arctan2(neighbours[:, 1], neighbours[:, 0]))
        first = angle[dist.argmin()]
        away = abs((angle - first + 180) % 360 - 180)
        for part in (away < 60, away > 120):
            tooth = neighbours[part]
            if len(tooth) < 50:
                continue
            closest = tooth[cKDTree(outside).query(tooth)[0].argmin()]
            gap, spots = signed_gap(outside, tooth, np.array([-closest[0], -closest[1], 0]))
            if len(gap):
                name = "mesial" if closest[0] > 0 else "distal"
                sides[name] = lowest(gap)
                where[name] = back(spots[np.argsort(gap)[:15]]).mean(0)
    result["side_gap_mm"] = sides

    # Thickness of the biting surface only: walls and edges taper on purpose.
    flat, covered = layers(crown)
    under = outline_mask(crown[:, :2], crown[:, :2], shrink=1.6)
    # The inside of the crown follows the prepared tooth closely, the outside does not. Without this
    # check, a deep groove outside can be taken for the inside.
    # Its steep parts count too: the thinnest spot is often at a corner.
    roof = crown[to_prep < 0.25]
    biting = crown[flat & ~covered & under & (to_prep > 0.3)]
    if len(roof) > 50 and len(biting) > 50:
        dist = cKDTree(roof).query(biting)[0]
        result["biting_thickness_mm"] = lowest(dist)
        where["thickness"] = back(biting), dist
    return result


def from_zip(path):
    case = zipfile.ZipFile(path)
    def one(pattern):
        names = [n for n in case.namelist() if re.search(pattern, n)]
        if len(names) != 1:
            raise SystemExit(f"expected one file for {pattern}, found {len(names)}")
        return names[0]
    crown = one(r"/CAD/Crown \d+\.dcm$")
    tooth = int(re.search(r"Crown (\d+)\.dcm$", crown).group(1))
    parts = [read_points(case.read(n)) for n in (crown, one(r"/Raw Preparation scan\.dcm$"), one(r"/Raw Antagonist scan\.dcm$"))]
    return {"tooth": tooth, **measure(*parts)}


if __name__ == "__main__":
    out = from_zip(sys.argv[1])
    folder = Path(__file__).with_name("results")
    folder.mkdir(exist_ok=True)
    (folder / "measured.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
