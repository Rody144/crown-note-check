from pathlib import Path

import numpy as np
import pytest

import adjust
import check_scan
from test_grind import crown

FILES = Path(__file__).parent / "space" / "examples"


def edges(faces):
    e = np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1)
    return set(np.unique(e, axis=0, return_counts=True)[1].tolist())


def area(p, f):
    return np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1).sum() / 2


def test_finer_keeps_a_closed_box_closed():
    p = np.array([[x, y, z] for x in (0, 4) for y in (0, 4) for z in (0, 4)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    q, g = adjust.finer(p, f, np.array([[2.0, 2, 4]]), reach=1.5, longest=0.3)
    assert len(g) > len(f) and edges(g) == {2}
    assert area(q, g) == pytest.approx(area(p, f))
    a, b, c = (q[g[:, k]] for k in range(3))
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 == pytest.approx(64, abs=1e-6)      # volume, so no triangle is turned over


def test_thickness_of_a_shell():
    d = crown()
    assert np.allclose(adjust.thickness(d[::50], d - [0, 0, 1.2]).max(), 1.2, atol=0.02)


def test_exact_on_a_slope():
    """The way to a tilted, flat scan is measured correctly although the scan points lie elsewhere."""
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, (3000, 2))
    scan = np.c_[xy, -0.2 + 0.5 * xy[:, 0]]
    way = adjust.exact(np.zeros((1, 3)), np.array([[0, 0, 1.0]]), scan, np.array([0.15]), np.array([0]))
    assert way[0] == pytest.approx(0.2, abs=0.01)


def test_no_grinding_no_change():
    assert adjust.lowering(np.zeros((5, 3)), np.ones(5), np.ones(5), []).max() == 0


def test_changed_design_needs_no_more_grinding(tmp_path):
    result = check_scan.compare(FILES / "design.stl", FILES / "several" / "7_scan.stl")
    new = adjust.propose(result)
    assert len(new["places"]) == len(result["spots"]) == 2
    assert all(p["after"] <= p["before"] for p in new["places"])
    assert edges(new["faces"]) == {2}
    far = new["cut"] == 0
    old = check_scan.cKDTree(result["file"][0]).query(new["points"][:len(result["file"][0])][far[:len(result["file"][0])]])[0]
    assert old.max() < 1e-9                                            # everything else stays where it was
    (tmp_path / "new.stl").write_bytes(adjust.stl(new["points"], new["faces"]))
    assert check_scan.compare(tmp_path / "new.stl", FILES / "several" / "7_scan.stl")["spots"] == []
