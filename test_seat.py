from pathlib import Path

import numpy as np
import pytest

import check_scan
import seat

HIGH = Path(__file__).parent / "space" / "examples" / "high"


def tooth(x, step=0.15):
    """A bumpy little block with its middle at x: points and normals of its top and sides."""
    u, v = np.meshgrid(np.arange(-4, 4, step), np.arange(-4, 4, step))
    z = 3 + 0.6 * np.cos(1.3 * u) * np.cos(1.1 * v)
    top = np.c_[(u + x).ravel(), v.ravel(), z.ravel()]
    slope = np.c_[(0.78 * np.sin(1.3 * u) * np.cos(1.1 * v)).ravel(), (0.66 * np.cos(1.3 * u) * np.sin(1.1 * v)).ravel(), np.ones(u.size)]
    w, h = np.meshgrid(np.arange(-4, 4, step), np.arange(-3, 3, step))
    sides, out = [], []
    for s in (-1, 1):
        sides += [np.c_[np.full(w.size, x + 4.0 * s), w.ravel(), h.ravel()], np.c_[(w + x).ravel(), np.full(w.size, 4.0 * s), h.ravel()]]
        out += [np.tile([s, 0, 0], (w.size, 1)), np.tile([0, s, 0], (w.size, 1))]
    return np.concatenate([top, *sides]), np.concatenate([slope / np.linalg.norm(slope, axis=1)[:, None], *out])


@pytest.mark.parametrize("up", [0.0, 0.2, -0.15])
def test_height_beside_two_teeth(up):
    crown = tooth(0)[0]
    a, n = (np.concatenate(p) for p in zip(tooth(-9.2), tooth(9.2)))
    rng = np.random.default_rng(0)
    scan = np.r_[crown, a - [0, 0, up]] + rng.normal(0, 0.01, (len(crown) + len(a), 3))      # the scan is placed on its crown, so its neighbours lie lower
    assert seat.height(crown, scan, a, n) == pytest.approx(up, abs=0.02)


def test_other_teeth_give_no_answer():
    crown = tooth(0)[0]
    a, n = (np.concatenate(p) for p in zip(tooth(-9.2), tooth(9.2)))
    assert seat.height(crown, np.r_[crown, a + [0, 6, 0]], a, n) is None


def test_real_crown_that_sits_high():
    """Nothing here is made on the computer. 0.14 mm fits the gaps that the authors of the scans measured themselves."""
    r = check_scan.compare(HIGH / "design.stl", HIGH / "scan.stl")
    assert r["spots"] == [] and check_scan.sitting(HIGH / "jaw.stl", r) == pytest.approx(0.14, abs=0.03)
