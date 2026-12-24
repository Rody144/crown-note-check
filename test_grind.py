import numpy as np
import pytest

import grind
import simulate


def crown():
    """A dome with four cusps, 10 mm wide."""
    g = np.stack(np.meshgrid(np.arange(-5, 5, 0.09), np.arange(-5, 5, 0.09)), -1).reshape(-1, 2)
    g = g[np.linalg.norm(g, axis=1) < 4.9]
    z = 3 * np.sqrt(np.maximum(1 - (g ** 2).sum(1) / 25, 0)) + sum(1.2 * np.exp(-((g - c) ** 2).sum(1) / 1.6) for c in ([2, 2], [-2, 2], [2, -2], [-2, -2]))
    return np.c_[g, z]


@pytest.mark.parametrize("seed,depth", [(1, 0.20), (2, 0.25), (3, 0.35)])
def test_finds_the_ground_cusp(seed, depth):
    rng, d = np.random.default_rng(seed), crown()
    n = grind.outward(d)
    at = np.argmin(np.linalg.norm(d[:, :2] - [2, 2], axis=1))
    scan = simulate.rescan(d - n * simulate.facet(d, n, at, depth, rng)[:, None], n, rng)
    found = grind.spots(d, grind.removed(d, n, grind.align(scan, d, n)), n)
    assert len(found) == 1
    assert np.linalg.norm(found[0]["at"][:2] - [2, 2]) < 0.5
    assert depth - 0.1 < found[0]["depth"] < depth + 0.03          # a sharp cusp reads shallower than it is


def test_untouched_crown():
    rng, d = np.random.default_rng(5), crown()
    n = grind.outward(d)
    assert grind.spots(d, grind.removed(d, n, grind.align(simulate.rescan(d, n, rng), d, n)), n) == []


def test_light_grinding_is_missed():
    """The limit that keeps untouched crowns clean also hides light grinding. This is a known price."""
    rng, d = np.random.default_rng(1), crown()
    n = grind.outward(d)
    at = np.argmin(np.linalg.norm(d[:, :2] - [2, 2], axis=1))
    scan = simulate.rescan(d - n * simulate.facet(d, n, at, 0.08, rng)[:, None], n, rng)
    assert grind.spots(d, grind.removed(d, n, grind.align(scan, d, n)), n) == []
