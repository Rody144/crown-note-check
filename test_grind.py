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


def small(d, n, scan):
    placed = grind.align(scan, d, n)
    return grind.small_spots(d, n, placed, grind.removed(d, n, placed))[0]


def rounded(d, n):
    """A printed crown: every ridge a little lower, every groove a little higher."""
    around = np.array([d[i].mean(0) for i in grind.cKDTree(d).query_ball_point(d, 0.8)])
    return d - n * (0.4 * np.einsum("ij,ij->i", d - around, n))[:, None]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_finds_a_small_place_on_a_rounded_crown(seed):
    rng, d = np.random.default_rng(seed), crown()
    n = grind.outward(d)
    at = np.argmin(np.linalg.norm(d[:, :2] - [2, 2], axis=1))
    loss = 0.18 * np.clip((0.55 - np.linalg.norm(d - d[at], axis=1)) / 0.15, 0, 1)
    found = small(d, n, simulate.rescan(rounded(d, n) - n * loss[:, None], n, rng))
    assert len(found) == 1
    assert np.linalg.norm(found[0]["at"][:2] - [2, 2]) < 0.4


def test_rounded_cusps_are_not_grinding():
    rng, d = np.random.default_rng(5), crown()
    n = grind.outward(d)
    assert small(d, n, simulate.rescan(rounded(d, n), n, rng)) == []


def test_a_bulge_beside_untouched_material_is_not_grinding():
    """Extra material makes its surroundings look low. Nothing is missing there."""
    rng, d = np.random.default_rng(6), crown()
    n = grind.outward(d)
    bulge = 0.35 * (np.linalg.norm(d[:, :2], axis=1) < 2.2) * (np.linalg.norm(d[:, :2], axis=1) > 0.6)
    assert small(d, n, simulate.rescan(d + n * bulge[:, None], n, rng)) == []


def test_a_wide_ground_place_is_kept():
    rng, d = np.random.default_rng(7), crown()
    n = grind.outward(d)
    loss = 0.3 * np.clip((2.6 - np.linalg.norm(d[:, :2] - [0.5, 0], axis=1)) / 0.4, 0, 1)
    found = small(d, n, simulate.rescan(d - n * loss[:, None], n, rng))
    assert found and np.linalg.norm(found[0]["at"][:2] - [0.5, 0]) < 1.5


def test_a_place_with_few_design_points_is_not_too_small():
    """Designs have dense and thin parts. The size of a place must not depend on how many points lie on it."""
    rng, d = np.random.default_rng(3), crown()
    n = grind.outward(d)
    at = np.argmin(np.linalg.norm(d[:, :2] - [2, 2], axis=1))
    loss = 0.25 * np.clip((0.75 - np.linalg.norm(d - d[at], axis=1)) / 0.15, 0, 1)
    scan = simulate.rescan(d - n * loss[:, None], n, rng)
    thin = np.linalg.norm(d[:, :2] - [2, 2], axis=1) < 2
    keep = ~thin | (rng.random(len(d)) < 0.2)                          # five times fewer points around the ground place
    found = small(d[keep], n[keep], scan)
    assert len(found) == 1 and 0.7 < found[0]["area"] < 2.6            # really about 1.5 mm2


def barrel(radius=4.5, step=0.12):
    """A wall like a crown's: round, and widest at two thirds of the height, with a flat top."""
    z, a = np.meshgrid(np.arange(0, 6, step), np.arange(0, 2 * np.pi, step / radius))
    r = radius - 0.06 * (z - 4) ** 2
    wall = np.c_[(r * np.cos(a)).ravel(), (r * np.sin(a)).ravel(), z.ravel()]
    x, y = np.meshgrid(np.arange(-4, 4, step), np.arange(-4, 4, step))
    top = np.c_[x.ravel(), y.ravel(), np.full(x.size, 6.0)][np.hypot(x, y).ravel() < 4]
    normal = np.r_[np.c_[np.cos(a).ravel(), np.sin(a).ravel(), (0.12 * (z - 4)).ravel()], np.tile([0, 0, 1.0], (len(top), 1))]
    return np.r_[wall, top], normal / np.linalg.norm(normal, axis=1)[:, None]


@pytest.mark.parametrize("depth, places", [(0.0, 0), (0.2, 1)])
def test_side_contact(depth, places):
    d, n = barrel()
    rng, u, at = np.random.default_rng(1), np.array([1.0, 0, 0]), np.array([4.5, 0, 4.0])
    cut = np.where(np.linalg.norm(d - at, axis=1) < 2.2, np.maximum((d - at) @ u + depth, 0), 0) if depth else np.zeros(len(d))
    scan = d - u * cut[:, None] + rng.normal(0, 0.008, d.shape)
    found = grind.side_spots(d, n, scan)[0]
    assert len(found) == places
    if places:
        assert np.linalg.norm(found[0]["at"] - at) < 1 and 0.08 < found[0]["depth"] <= 0.21
