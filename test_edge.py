from pathlib import Path

import numpy as np
import pytest

import check_scan
import edge

FILES = Path(__file__).parent / "space" / "examples"


def shell(step=0.1, wave=0.0):
    """A crown like a cap: a round wall 0.6 mm thick, open below, with an edge that may go up and down."""
    a, z = np.meshgrid(np.arange(0, 2 * np.pi, step / 4.5), np.arange(-3, 3, step))
    low = -3 + wave * np.cos(2 * a)
    z = np.maximum(z, low)
    x, y = np.meshgrid(np.arange(-4.5, 4.5, step), np.arange(-4.5, 4.5, step))
    walls = [np.c_[(r * np.cos(a)).ravel(), (r * np.sin(a)).ravel(), z.ravel()] for r in (4.5, 3.9)]
    return np.concatenate([*walls, np.c_[x.ravel(), y.ravel(), np.full(x.size, 3.0)][np.hypot(x, y).ravel() < 4.5]])


@pytest.mark.parametrize("wave", [0.0, 1.0])
def test_chip_on_the_edge(wave):
    d = shell(wave=wave)
    scan = d + np.random.default_rng(0).normal(0, 0.01, d.shape)
    assert edge.chips(d, scan) == []
    at = np.array([4.5 * np.cos(0.8), 4.5 * np.sin(0.8), -3 + wave * np.cos(1.6)])
    found = edge.chips(d, scan[np.linalg.norm(scan - at, axis=1) > 0.7])
    assert len(found) == 1 and np.linalg.norm(found[0]["at"] - at) < 0.8 and 0.3 < found[0]["depth"] < 0.75            # a narrow chip is measured a little too small


def test_steep_edge_a_little_to_the_side_is_no_chip():
    d = shell(wave=1.5)
    assert edge.chips(d, d + [0.05, 0.05, 0]) == []


def test_hollow_as_low_as_the_edge_is_no_chip():
    """The floor of the hollow and the edge at the same height: a mean of both would hang in the air."""
    d = shell()
    x, y = np.meshgrid(np.arange(-2, 2, 0.1), np.arange(-2, 2, 0.1))
    d = np.r_[d, np.c_[x.ravel(), y.ravel(), np.full(x.size, -3.02)]]
    assert edge.chips(d, d + np.random.default_rng(1).normal(0, 0.01, d.shape)) == []


def test_scan_without_its_edge_gives_no_answer():
    d = shell()
    assert edge.chips(d, d[d[:, 2] > -2]) is None


def test_example_files():
    r = check_scan.compare(FILES / "design.stl", FILES / "scan_edge.stl")
    assert len(r["chips"]) == 1 and r["chips"][0]["depth"] == pytest.approx(0.5, abs=0.12)
    assert r["spots"] == [] and r["side"] == []
