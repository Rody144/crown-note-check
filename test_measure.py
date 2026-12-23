"""Shapes with known sizes: a round crown between two round teeth, under a flat opposing surface."""
import numpy as np
import pytest

from measure import measure, read_points


def ball(centre, r, n=60000, top_only=False):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    a = np.pi * (1 + 5 ** 0.5) * i
    p = np.c_[np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z]
    return (p[p[:, 2] > -0.7] if top_only else p) * r + centre


def scene(bite=0.3, mesial=-0.04, distal=0.10, wall=1.2, noise=0.0, groove=0.0):
    rng = np.random.default_rng(0)
    outer = ball([0, 0, 0], 5, top_only=True)
    top = outer[:, 2] > 2
    outer[top] *= (1 - groove / 5 * np.exp(-(outer[top, 0] / 0.35) ** 2))[:, None]      # a groove across the top
    inner = ball([0, 0, 0], 5 - wall, top_only=True)
    prep = ball([0, 0, 0], 5 - wall - 0.06, top_only=True)
    g = np.stack(np.meshgrid(np.arange(-15, 40, .15), np.arange(-15, 15, .15)), -1).reshape(-1, 2)
    gum = np.c_[g, np.full(len(g), -3.6)]
    gum = gum[np.linalg.norm(gum[:, :2], axis=1) > 5]
    teeth = [ball([10 + mesial, 0, 0], 5, top_only=True), ball([-10 - distal, 0, 0], 5, top_only=True)]
    parts = [np.vstack([outer, inner]), np.vstack([prep, gum, *teeth]), np.c_[g, np.full(len(g), 5 + bite)]]
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    return [(p + rng.normal(0, noise, p.shape)) @ turn.T + [3, -7, 20] for p in parts]


@pytest.mark.parametrize("bite,mesial,distal,wall", [(0.3, -0.04, 0.10, 1.2), (0.05, 0.02, -0.08, 0.8), (-0.05, 0.3, 0.0, 1.5)])
def test_known_sizes(bite, mesial, distal, wall):
    m = measure(*scene(bite, mesial, distal, wall))
    assert m["bite_gap_mm"] == pytest.approx(bite, abs=0.02)
    assert m["side_gap_mm"]["mesial"] == pytest.approx(mesial, abs=0.02)
    assert m["side_gap_mm"]["distal"] == pytest.approx(distal, abs=0.02)
    assert m["biting_thickness_mm"] == pytest.approx(wall, abs=0.05)


@pytest.mark.parametrize("wall,groove", [(1.2, 0.5), (1.5, 0.8)])
def test_thickness_under_a_deep_groove(wall, groove):
    assert measure(*scene(wall=wall, groove=groove))["biting_thickness_mm"] == pytest.approx(wall - groove, abs=0.05)


def test_very_thin_crown_is_not_reported_as_fine():
    assert measure(*scene(wall=0.25)).get("biting_thickness_mm", 0) < 0.3


def test_small_scan_noise():
    m = measure(*scene(noise=0.005))
    assert m["bite_gap_mm"] == pytest.approx(0.3, abs=0.03)
    assert m["side_gap_mm"]["mesial"] == pytest.approx(-0.04, abs=0.03)


def test_locked_file_is_refused():
    with pytest.raises(ValueError):
        read_points(b"<HPS><Schema>CE</Schema></HPS>")
