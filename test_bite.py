from pathlib import Path

import numpy as np
import pytest

import adjust
import bite
import check_scan
import grind
from test_grind import crown

FILES = Path(__file__).parent / "space" / "examples"
CUSP, OTHER = np.array([2, 2]), np.array([-2, -2])


def opposing(d, gap, extra=0.0):
    """A copy of the biting side, `gap` mm above it, and `extra` mm more above the cusp OTHER."""
    return d + np.c_[np.zeros((len(d), 2)), gap + extra * np.exp(-((d[:, :2] - OTHER) ** 2).sum(1) / 2)]


def ground(d, at, depth=0.25):
    return depth * np.clip((0.9 - np.linalg.norm(d[:, :2] - at, axis=1)) / 0.3, 0, 1)


def test_gap_is_measured_straight_up():
    d = crown()
    assert np.nanmedian(bite.gaps(d, opposing(d, 0.4))) == pytest.approx(0.4, abs=0.01)
    assert np.isnan(bite.gaps(d, opposing(d, 0.4) + [30, 0, 0])).all()


def reason(d, teeth, at):
    n = grind.outward(d)
    cut = ground(d, at)
    return bite.reasons(d, n, cut, [{"at": d[np.argmin(np.linalg.norm(d[:, :2] - at, axis=1))]}], teeth)[0]


def test_high_bite_explains_the_ground_cusp():
    d = crown()
    teeth = opposing(d, 0.35)
    teeth[:, 2] -= 0.3 * np.exp(-((d[:, :2] - CUSP) ** 2).sum(1) / 1.5)          # this cusp was too close
    r = reason(d, teeth, CUSP)
    far = np.linalg.norm(d[:, :2] - CUSP, axis=1)
    cut = ground(d, CUSP)
    now = np.sort((0.35 - 0.3 * np.exp(-far ** 2 / 1.5) + cut * grind.outward(d)[:, 2])[cut > 0.03])[:12]        # closest at the rim of the place
    assert r["bite"] is True
    assert r["was"] == pytest.approx(0.05, abs=0.02) and r["now"] == pytest.approx(np.median(now), abs=0.03)


def test_far_place_is_not_explained():
    d = crown()
    assert reason(d, opposing(d, 0.3, extra=0.8), OTHER)["bite"] is False


def test_nothing_above_gives_no_answer():
    d = crown()
    teeth = opposing(d, 0.3)
    teeth = teeth[np.linalg.norm(teeth[:, :2] - CUSP, axis=1) > 2]
    assert reason(d, teeth, CUSP)["bite"] is None


@pytest.fixture(scope="module")
def example():
    return check_scan.compare(FILES / "design.stl", FILES / "scan_alone.stl")


def test_example(example):
    way, new = example["compared"], adjust.propose(example)
    teeth = check_scan.opposing_teeth(FILES / "opposing_made_up.stl", example)
    found = bite.reasons(example["points"][way], example["direction"][way], new["lowered"], example["spots"], teeth)
    assert [r["bite"] for r in found] == [True, False]


@pytest.mark.parametrize("name", ["scan_alone.stl", "scan_arch.stl", "design.stl"])
def test_teeth_in_the_wrong_place_are_refused(example, name):
    with pytest.raises(check_scan.Problem):
        check_scan.opposing_teeth(FILES / name, example)
