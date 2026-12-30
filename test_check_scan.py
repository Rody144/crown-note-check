"""Tests for check_scan.py on the two examples of the web page (real printed crowns, ground on the computer)."""
from pathlib import Path

import numpy as np
import pytest

import check_scan

FILES = Path(__file__).parent / "space" / "examples"


def save(path, points, faces):
    rows = np.zeros(len(faces), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rows["v"] = points[faces]
    path.write_bytes(b"\0" * 80 + np.uint32(len(faces)).tobytes() + rows.tobytes())
    return path


@pytest.mark.parametrize("scan, places", [("scan_alone", 2), ("scan_arch", 1)])
def test_finds_the_ground_places(scan, places):
    found = check_scan.compare(FILES / "design.stl", FILES / f"{scan}.stl")
    assert len(found["spots"]) == places
    assert all(0.2 < s["depth"] < 0.35 for s in found["spots"])


def test_design_against_itself_shows_nothing():
    assert check_scan.compare(FILES / "design.stl", FILES / "design.stl")["spots"] == []


@pytest.mark.parametrize("scan", ["scan_alone", "scan_arch"])
def test_refuses_the_crown_of_the_other_side(tmp_path, scan):
    points, faces = check_scan.read_stl(FILES / "design.stl")
    other = save(tmp_path / "other.stl", points * [-1, 1, 1], faces[:, ::-1])
    with pytest.raises(check_scan.Problem, match="different"):
        check_scan.compare(other, FILES / f"{scan}.stl")


@pytest.mark.parametrize("change, problem", [(1 / 25.4, "size_design"), (3, "size_design|more_than_crown")])
def test_refuses_a_wrong_size(tmp_path, change, problem):
    points, faces = check_scan.read_stl(FILES / "design.stl")
    with pytest.raises(check_scan.Problem, match=problem):
        check_scan.compare(save(tmp_path / "size.stl", points * change, faces), FILES / "scan_alone.stl")


def test_refuses_files_that_are_not_stl(tmp_path):
    for text in (b"", b"hello " * 200, b"solid x\nvertex a b c\n"):
        (tmp_path / "x.stl").write_bytes(text)
        with pytest.raises(check_scan.Problem):
            check_scan.read_stl(tmp_path / "x.stl")


def test_reads_text_stl_like_binary(tmp_path):
    points, faces = check_scan.read_stl(FILES / "scan_alone.stl")
    lines = ["solid crown"]
    for a, b, c in points[faces[:2000]]:
        lines += ["facet normal 0 0 0", "outer loop", *("vertex %f %f %f" % tuple(p) for p in (a, b, c)), "endloop", "endfacet"]
    (tmp_path / "text.stl").write_text("\n".join([*lines, "endsolid"]))
    assert len(check_scan.read_stl(tmp_path / "text.stl")[1]) == 2000


def test_stands_the_crown_straight_however_the_file_lies():
    points, faces = check_scan.read_stl(FILES / "design.stl")
    points -= points.mean(0)
    ups = []
    for k in range(4):
        turn = check_scan.Rotation.random(random_state=k).as_matrix()
        ups.append(turn.T @ check_scan.biting_side_up(check_scan.fill(points @ turn.T, faces))[2])
    assert min(ups[0] @ u for u in ups[1:]) > np.cos(np.radians(5))


def test_side_contact_is_found_and_hidden_between_teeth():
    side = check_scan.compare(FILES / "design.stl", FILES / "scan_side.stl")
    assert len(side["side"]) == 1 and side["spots"] == []
    assert check_scan.compare(FILES / "design.stl", FILES / "scan_arch.stl")["side"] is None
