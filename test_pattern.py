"""Tests for pattern.py: naming the places, matching the files and deciding what is repeated."""
import numpy as np
import pytest

import pattern


@pytest.mark.parametrize("tooth, cheek, forward", [(3, (0, 1), (1, 0)), (14, (0, -1), (1, 0)), (19, (0, 1), (1, 0)), (30, (0, -1), (1, 0))])
def test_front_is_known_from_cheek_and_tooth(tooth, cheek, forward):
    assert np.allclose(pattern.front(cheek, tooth), forward)


@pytest.mark.parametrize("turn", [0, 0.7, 2.0, 4.1])
def test_names_do_not_depend_on_how_the_crown_lies(turn):
    c, s = np.cos(turn), np.sin(turn)
    move = np.array([[c, -s], [s, c]])
    outline = np.array([[x, y] for x in (-5, 5) for y in (-4, 4)]) + [3, 1]
    at = np.array([[2.5, 2], [-2.5, -2], [0.2, 0.1]]) + [3, 1]
    names = pattern.name_places(outline @ move.T, at @ move.T, move @ [0, 1], 3)
    assert names == ["front-cheek", "back-tongue", "middle"]


def test_files_are_matched_by_name():
    pairs, left = pattern.pair_files(["10_design.stl", "10_scan.stl", "2-Design.stl", "2-after.stl", "x.stl", "3_scan.stl"])
    assert [p[0] for p in pairs] == ["2", "10"]
    assert left == ["3_scan.stl", "x.stl"]


def test_two_designs_with_one_name_are_reported():
    pairs, left = pattern.pair_files(["a_design.stl", "a design.stl", "a_scan.stl"])
    assert len(pairs) == 1 and left == ["a design.stl"]


HERE, OTHER = ("front-cheek", 0.3), ("back-tongue", 0.2)


def test_repeated_place():
    found = pattern.pattern([[HERE]] * 5 + [[HERE, OTHER], [OTHER], []])
    assert found["repeated"] and found["top"] == "front-cheek" and found["count"]["front-cheek"] == 6
    assert found["depth"] == pytest.approx(0.3)


@pytest.mark.parametrize("crowns", [[[HERE]] * 4, [[]] * 8, [[HERE], [OTHER], [HERE, OTHER], [], [("back-cheek", 0.2)], [HERE]], [[(z, 0.2) for z in pattern.ZONES]] * 8])
def test_not_called_repeated(crowns):
    assert not pattern.pattern(crowns)["repeated"]


def test_two_places_of_one_kind_count_once():
    assert pattern.pattern([[HERE, HERE]] + [[]] * 5)["count"]["front-cheek"] == 1


def test_random_groups_are_rarely_called_repeated():
    rng = np.random.default_rng(5)
    for share in (0.1, 0.25, 0.5):
        groups = [[[(z, 0.2) for z in pattern.ZONES[:4] if rng.random() < share] for _ in range(8)] for _ in range(1000)]
        assert np.mean([pattern.pattern(g)["repeated"] for g in groups]) < 0.07


def test_opposing_teeth_are_optional():
    pairs, left = pattern.pair_files(["1_design.stl", "1_scan.stl", "1_opposing.stl", "2_design.stl", "2_scan.stl", "3_opposing_scan.stl"])
    assert [p[3] and p[3].name for p in pairs] == ["1_opposing.stl", None] and left == ["3_opposing_scan.stl"]
