import pytest

from compare import compare

M = {"bite_gap_mm": 0.34, "side_gap_mm": {"mesial": -0.04, "distal": -0.04}, "biting_thickness_mm": 1.2}


def item(status, value=None, quote=""):
    return {"status": status, "value_mm": value, "quote": quote}


@pytest.mark.parametrize("key,it,want", [
    ("bite_clearance", item("number", 0.3), "met"),
    ("bite_clearance", item("number", 0.025), "not_met"),
    ("bite_clearance", item("words", quote="out of occlusion"), "met"),
    ("bite_clearance", item("words", quote="in occlusion"), "not_met"),
    ("bite_clearance", item("words", quote="light occlusion"), "judge"),
    ("bite_clearance", item("missing"), None),
    ("side_contact", item("number", 0.05), "met"),
    ("side_contact", item("number", 0.1), "not_met"),
    ("side_contact", item("words", quote="light contacts"), "judge"),
    ("side_contact", item("unclear", quote="close contact"), None),
    ("min_thickness", item("number", 1.0), "met"),
    ("min_thickness", item("number", 1.5), "not_met"),
])
def test_verdict(key, it, want):
    assert compare(key, it, M)["verdict"] == want


def test_open_side_is_not_a_light_contact():
    m = {"side_gap_mm": {"mesial": -0.03, "distal": 0.15}}
    assert compare("side_contact", item("words", quote="light contacts"), m)["verdict"] == "not_met"


def test_unlikely_numbers_are_not_trusted():
    assert compare("side_contact", item("words", quote="light contacts"), {"side_gap_mm": {"distal": -0.7}})["verdict"] == "recheck"
    assert compare("min_thickness", item("number", 1.0), {"biting_thickness_mm": 0.1})["verdict"] == "recheck"
    assert compare("bite_clearance", item("missing"), {"bite_gap_mm": -0.5})["verdict"] == "recheck"


def test_nothing_measured():
    assert compare("bite_clearance", item("number", 0.3), {}) is None
