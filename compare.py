"""Compare what the note asks for with what was measured on the crown.

The tolerances are starting values, not a published standard. A designer should set them.
"""
import re

BITE_TOL = 0.10        # mm
SIDE_TOL = 0.02        # mm
TOUCH = 0.02           # a side gap up to this counts as touching


def compare(key, item, m):
    """Return {"measured": {...}, "verdict": met / not_met / judge / None}."""
    words, status, want = item["quote"].lower(), item["status"], item["value_mm"]
    if key == "bite_clearance":
        gap = m.get("bite_gap_mm")
        if gap is None:
            return None
        verdict = None
        if status == "number":
            verdict = "met" if abs(gap - want) <= BITE_TOL else "not_met"
        elif status == "words":
            if "out of occlusion" in words:
                verdict = "met" if gap > TOUCH else "not_met"
            elif re.search(r"light|lite", words):
                verdict = "judge"
            else:                                   # full, normal, in occlusion, touching
                verdict = "not_met" if gap > BITE_TOL else "judge"
        return {"measured": {"gap": round(gap, 2)}, "verdict": verdict}
    if key == "side_contact":
        sides = m.get("side_gap_mm") or {}
        if not sides:
            return None
        verdict = None
        if status == "number":
            verdict = "met" if all(abs(-g - want) <= SIDE_TOL for g in sides.values()) else "not_met"
        elif status == "words":
            touching = all(g <= TOUCH for g in sides.values())
            verdict = "judge" if touching or "open" in words else "not_met"
        return {"measured": {k: round(g, 2) for k, g in sides.items()}, "verdict": verdict}
    thick = m.get("biting_thickness_mm")
    if thick is None:
        return None
    verdict = ("met" if thick >= want else "not_met") if status == "number" else None
    return {"measured": {"thickness": round(thick, 2)}, "verdict": verdict}
