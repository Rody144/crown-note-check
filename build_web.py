"""Save the model's answers for the web page, which has no model of its own.

python build_web.py      writes web/data.js and web/crown.png
"""
import json
import re
import shutil
from pathlib import Path

from compare import compare
from read_note import ITEMS, MODEL, ask
from rules import alerts, check_crowns

EXAMPLES = [
    "Crown #3. Light contact, 0.3 mm clearance, minimum thickness 1.5 mm.",
    "#3 zirconia. Contacts slightly tight, about 50 microns. In occlusion.",
    "#3 zirconia, shade A2. Normal contacts, out of occlusion. Minimum thickness 1.0 mm.",
    "#3. Contacts not too tight, not too loose. Keep the bite a bit low.",
    "#3. Light contacts. I want firm biting contact, and leave 0.5 mm occlusal clearance.",
    "#3, shade A2. Follow previous.",
    "#3 zirconia A2.",
    "#3 remake, please call me. Light occlusion.",
]

if __name__ == "__main__":
    here = Path(__file__).parent
    raw = json.loads((here / "results" / "measured.json").read_text())
    measured = {"tooth": raw["tooth"], "bite_gap_mm": round(raw["bite_gap_mm"], 3),
                "side_gap_mm": {k: round(v, 3) for k, v in raw["side_gap_mm"].items()},
                "biting_thickness_mm": round(raw["biting_thickness_mm"], 3)}
    examples = []
    for note in EXAMPLES:
        crowns = check_crowns(ask(note), note)
        for crown in crowns:
            for key in ITEMS:
                crown[key]["design"] = compare(key, crown[key], measured) if crown["tooth"] == measured["tooth"] else None
        examples.append({"note": note, "crowns": crowns, "alerts": alerts(note)})
    places = json.loads((here / "results" / "places.json").read_text())
    data = {"model": MODEL, "measured": measured, "places": places, "examples": examples}
    text = re.sub(r"\[[\d,\s]+\]", lambda m: re.sub(r"\s+", "", m.group(0)), json.dumps(data, indent=1))   # number lists on one line
    (here / "web" / "data.js").write_text("const DATA = " + text + ";\n", encoding="utf-8", newline="\n")
    shutil.copy(here / "results" / "crown.png", here / "web" / "crown.png")
    for e in examples:
        print(e["note"], "\n   ", [(c["tooth"], *(c[k]["status"] + ("" if c[k]["value_mm"] is None else f" {c[k]['value_mm']}") + "/" + str(c[k]["design"] and c[k]["design"]["verdict"]) for k in ITEMS)) for c in e["crowns"]], e["alerts"])
