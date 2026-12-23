"""Score the model alone, and with the rules, against an answer key.

python score.py notes.json results/first_run.json     (asks the model only if the results file is absent)
"""
import json
import sys
from pathlib import Path

from read_note import ITEMS, ask
from rules import check_crowns

notes = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["notes"]
out = Path(sys.argv[2])
out.parent.mkdir(exist_ok=True)
if not out.exists():
    saved = [{"id": n["id"], "got": ask(n["note"])} for n in notes]   # the model only ever sees the note
    out.write_text(json.dumps(saved, indent=1), encoding="utf-8")
got = {r["id"]: r["got"] for r in json.loads(out.read_text(encoding="utf-8"))}


def right(have, want):
    return have["status"] == want["status"] and (want["status"] != "number" or have["value_mm"] == want["value_mm"])


rows = []
for n in notes:
    crowns = {c["tooth"]: c for c in got[n["id"]]}
    checked = {c["tooth"]: c for c in check_crowns(got[n["id"]], n["note"])}
    if set(crowns) != {a["tooth"] for a in n["answers"]}:
        print(f"note {n['id']}: crowns returned {sorted(crowns)}")
    for a in n["answers"]:
        for k in ITEMS:
            raw = crowns.get(a["tooth"], {}).get(k, {"status": "none", "value_mm": None, "quote": ""})
            fixed = checked.get(a["tooth"], {}).get(k, raw)
            rows.append((a[k]["status"], right(raw, a[k]), right(fixed, a[k]), fixed["status"]))
            if not right(fixed, a[k]) or (right(raw, a[k]) != right(fixed, a[k])):
                print(f"note {n['id']} {k}: want {a[k]['status']} | model {raw['status']} {raw['value_mm']} '{raw['quote']}' | with rules {fixed['status']}")
print(f"{sys.argv[1]}: model alone {sum(r[1] for r in rows)}/{len(rows)}, with rules {sum(r[2] for r in rows)}/{len(rows)}")
for s in ("number", "words", "unclear", "missing"):
    x = [r for r in rows if r[0] == s]
    print(f"  {s}: {sum(r[1] for r in x)} -> {sum(r[2] for r in x)} of {len(x)}")
print("  invented an instruction, with rules:", sum(r[0] == "missing" and r[3] in ("number", "words") for r in rows))
