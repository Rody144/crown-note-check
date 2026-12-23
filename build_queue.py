"""Prepare several crowns for the review list on the web page.

python build_queue.py CASES.json      CASES.json: [{"file": "case.zip", "note": "..."}]

Writes web/queue.js and web/queue/A.jpg, B.jpg ... Names and case numbers are not copied.
"""
import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent


def crown_data(job):
    import cv2
    from measure import measure, read_points
    from picture import draw, places
    letter, path = job
    case = zipfile.ZipFile(path)
    names = [next(n for n in case.namelist() if re.search(p, n)) for p in
             (r"/CAD/Crown \d+\.dcm$", r"/Raw Preparation scan\.dcm$", r"/Raw Antagonist scan\.dcm$")]
    parts = [read_points(case.read(n)) for n in names]
    m = measure(*parts)
    image = draw(*parts)
    cv2.imwrite(str(HERE / "web" / "queue" / f"{letter}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"id": letter, "measured": {
        "tooth": int(re.search(r"Crown (\d+)\.dcm$", names[0]).group(1)),
        "bite_gap_mm": round(m["bite_gap_mm"], 3),
        "side_gap_mm": {k: round(v, 3) for k, v in m["side_gap_mm"].items()},
        "biting_thickness_mm": round(m["biting_thickness_mm"], 3)}, "places": places(*parts)}


if __name__ == "__main__":
    from read_note import ask
    from rules import alerts, check_crowns
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    (HERE / "web" / "queue").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(crown_data, [(chr(65 + i), c["file"]) for i, c in enumerate(cases)]))
    for row, c in zip(rows, cases):
        row.update(note=c["note"], crowns=check_crowns(ask(c["note"]), c["note"]), alerts=alerts(c["note"]))
        print(row["id"], row["measured"], "|", c["note"], "->", [(k["tooth"], *(k[x]["status"] + ("" if k[x]["value_mm"] is None else f" {k[x]['value_mm']}") for x in ("side_contact", "bite_clearance", "min_thickness"))) for k in row["crowns"]])
    text = re.sub(r"\[[\d,\s]+\]", lambda m: re.sub(r"\s+", "", m.group(0)), json.dumps(rows, indent=1))
    (HERE / "web" / "queue.js").write_text("const QUEUE = " + text + ";\n", encoding="utf-8", newline="\n")
