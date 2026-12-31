"""Web page: upload a crown design and a later scan, see where the crown was ground.

Run it on this computer:  python space/app.py
"""
import json
import struct
import sys
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_scan import Problem, compare, normals, opposing_teeth, sitting  # noqa: E402
import adjust  # noqa: E402
import bite  # noqa: E402
import seat  # noqa: E402
import several  # noqa: E402
from texts import TEXTS  # noqa: E402

try:                                                                   # the free Space only starts with one GPU function
    import spaces

    @spaces.GPU
    def _gpu_placeholder():
        pass
except ImportError:
    pass

CREAM, RED = np.array([0.62, 0.46, 0.21]), np.array([0.55, 0.01, 0.01])   # linear light, as glTF wants
EXAMPLES = {k: (str(HERE / "examples/design.stl"), str(HERE / f"examples/scan_{k}.stl")) for k in ("alone", "side", "edge", "arch")}
EXAMPLES["high"] = tuple(str(HERE / f"examples/high/{n}.stl") for n in ("design", "scan"))
JAW = str(HERE / "examples/high/jaw.stl")
OPPOSING = str(HERE / "examples/opposing_made_up.stl")
READY = HERE / "examples" / "ready"                                    # the finished example the page opens with, made by space/make_ready.py
SET_DIRECTION = "(lang) => { document.querySelector('.gradio-container').dir = lang === 'ar' ? 'rtl' : 'ltr'; return lang; }"
CSS = """
[dir=rtl] .prose, [dir=rtl] .prose *, [dir=rtl] label { direction: rtl; text-align: right; }
[dir=rtl] label { gap: 0.4rem; }
[dir=rtl] .prose ul { margin: 0; padding: 0 1.2rem 0 0; }
[dir=rtl] .prose { overflow: hidden; }
.answer h2 { margin-top: 0; }
.crown img { cursor: crosshair; }
@media (max-width: 700px) { .result { order: -1; } }
"""


def facing(result):
    """The crown as the picture shows it: from above, or leaning back if there is something to see only on a side or on the edge."""
    low = result["side"] or result["chips"]
    if result["spots"] or not low:
        return result["points"]
    x, y = low[0]["at"][:2] / np.linalg.norm(low[0]["at"][:2])
    lean = np.radians(45 if result["side"] else 75)
    turn = np.array([[-y, x, 0], [-x, -y, 0], [0, 0, 1]])              # brings the ground side to the front, -y
    tilt = np.array([[1, 0, 0], [0, np.cos(lean), np.sin(lean)], [0, -np.sin(lean), np.cos(lean)]])
    return result["points"] @ (tilt @ turn).T


def save_glb(points, faces, colour):
    """A small 3D file with a colour at every point. glTF uses y for up."""
    p = points[:, [0, 2, 1]] * [1, 1, -1]
    n = normals(points, faces)[:, [0, 2, 1]] * [1, 1, -1]
    parts = [p.astype("<f4"), n.astype("<f4"), np.c_[colour, np.ones(len(p))].astype("<f4"), faces.reshape(-1).astype("<u4")]
    views, start = [], 0
    for k, a in enumerate(parts):
        views.append({"buffer": 0, "byteOffset": start, "byteLength": a.nbytes, "target": 34963 if k == 3 else 34962})
        start += a.nbytes
    info = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "indices": 3, "material": 0}]}],
            "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.75}, "doubleSided": True}],
            "buffers": [{"byteLength": start}], "bufferViews": views,
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(p), "type": "VEC3", "min": p.min(0).tolist(), "max": p.max(0).tolist()},
                          {"bufferView": 1, "componentType": 5126, "count": len(p), "type": "VEC3"},
                          {"bufferView": 2, "componentType": 5126, "count": len(p), "type": "VEC4"},
                          {"bufferView": 3, "componentType": 5125, "count": faces.size, "type": "SCALAR"}]}
    text = json.dumps(info).encode()
    text += b" " * (-len(text) % 4)
    body = b"".join(a.tobytes() for a in parts)
    folder = Path(shape.GRADIO_CACHE)                                  # deleted together with the uploads
    folder.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=folder)) / "crown.glb"
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(body)) + struct.pack("<I4s", len(text), b"JSON") + text
                     + struct.pack("<I4s", len(body), b"BIN\0") + body)
    return str(path)


def grooves(points, faces):
    """Darker in the grooves and lighter on the ridges, so the shape is easy to see in any light."""
    some = points[::max(1, len(points) // 20000)]
    dist, near = cKDTree(some).query(points, 60, distance_upper_bound=0.9)
    there = np.isfinite(dist)
    around = np.where(there[..., None], some[np.where(there, near, 0)], 0).sum(1) / np.maximum(there.sum(1), 1)[:, None]
    deep = np.einsum("ij,ij->i", around - points, normals(points, faces))
    return np.clip(1 - 5 * deep, 0.35, 1.25)[:, None]


def paint(result):
    """Cream crown, red where a found place is. Only places the tool reports are coloured."""
    points, compared, loss = result["points"], result["compared"], np.nan_to_num(result["extra"])
    dist, near = cKDTree(points[compared]).query(points)
    value = np.where(dist < 0.3, loss[near], 0)
    at = np.array([s["at"] for s in result["spots"]]).reshape(-1, 3)
    close = np.linalg.norm(points[:, None] - at[None], axis=2).min(1) < 2.2 if len(at) else np.zeros(len(points), bool)
    share = np.where(close, np.clip((value - 0.03) / 0.08, 0, 1), 0)[:, None]
    for c in result["chips"] or []:                                    # the design where the scan has no edge
        away = np.linalg.norm(points - c["at"], axis=1)
        share = np.maximum(share, np.clip((max(c["width"] / 2, 0.5) + 0.3 - away) / 0.3, 0, 1)[:, None])
    if result["side"]:
        value = np.where(dist < 0.3, np.nan_to_num(result["side_extra"])[near], 0)
        close = np.linalg.norm(points[:, None] - np.array([s["at"] for s in result["side"]])[None], axis=2).min(1) < 2.2
        share = np.maximum(share, np.where(close, np.clip((value - 0.02) / 0.04, 0, 1), 0)[:, None])
    return np.clip((CREAM * (1 - share) + RED * share) * grooves(points, result["faces"]), 0, 1)


def save_design(proposal):
    """The changed design as a file. Deleted together with the uploads."""
    folder = Path(shape.GRADIO_CACHE)
    folder.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=folder)) / "changed_design.stl"
    path.write_bytes(adjust.stl(proposal["points"], proposal["faces"]))
    return str(path)


def why(result, t):
    """Whether the opposing teeth explain each ground place."""
    if result.get("bite_problem"):
        return [f"⚠️ {t['problems'][result['bite_problem']]}"]
    rows = result.get("reasons") or []
    if not rows:
        return []
    lines = [f"### {t['why']}", ""]
    for i, r in enumerate(rows, 1):
        key = {True: "bite_yes", False: "bite_no", None: "bite_unsure"}[r["bite"]]
        if r["was"] is None or r["now"] is None or r["rest"] is None:
            key = "bite_nothing"
        lines.append(f"- {t[key].format(i=i, was=mm(r['was']), now=mm(r['now']), rest=mm(r['rest']))}")
    high = [r["now"] for r in rows if r["bite"]]
    if high:
        lines += ["", t["bite_high"].format(now=mm(max(high)))]
    return [*lines, "", t["bite_note"]]


def mm(value):
    """Below zero the two files overlap."""
    return "" if value is None else f"{value:.2f}"


def sides(result, t):
    """The side walls: a contact with the next tooth that was too tight. Old answers and scans between teeth have none."""
    if "side" not in result:
        return []
    if result["side"] is None:
        return ["", t["side_hidden"]]
    if not result["side"]:
        return ["", t["side_none"]]
    lines = ["", f"### {t['side']}", "", *(f"- {t['side_place'].format(mm=mm)}" for mm in result["side"]), "", t["side_info"]]
    return [*lines, "", t["side_high"]] if result["depths"] else lines


def position(result, t):
    """Whether the crown sits where it was planned. Needs the jaw scan it was designed on."""
    if result.get("jaw_problem"):
        return ["", f"⚠️ {t['problems'][result['jaw_problem']]}"]
    if "sits" not in result:
        return []
    up = result["sits"]
    key = "sits_high" if up >= seat.AS_PLANNED else "sits_low" if up <= -seat.AS_PLANNED else "sits_right"
    return ["", f"### {t['sits']}", "", t[key].format(mm=abs(up)), "", t["sits_note"]]


def edges(result, t):
    """The edge of the crown. Only a scan of the crown alone shows it."""
    if "chips" not in result or result["chips"] is None:
        return []
    if not result["chips"]:
        return ["", t["edge_none"]]
    return ["", f"### {t['edge']}", "", *(f"- {t['edge_place'].format(**c)}" for c in result["chips"]), "", t["edge_info"]]


def words(result, lang, example):
    t = TEXTS[lang]
    if "problem" in result:
        return f"## ⚠️ {t['problems'][result['problem']]}"
    depths, high = result["depths"], result.get("sits", 0) >= seat.AS_PLANNED
    title = t["found"].get(len(depths), t["found"]["many"]).format(n=len(depths)) if depths else t["side_only"] if result.get("side") else t["edge_only"] if result.get("chips") else t["high_only"] if high else t["none"]
    lines = [f"## {t['for_example'] + title[:1].lower() + title[1:] if example else title}", *(f"- {t['place'].format(i=i, mm=mm)}" for i, mm in enumerate(depths, 1))]
    if not depths and not result.get("side") and not result.get("chips") and not high:
        lines.append(t["none_info"])
    lines += position(result, t) + sides(result, t) + edges(result, t)
    lines += ["", t["check"].format(share=100 * result["close"])]
    if example:
        lines += ["", f"*{t['example_real'] if 'sits' in result else t['example']}*" + (f" *{t['example_bite']}*" if result.get("reasons") else "")]
    return "\n".join(lines)


def again(result, lang, least=None):
    """Below the picture: the reason, and what the changed design would mean for the thickness."""
    t = TEXTS[lang]
    if not result.get("places"):
        return ""
    lines = [*why(result, t), "", f"### {t['next']}", "", t["next_do"], ""]
    for i, p in enumerate(result["places"], 1):
        thin = least and p["after"] < least - 0.005
        lines.append(f"- {t['thick'].format(i=i, **p)}" + (f" ⚠️ **{t['thin'].format(least=least)}**" if thin else ""))
    return "\n".join([*lines, "", t["next_note"]])


def run(design, scan, opposing, jaw, lang, least=None):
    file = None
    example = any((design, scan) == pair for pair in EXAMPLES.values())
    if not design or not scan:
        answer, picture = {"problem": "missing"}, None
    else:
        try:
            found = compare(design, scan)
            proposal = adjust.propose(found)
            answer = {"depths": [s["depth"] for s in found["spots"]], "side": found["side"] and [s["depth"] for s in found["side"]], "chips": found["chips"] and [{k: c[k] for k in ("depth", "width")} for c in found["chips"]], "close": found["close"], "places": proposal["places"] if proposal else []}
            file = save_design(proposal) if proposal else None
            if jaw:
                try:
                    if found["alone"]:
                        raise Problem("jaw_alone")
                    answer["sits"] = sitting(jaw, found)
                except Problem as problem:
                    answer["jaw_problem"] = str(problem) if str(problem) in ("jaw_alone", "jaw_place") else "jaw_file"
            if opposing and proposal:
                try:
                    way = found["compared"]
                    answer["reasons"] = bite.reasons(found["points"][way], found["direction"][way], proposal["lowered"], found["spots"], opposing_teeth(opposing, found))
                except Problem as problem:
                    answer["bite_problem"] = "opposing_place" if str(problem) == "opposing_place" else "opposing_file"
            picture = save_glb(facing(found), found["faces"], paint(found))
        except Problem as problem:
            answer, picture = {"problem": str(problem)}, None
        except Exception as error:                                     # a broken file must not show a technical message
            print("failed:", type(error).__name__, error)
            answer, picture = {"problem": "other"}, None
    return picture, words(answer, lang, example), (answer, example), again(answer, lang, least), gr.update(value=file, visible=bool(file))


def run_example(kind, lang, least):
    return run(*EXAMPLES[kind], OPPOSING if kind == "alone" else None, JAW if kind == "high" else None, lang, least)


def translate(lang, last, crowns, least):
    t = TEXTS[lang]
    return (opening(lang), t["yours"], t["privacy"], gr.update(label=t["design"]), gr.update(label=t["scan"]), t["go"], t["alone"], t["side_example"], t["edge_example"], t["arch"], t["high_example"],
            t["how"], gr.update(label=t["result"]), words(last[0], lang, last[1]) if last else "", foot(lang), again(last[0], lang, least) if last else "",
            gr.update(label=t["opposing"]), gr.update(label=t["jaw"]), gr.update(label=t["least"], info=t["least_info"]), gr.update(label=t["file"]), gr.update(label=t["one_tab"]), gr.update(label=t["many_tab"]), *several.translate(lang, crowns))


def foot(lang):
    t = TEXTS[lang]
    return f"{t['note']} [{t['code']}](https://github.com/Rody144/crown-note-check)"


def opening(lang):
    t = TEXTS[lang]
    return f"# {t['title']}\n\n{t['intro']}"


T = TEXTS["en"]
FIRST = json.loads((READY / "answer.json").read_text(encoding="utf8")) if READY.exists() else None
with gr.Blocks(title=T["title"], css=CSS, delete_cache=(600, 3600)) as demo:
    last = gr.State((FIRST, True) if FIRST else None)
    language = gr.Radio([("English", "en"), ("العربية", "ar")], value="en", label="Language / اللغة")
    head = gr.Markdown(opening("en"))
    with gr.Tabs():
        with gr.Tab(T["one_tab"]) as one_tab:
            with gr.Row():
                with gr.Column():
                    yours = gr.Markdown(T["yours"])
                    design = gr.File(label=T["design"], file_types=[".stl"], height=130)
                    scan = gr.File(label=T["scan"], file_types=[".stl"], height=130)
                    opposing = gr.File(label=T["opposing"], file_types=[".stl"], height=130)
                    jaw = gr.File(label=T["jaw"], file_types=[".stl"], height=130)
                    least = gr.Dropdown([(f"{k / 10:.1f} mm", k / 10) for k in range(3, 21)], value=None, label=T["least"], info=T["least_info"])
                    go = gr.Button(T["go"], variant="primary")
                    with gr.Row():
                        alone, side, chip, arch, high = (gr.Button(T[k], size="sm") for k in ("alone", "side_example", "edge_example", "arch", "high_example"))
                    private = gr.Markdown(T["privacy"])
                with gr.Column(elem_classes="result"):
                    answer = gr.Markdown(words(FIRST, "en", True) if FIRST else "", elem_classes="answer")
                    shape = gr.Model3D(str(READY / "crown.glb") if FIRST else None, label=T["result"], clear_color=(0.98, 0.98, 0.97, 1), camera_position=(90, 25, None), height=430, interactive=False)
                    next_one = gr.Markdown(again(FIRST, "en") if FIRST else "", elem_classes="answer")
                    changed = gr.DownloadButton(T["file"], value=str(READY / "changed_design.stl") if FIRST else None, visible=bool(FIRST))
            how = gr.Markdown(T["how"])
        with gr.Tab(T["many_tab"]) as many_tab:
            crowns, many = several.build(language, paint)
    end = gr.Markdown(foot("en"))
    outputs = [shape, answer, last, next_one, changed]
    go.click(run, [design, scan, opposing, jaw, language, least], outputs, api_name=False, concurrency_limit=2)
    alone.click(lambda lang, mm: run_example("alone", lang, mm), [language, least], outputs, api_name=False, concurrency_limit=2)
    side.click(lambda lang, mm: run_example("side", lang, mm), [language, least], outputs, api_name=False, concurrency_limit=2)
    chip.click(lambda lang, mm: run_example("edge", lang, mm), [language, least], outputs, api_name=False, concurrency_limit=2)
    arch.click(lambda lang, mm: run_example("arch", lang, mm), [language, least], outputs, api_name=False, concurrency_limit=2)
    high.click(lambda lang, mm: run_example("high", lang, mm), [language, least], outputs, api_name=False, concurrency_limit=2)
    least.change(lambda last, lang, mm: again(last[0], lang, mm) if last else "", [last, language, least], next_one, api_name=False, show_progress="hidden")
    language.change(translate, [language, last, crowns, least], [head, yours, private, design, scan, go, alone, side, chip, arch, high, how, shape, answer, end, next_one, opposing, jaw, least, changed, one_tab, many_tab, *many],
                    js="(lang, last, crowns, least) => { (" + SET_DIRECTION + ")(lang); return [lang, last, crowns, least]; }", api_name=False)

if __name__ == "__main__":
    demo.launch(max_file_size="80mb", show_api=False)
