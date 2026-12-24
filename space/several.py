"""The second tab of the page: compare several crowns and look for a place that is ground again and again."""
import html
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import gradio as gr
import numpy as np

import pattern
from check_scan import Problem, compare, visible
from texts import TEXTS

EXAMPLE = Path(__file__).resolve().parent / "examples" / "several"
EXAMPLE_TOOTH, EXAMPLE_CHEEK = 14, (1.0, 0.07)                         # chosen for the example, the source doesn't give them
FDI = {**{n: 19 - n if n < 9 else n + 12 for n in range(1, 17)}, **{n: 55 - n if n < 25 else n + 16 for n in range(17, 33)}}
TEETH = [(f"{n} / {FDI[n]}", n) for n in range(1, 33) if FDI[n] % 10 >= 4]


def look(name, design, scan, paint):
    """Compare one crown and keep only what the page needs."""
    try:
        r = compare(design, scan)
    except Problem as problem:
        return {"name": name, "problem": str(problem)}
    except Exception as error:                                         # a broken file must not stop the others
        print("failed:", type(error).__name__, error)
        return {"name": name, "problem": "other"}
    points = r["points"]
    image, middle = pattern.picture(points, paint(r), visible(points, points, np.array([0, 0, 1.0]), slack=0.4))
    return {"name": name, "image": image, "middle": middle, "outline": points[r["compared"]][::10, :2],
            "at": [s["at"][:2] for s in r["spots"]], "depth": [s["depth"] for s in r["spots"]], "tooth": None, "cheek": None}


def waiting(crowns):
    """Crowns that still need a mark. A crown that wasn't ground doesn't need one."""
    return [i for i, c in enumerate(crowns) if "problem" not in c and c["at"] and c["cheek"] is None]


def places(c):
    return list(zip(pattern.name_places(c["outline"], c["at"], c["cheek"], c["tooth"]), c["depth"])) if c["at"] else []


def drawing(found, t):
    """The biting surface seen from above, with the number of crowns ground in each part."""
    boxes = {"back-cheek": (22, 34), "front-cheek": (112, 34), "back-tongue": (22, 114), "front-tongue": (112, 114)}
    parts = []
    for z, (x, y) in boxes.items():
        k = found["count"][z]
        share = k / found["crowns"]
        parts.append(f'<rect x="{x}" y="{y}" width="86" height="76" rx="22" fill="rgba(200,40,30,{share * .95:.2f})" stroke="#c9b06a"/>'
                     f'<text x="{x + 43}" y="{y + 46}" text-anchor="middle" font-size="26" font-weight="600" fill="{"#fff" if share > .5 else "#1d2129"}">{k}</text>')
    label = lambda x, y, words: f'<text x="{x}" y="{y}" text-anchor="middle" font-size="14" fill="currentColor">{words}</text>'
    return ('<svg viewBox="-46 0 312 224" width="300" role="img" direction="ltr"><rect x="14" y="26" width="192" height="172" rx="46" fill="#ffe9ae"/>'
            + "".join(parts) + label(110, 17, t["cheek"]) + label(110, 217, t["tongue"]) + label(-17, 117, t["behind"]) + label(236, 117, t["front"]) + "</svg>")


def report(crowns, left, example, lang):
    t = TEXTS[lang]
    good = [c for c in crowns if "problem" not in c]
    lines = []
    if good:
        found = pattern.pattern([places(c) for c in good])
        n, k, zone = found["crowns"], found["count"][found["top"]], t["zones"][found["top"]]
        if not k:
            title, info = t["nothing"].format(n=n), ""
        elif not found["enough"]:
            title, info = t["too_little"].format(n=n, least=pattern.FEWEST), ""
        elif found["repeated"]:
            title, info = t["repeated"].format(k=k, n=n, zone=zone), t["repeated_do"].format(mm=found["depth"])
        else:
            title, info = t["no_pattern"].format(n=n), t["no_pattern_info"].format(zone=zone, k=k, n=n)
        lines += [f"## {title}", info, drawing(found, t) if k else ""]
    a, b, c3 = t["table"]
    lines.append(f"| {a} | {b} | {c3} |\n|---|---|---|")
    for c in crowns:
        if "problem" in c:
            tooth, where = "", "⚠️ " + t["problems"][c["problem"]]
        else:
            tooth = c["tooth"] or ""
            where = "; ".join(f"{t['zones'][z]} (<bdi>{mm:.2f} mm</bdi>)" for z, mm in places(c)) or t["not_ground"]
        lines[-1] += f"\n| {html.escape(c['name'])} | {tooth} | {where} |"
    if left:
        lines.append(t["left_over"].format(names=html.escape(", ".join(left))))
    lines.append(t["many_note"])
    if example:
        lines.append(f"*{t['many_example_note']}*")
    return "\n\n".join(x for x in lines if x)


def show(state, lang, note=""):
    """Everything below the buttons: the crown to mark, or the finished report."""
    if not state:
        return gr.update(visible=False), None, "", "", gr.update(visible=False)
    t, crowns, back = TEXTS[lang], state["crowns"], gr.update(visible=bool(state["marked"]))
    todo = waiting(crowns)
    if todo:
        c = crowns[todo[0]]
        text = t["mark"].format(name=html.escape(c["name"]), left=len(todo))
        return gr.update(visible=True), c["image"], text + (f"\n\n{note}" if note else ""), "", back
    return gr.update(visible=False), None, "", report(crowns, state["left"], state["example"], lang), back


def build(language, paint):
    """Make the tab. Returns the state and the parts whose text depends on the language."""
    T = TEXTS["en"]

    def work(pairs, left, lang, example=False):
        t = TEXTS[lang]
        hide = gr.update(visible=False)
        if not pairs or len(pairs) > pattern.MOST:
            yield None, hide, None, "", t["many_most"].format(n=pattern.MOST) if pairs else t["many_none"], hide
            return
        yield None, hide, None, "", t["many_busy"].format(done=0, n=len(pairs)), hide
        done = {}
        with ThreadPoolExecutor(3) as pool:
            jobs = {pool.submit(look, *pair, paint): i for i, pair in enumerate(pairs)}
            for job in as_completed(jobs):
                done[jobs[job]] = job.result()
                yield None, hide, None, "", t["many_busy"].format(done=len(done), n=len(pairs)), hide
        state = {"crowns": [done[i] for i in range(len(pairs))], "left": left, "example": example, "marked": []}
        if example:
            for c in state["crowns"]:
                if "problem" not in c:
                    c.update(tooth=EXAMPLE_TOOTH, cheek=EXAMPLE_CHEEK)
        yield (state, *show(state, lang))

    def run_all(files, lang):
        yield from work(*pattern.pair_files(files or []), lang)

    def run_example(lang):
        scans = sorted(EXAMPLE.glob("*_scan.stl"))
        yield from work([(p.stem.split("_")[0], EXAMPLE.parent / "design.stl", p) for p in scans], [], lang, True)

    def mark(state, tooth, lang, click: gr.SelectData):
        todo = waiting(state["crowns"]) if state else []
        if not todo:
            return (state, *show(state, lang))
        if not tooth:
            return (state, *show(state, lang, TEXTS[lang]["no_tooth"]))
        c = state["crowns"][todo[0]]
        half = c["image"].shape[0] / 2
        way = np.array([click.index[0] - half, half - click.index[1]])
        if np.linalg.norm(way) > 0.2 * half:                           # a click in the middle says nothing about the side
            c.update(tooth=int(tooth), cheek=tuple(way / np.linalg.norm(way)))
            state["marked"].append(todo[0])
        return (state, *show(state, lang))

    def undo(state, lang):
        if state and state["marked"]:
            state["crowns"][state["marked"].pop()].update(tooth=None, cheek=None)
        return (state, *show(state, lang))

    state = gr.State()
    intro = gr.Markdown(T["many_how"])
    files = gr.File(label=T["many_files"], file_types=[".stl"], file_count="multiple", height=170)
    with gr.Row():
        go = gr.Button(T["many_go"], variant="primary")
        example = gr.Button(T["many_example"])
    with gr.Group(visible=False) as box:
        ask = gr.Markdown(container=True)
        tooth = gr.Dropdown(TEETH, value=None, label=T["tooth"])
        image = gr.Image(label=T["crown"], height=430, interactive=False, show_download_button=False, show_fullscreen_button=False, elem_classes="crown")
    back = gr.Button(T["back"], size="sm", visible=False)
    result = gr.Markdown(elem_classes="answer", sanitize_html=False)
    out = [state, box, image, ask, result, back]
    go.click(run_all, [files, language], out, api_name=False, concurrency_limit=1)
    example.click(run_example, language, out, api_name=False, concurrency_limit=1)
    image.select(mark, [state, tooth, language], out, api_name=False)
    back.click(undo, [state, language], out, api_name=False)
    return state, [intro, files, go, example, tooth, image, back, box, ask, result]


def translate(lang, state):
    t = TEXTS[lang]
    box, picture, ask, result, back = show(state, lang)
    return (t["many_how"], gr.update(label=t["many_files"]), t["many_go"], t["many_example"], gr.update(label=t["tooth"]),
            gr.update(label=t["crown"], value=picture), gr.update(value=t["back"], visible=back["visible"]), box, ask, result)
