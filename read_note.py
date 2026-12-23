"""Turn a dentist's written note into a checklist, using a local model through Ollama."""
import json
import re
import urllib.request

URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5vl:7b"
ITEMS = ("side_contact", "bite_clearance", "min_thickness")

PROMPT = """You read a dentist's note to a dental lab and fill in a checklist for each crown.
Items:
- side_contact: how strongly the crown touches the neighbouring teeth (proximal contacts).
- bite_clearance: the gap or contact with the opposing teeth (occlusion, bite).
- min_thickness: the smallest allowed thickness of the crown.
For each item choose one status:
- number: the note gives a measurement for it. Put it in value_mm.
- words: no measurement, but a usual lab term says what to do, such as light, normal, tight, open, in occlusion or out of occlusion.
- unclear: the note mentions it, but a designer could not act on it: vague, contradictory, or pointing to something not in the note.
- missing: the note does not mention it.
In quote, copy the exact words from the note that support the answer. Leave it empty when missing.
Use value_mm only with status number, otherwise null. Never guess or add an instruction that is not written.
Teeth use US numbers. Give one entry per crown."""

ITEM = {
    "type": "object",
    "properties": {
        "quote": {"type": "string"},
        "status": {"type": "string", "enum": ["number", "words", "unclear", "missing"]},
        "value_mm": {"type": ["number", "null"]},
    },
    "required": ["quote", "status", "value_mm"],
}
SCHEMA = {
    "type": "object",
    "properties": {"crowns": {"type": "array", "items": {
        "type": "object",
        "properties": {"tooth": {"type": "integer"}, **{k: ITEM for k in ITEMS}},
        "required": ["tooth", *ITEMS],
    }}},
    "required": ["crowns"],
}


def ask(note, model=MODEL):
    body = {"model": model, "stream": False, "format": SCHEMA, "keep_alive": "2m",
            "options": {"temperature": 0, "seed": 1, "num_ctx": 4096, "num_predict": 900},
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": note}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(json.load(r)["message"]["content"])["crowns"]


def squash(text):
    return re.sub(r"\s+", " ", text).strip(" .,;:\"'").lower()


def measurements(text):
    """Numbers in the text, in millimetres. Microns are converted."""
    found = re.findall(r"(\d*\.?\d+)\s*(microns?\b|µm|μm|um\b)?", text.lower())
    return [round(float(n) / 1000, 4) if unit else float(n) for n, unit in found]


def unsupported(item, note):
    """True when an answer is not backed by words or a number that are in the note."""
    if item["status"] == "missing":
        return False
    quote = squash(item["quote"])
    if not quote or quote not in squash(note):
        return True
    if item["status"] == "number":
        return item["value_mm"] not in measurements(quote)
    return False
