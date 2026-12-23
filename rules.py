"""Plain rules that check the model's answers. They never add an instruction, they only turn
an answer into "unclear" (ask the dentist) or "missing"."""
import re

from read_note import measurements, squash, unsupported

# Usual lab words, from published lab forms (see docs/sources.md).
TERMS = {
    "side_contact": r"\b(light|lite|normal|standard|passive|medium|tight|firm|heavy|broad|open)\b",
    "bite_clearance": r"\b(light|lite|full|normal|firm|heavy|touching|centric|in occlusion|out of occlusion)\b",
    "min_thickness": r"$^",                      # thickness needs a number
}
ABOUT = {
    "side_contact": r"contact|floss|proximal|mesial|distal|neighbou?r|adjacent",
    "bite_clearance": r"clearance|clr|occl|bite|biting|oppos|space|gap|touching|\bmip\b|excursion|centric",
    "min_thickness": r"thick|thk|\bthin(ner|nest)?\b",
}
VAGUE = r"\bnot too\b|\bas usual\b|\bsame as\b|\blast time\b"
NOT = r"\b(not|don'?t|never|avoid|without)\b"
LIMIT = r"\b(less|more|at least|at most|under|over|below|above|up to|max(imum)?|min(imum)?)\b|[<>≤≥]"
LIKELY = {"side_contact": (0, 0.5), "bite_clearance": (0, 3), "min_thickness": (0.2, 5)}   # mm, outside this: ask
PREVIOUS = r"\b(follow|same as|like|as per) (the |my )?(previous|last (time|case|one)|before)\b"
OLD_CROWN = r"\b(last|old|previous) (crown|one)\b"
TOUCHES = r"(firm|heavy|full|tight) (biting|bite|occlusal|occlusion)|\bin (full )?occlusion"


def check(key, item, note, single_crown=True):
    """Return the item with a corrected status and, when changed, the reason."""
    def to(status, why):
        return {**item, "status": status, "value_mm": None, "why": why}

    if item["status"] == "missing":
        if re.search(PREVIOUS, note.lower()):
            return to("unclear", "the note points to an earlier case")
        return item
    if unsupported(item, note):
        return to("unclear", "answer not found in the note")
    quote = item["quote"].lower()
    if item["status"] == "words" and item["value_mm"] and item["value_mm"] in measurements(quote):
        item = {**item, "status": "number"}      # the measurement is there, only the label was wrong
    if key == "min_thickness" and not re.search(ABOUT[key], quote) and not re.search(PREVIOUS, quote):
        return to("missing", "the quoted words are not about thickness")
    others = [k for k in ABOUT if k != key and re.search(ABOUT[k], quote)]
    if others and not re.search(ABOUT[key], quote):
        return to("missing", "the quoted words are about something else")
    for sentence in re.split(r"[.!?;]\s", note.lower()):
        if squash(quote) in squash(sentence) and re.search(OLD_CROWN, sentence):
            return to("unclear", "describes the old crown, not the new one")
    if item["status"] == "words" and (re.search(VAGUE, quote) or not re.search(TERMS[key], quote)):
        return to("unclear", "no usual lab word or number")
    if item["status"] == "words":
        both = re.search(r"\b(light|lite)\b", quote) and re.search(r"\b(tight|heavy|firm)\b", quote)
        if re.search(NOT, quote) or (both and not re.search(r"mesial|distal", quote)):
            return to("unclear", "says what not to do, or two different things")
    if item["status"] == "number":
        low, high = LIKELY[key]
        limit = r"\bmax(imum)?\b" if key == "min_thickness" else LIMIT
        if not low <= item["value_mm"] <= high or re.search(limit, quote):
            return to("unclear", "a limit or an unlikely size, not one target")
    if key == "bite_clearance" and single_crown and item["status"] == "number" and item["value_mm"] > 0 \
            and re.search(TOUCHES, note.lower()):
        return to("unclear", "asks for both contact and a gap")
    return item


def alerts(note):
    """Requests about the whole case that a designer should not miss."""
    text, found = note.lower(), []
    if re.search(r"\b(call|contact) (me|us|the office|before|first|to discuss)\b|\bplease call\b", text):
        found.append("call")
    if re.search(r"\b(remake|redo)\b", text):
        found.append("remake")
    return found


def for_other_tooth(item, tooth, note):
    """True when the quoted words sit only in another tooth's part of the note ("#18: ... #19: ...")."""
    parts = re.split(r"#\s*(\d+)\s*:", note)
    own, others = "", ""
    for number, text in zip(parts[1::2], parts[2::2]):
        if int(number) == tooth:
            own += " " + text
        else:
            others += " " + text
    quote = squash(item["quote"])
    if not own or not quote or re.search(r"\bsame\b", own.lower()):
        return False
    return quote in squash(others) and quote not in squash(own) and quote not in squash(parts[0])


def tidy(crowns, note):
    """Read what plain code can read: the tooth number of a single crown, and microns."""
    teeth = [int(n) for n in re.findall(r"(?:#|\bno\.?|\btooth)\s*(\d{1,2})\b", note.lower()) if 1 <= int(n) <= 32]
    crowns = [dict(c) for c in crowns]
    if len(crowns) == 1 and teeth and crowns[0]["tooth"] not in teeth:
        crowns[0]["tooth"] = teeth[0]
    for crown in crowns:
        for key in ABOUT:
            item = crown[key]
            micron = re.findall(r"(\d*\.?\d+)\s*(?:microns?\b|µm|μm|um\b)", item["quote"].lower())
            if item["value_mm"] and item["value_mm"] in [float(n) for n in micron]:
                crown[key] = {**item, "value_mm": round(item["value_mm"] / 1000, 4)}
    return crowns


def check_crowns(crowns, note):
    """Check every item of every crown the model returned."""
    crowns = tidy(crowns, note)
    result = []
    for crown in crowns:
        fixed = {"tooth": crown["tooth"]}
        for key in ABOUT:
            item = crown[key]
            if item["status"] != "missing" and for_other_tooth(item, crown["tooth"], note):
                item = {"quote": "", "status": "missing", "value_mm": None, "why": "written for another tooth"}
            fixed[key] = check(key, item, note, len(crowns) == 1)
        result.append(fixed)
    return result
