// Reads a note with plain rules, no AI. Used only for notes typed on the web page.
// Anything it does not understand is listed, never guessed.
const KEYS = ["side_contact", "bite_clearance", "min_thickness"];
const BITE = /clearance|\bclr\b|occlusion|\boccl\b|occlusal|\bbite\b|\bbiting\b|\bmip\b|excursion|centric|just touching|\bopposing\b/;
const THICK = /thick|\bthk\b|\bthin(ner|nest)?\b/;
const SIDE = /\bcontacts?\b|proximal|floss|\bboth sides\b/;
const TERMS = {
  side_contact: /\b(light|lite|normal|standard|passive|medium|tight|firm|heavy|broad|open)\b/,
  bite_clearance: /\b(light|lite|full|normal|firm|heavy|touching|centric|in occlusion|out of occlusion)\b/,
};
const VAGUE = /\bnot too\b|\bas usual\b|\bsame\b|\blast time\b|\ba bit\b|\bnice\b|whatever/;
const NOT = /\b(not|don'?t|never|avoid|without)\b/;
const LIMIT = /\b(less|more|at least|at most|under|over|below|above|up to|max(imum)?|min(imum)?)\b|[<>≤≥]/;
const LIKELY = { side_contact: [0, 0.5], bite_clearance: [0, 3], min_thickness: [0.2, 5] };   // mm, outside this: ask
const CALL = /\b(call|contact) (me|us|the office|before|first|to discuss)\b|\bplease call\b/;
const PREVIOUS = /\b(follow|same as|like|as per) (the |my )?(previous|last (time|case|one)|before)\b/;
const OLD_CROWN = /\b(last|old|previous) (crown|one)\b/;
const TOUCHES = /(firm|heavy|full|tight) (biting|bite|occlusal|occlusion)|\bin (full )?occlusion/;
const PLAIN = /^(two |single |a |the )?(crowns?|zirconia|emax|e\.max|full contour|shade|bruxer|patient|thank|please|rush|remake|see photo|match|call|[a-d][1-4]\b|#|\d+$|$)/;

function topic(clause) {
  const bite = BITE.test(clause), thick = THICK.test(clause);
  const side = SIDE.test(clause.replace(/\b(biting|bite|occlusal) contacts?\b|\bcontacts? in (mip|excursions?|centric)\b/g, " ")
    .replace(BITE.test(clause) && /\bno contact\b/.test(clause) ? /\bno contact\b/g : /$^/, " "));
  return [side && "side_contact", bite && "bite_clearance", thick && "min_thickness"].filter(Boolean);
}

function sizes(clause) {
  const found = [];
  for (const m of clause.matchAll(/(#|\b[a-d])?(\d*\.?\d+)\s*(mm\b|microns?\b|µm|μm|um\b)?/g)) {
    if (m[1]) continue;
    const v = parseFloat(m[2]), small = m[3] && !m[3].startsWith("mm");
    found.push({ value: small ? +(v / 1000).toFixed(4) : v, unit: !!m[3], at: m.index });
  }
  return found;
}

const EMPTY = () => ({ status: "missing", value_mm: null, quote: "" });

function doubtful(key, item, c) {
  if (item.status === "number") {
    const [low, high] = LIKELY[key];
    return item.value_mm < low || item.value_mm > high || (key === "min_thickness" ? /\bmax(imum)?\b/ : LIMIT).test(c);
  }
  if (item.status !== "words") return false;
  const both = /\b(light|lite)\b/.test(c) && /\b(tight|heavy|firm)\b/.test(c) && !/mesial|distal/.test(c);
  return NOT.test(c) || both;
}

function readPart(text) {
  const result = Object.fromEntries(KEYS.map((k) => [k, EMPTY()])), unread = [], parts = {};
  let last = null;
  text = text.replace(/\b0,(\d)/g, "0.$1").replace(/(\d),(\d+)(?=\s*mm)/g, "$1.$2").replace(/\bcontact (me|us|the office)\b/gi, "call $1");
  text = text.replace(/(\d\s*(?:mm|microns?)?)\s+(and|or)\s+(?=\d)/gi, "$1 to ");      // keep a range together
  for (const sentence of text.split(/[!?;\n]+|\.(?=\s|$)/)) {
    const low = sentence.toLowerCase();
    if (/^\s*if\b/.test(low)) { unread.push(sentence.trim()); continue; }
    for (const piece of sentence.split(/,|\band\b|\bbut\b/i)) {
      const clause = piece.trim(), c = clause.toLowerCase();
      if (!c) continue;
      let about = topic(c);
      if (!about.length && last && (/^not too/.test(c) || /^(broad|tight|light|heavy|none)\b/.test(c) || (/\bon the (mesial|distal)\b/.test(c) && TERMS[last]?.test(c)))) about = [last];
      if (!about.length && last && /^(about |around |~|by )?\d*\.?\d+\s*(mm|microns?|µm|um)\b/.test(c)) about = [last];
      if (!about.length) { if (!PLAIN.test(c) && !PREVIOUS.test(c)) unread.push(clause); continue; }
      const nums = sizes(c);
      for (const k of about) {
        let own = nums;
        if (about.length > 1) {                              // give each size to the nearest topic word
          const where = (key) => c.search({ side_contact: SIDE, bite_clearance: BITE, min_thickness: THICK }[key]);
          own = nums.filter((n) => about.every((o) => Math.abs(where(k) - n.at) <= Math.abs(where(o) - n.at)));
        }
        (parts[k] ||= []).push({ clause, c, nums: own, old: OLD_CROWN.test(low) });
        last = k;
      }
    }
  }
  for (const [k, list] of Object.entries(parts)) {
    const quote = list.map((p) => p.clause).join(", "), c = list.map((p) => p.c).join(", "), nums = list.flatMap((p) => p.nums);
    const item = { quote, value_mm: null, status: "unclear" };
    const values = [...new Set(nums.map((n) => n.value))];
    if (list.some((p) => p.old)) item.status = "unclear";
    else if (values.length === 1 && !(k === "bite_clearance" && values[0] > 0 && TOUCHES.test(text.toLowerCase()) )) {
      item.status = "number"; item.value_mm = values[0];
    } else if (!values.length && TERMS[k]?.test(c) && !VAGUE.test(c)) item.status = "words";
    if (doubtful(k, item, c)) { item.status = "unclear"; item.value_mm = null; }
    result[k] = item;
  }
  return { result, unread };
}

function readNote(note) {
  const low = note.toLowerCase();
  const alerts = [];
  if (CALL.test(low)) alerts.push("call");
  if (/\b(remake|redo)\b/.test(low)) alerts.push("remake");
  const marks = [...note.matchAll(/#\s*(\d{1,2})\s*:/g)], segments = [];
  if (marks.length > 1) marks.forEach((m, i) => segments.push([+m[1], note.slice(m.index + m[0].length, marks[i + 1]?.index)]));
  else segments.push([+(low.match(/(?:#|\bno\.?|\btooth)\s*(\d{1,2})\b/)?.[1] ?? 0) || null, note.replace(/(#|\bno\.?|\btooth)\s*\d{1,2}\b\s*:?/i, " ")]);
  let unread = [], before = null;
  const crowns = segments.map(([tooth, text]) => {
    const got = readPart(text);
    unread = unread.concat(got.unread.filter((u) => !/^\s*same\s*$/i.test(u)));
    for (const k of KEYS) {
      if (got.result[k].status !== "missing") continue;
      if (PREVIOUS.test(low)) got.result[k] = { status: "unclear", value_mm: null, quote: "" };
      else if (before && /^\s*same\b/i.test(text)) got.result[k] = { ...before[k] };
    }
    before = got.result;
    return { tooth, ...got.result };
  });
  return { crowns, alerts, unread };
}

// Same limits as compare.py.
function compareItem(key, item, m) {
  const words = item.quote.toLowerCase(), want = item.value_mm;
  if (key === "bite_clearance") {
    const gap = m.bite_gap_mm;
    let v = null;
    if (item.status === "number") v = Math.abs(gap - want) <= 0.1 ? "met" : "not_met";
    else if (item.status === "words") v = words.includes("out of occlusion") ? (gap > 0.02 ? "met" : "not_met") : /light|lite/.test(words) ? "judge" : gap > 0.1 ? "not_met" : "judge";
    return { measured: { gap: +gap.toFixed(2) }, verdict: gap < -0.1 ? "recheck" : v };
  }
  if (key === "side_contact") {
    const g = Object.values(m.side_gap_mm);
    let v = null;
    if (item.status === "number") v = g.every((x) => Math.abs(-x - want) <= 0.02) ? "met" : "not_met";
    else if (item.status === "words") v = g.every((x) => x <= 0.02) || words.includes("open") ? "judge" : "not_met";
    if (g.some((x) => x < -0.1)) v = "recheck";
    return { measured: Object.fromEntries(Object.entries(m.side_gap_mm).map(([k, x]) => [k, +x.toFixed(2)])), verdict: v };
  }
  const t = m.biting_thickness_mm;
  return { measured: { thickness: +t.toFixed(2) }, verdict: t < 0.3 ? "recheck" : item.status === "number" ? (t >= want ? "met" : "not_met") : null };
}

if (typeof module !== "undefined") module.exports = { readNote, compareItem, KEYS };
