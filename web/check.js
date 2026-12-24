// node web/check.js     scores the typing rules and checks them against compare.py's saved results
const fs = require("fs"), path = require("path"), root = path.join(__dirname, "..");
const { readNote, compareItem, KEYS } = require("./reader.js");
for (const f of ["notes", "notes_new", "notes_web", "notes_web_new", "notes_typed"]) {
  let ok = 0, all = 0, invented = 0;
  for (const n of JSON.parse(fs.readFileSync(path.join(root, f + ".json"), "utf8")).notes) {
    const got = readNote(n.note);
    for (const a of n.answers) for (const k of KEYS) {
      const h = got.crowns.find((c) => c.tooth === a.tooth)?.[k], w = a[k];
      const good = h && h.status === w.status && (w.status !== "number" || h.value_mm === w.value_mm);
      all++; if (good) ok++; else console.log(`  ${f} ${n.id} ${k}: want ${w.status} ${w.value_mm ?? ""} got ${h?.status} ${h?.value_mm ?? ""} "${h?.quote}"`);
      if (w.status === "missing" && ["number", "words"].includes(h?.status)) invented++;
    }
  }
  console.log(`${f}: ${ok}/${all}, invented ${invented}`);
}
const DATA = new Function(fs.readFileSync(path.join(__dirname, "data.js"), "utf8") + "return DATA")();
let same = 0, total = 0;
for (const e of DATA.examples) for (const c of e.crowns) for (const k of KEYS) { total++; if (JSON.stringify(compareItem(k, c[k], DATA.measured).verdict) === JSON.stringify(c[k].design.verdict)) same++; }
const QUEUE = new Function(fs.readFileSync(path.join(__dirname, "queue.js"), "utf8") + "return QUEUE")();
for (const q of QUEUE) {
  if (q.crowns.length !== 1 || q.crowns[0].tooth !== q.measured.tooth) console.log(`  list ${q.id}: tooth does not match`);
  if (!fs.existsSync(path.join(__dirname, "queue", q.id + ".jpg"))) console.log(`  list ${q.id}: picture missing`);
}
const GROUND = new Function(fs.readFileSync(path.join(__dirname, "ground.js"), "utf8") + "return GROUND")();
for (const g of GROUND) for (const k of ["before", "after"]) if (!fs.existsSync(path.join(__dirname, "ground", `${g.id}-${k}.jpg`))) console.log(`  ground ${g.id}: picture missing`);
console.log(`ground crowns: ${GROUND.length}, front cheek side: ${GROUND.filter((g) => g.spots.some((s) => s.zone === "front-cheek")).length}`);
console.log(`review list: ${QUEUE.length} crowns`);
console.log(`verdicts equal to compare.py: ${same}/${total}`);
