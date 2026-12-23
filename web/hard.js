// node web/hard.js     wording that could fool the typing rules. Each line: note, then what is acceptable.
const { readNote, KEYS } = require("./reader.js");
const u = "unclear", m = "missing", w = "words";
const CASES = [
  ["#3. 0,3 mm clearance.", m, 0.3, m],
  ["#3. Do not make the contacts tight.", u, m, m],
  ["#3. Avoid heavy contacts.", u, m, m],
  ["#3. No contacts.", u, m, m],
  ["#3. Contact me if you have questions.", m, m, m],
  ["#3. Clearance less than 0.3 mm.", m, u, m],
  ["#3. Clearance at least 0.3 mm.", m, u, m],
  ["#3. Clearance 0.3 mm or more.", m, u, m],
  ["#3. Minimum thickness 1 mm, max 2 mm thick.", m, m, u],
  ["#3. Not in occlusion.", m, u, m],
  ["#3. Heavy bruxer. Light contacts.", w, m, m],
  ["#3. Clearance 0.3.", m, 0.3, m],
  ["#3. Clearance 300.", m, u, m],
  ["#3. Clearance 5 mm.", m, u, m],
  ["#3. Occlusal clearance: .25mm, contacts: light", w, 0.25, m],
  ["#3. Light mesial contact, tight distal contact, occlusion light", w, w, m],
  ["#3. The bite registration is attached.", m, u, m],
  ["#3. Light contacts, tight contacts.", u, m, m],
  ["#3. Clearance 0.3 mm. Clearance 0.5 mm.", m, u, m],
  ["", m, m, m],
  ["عايز تلامس خفيف", m, m, m],
  ["#3 LIGHT CONTACTS, 0.3 MM CLEARANCE", w, 0.3, m],
  ["#3 light contacts 0.3 mm clearance 1.5 mm thickness", w, 0.3, 1.5],
  ["#3. Clearance 0.3mm (not 0.5)", m, u, m],
];
let ok = 0;
for (const [note, ...want] of CASES) {
  const got = readNote(note), c = got.crowns[0];
  const have = KEYS.map((k) => (c[k].status === "number" ? c[k].value_mm : c[k].status));
  if (have.every((h, i) => h === want[i])) ok++; else console.log(JSON.stringify(note), "want", want.join("/"), "got", have.join("/"), got.unread);
}
console.log(`hard wording: ${ok}/${CASES.length}`);
if (ok < CASES.length) process.exitCode = 1;
