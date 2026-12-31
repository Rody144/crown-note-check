# Crown note check

A dentist sometimes grinds a finished crown to make it fit. **Where was it ground, was the bite the reason, and what
should change in the design?**

**Try it in your browser, a finished example is already open:** [huggingface.co/spaces/Rody144/crown-grinding-check](https://huggingface.co/spaces/Rody144/crown-grinding-check) (English and Arabic)

<img src="docs/ground.png" width="420" alt="A crown in 3D with two ground places in red. The bite explains the first place, but not the second.">

You give it the design of a crown and a later scan, both as STL. It answers seven questions:

| Question | How well it works |
|---|---|
| **Where** was it ground, and how much? | [50 of 50 places](#try-it-with-your-own-files) of 1 mm² or more found, 1 of 40 untouched scans wrongly marked |
| Does **the bite** explain it? | [right for 95 of 104 places](#was-the-bite-the-reason) ground because of a high bite, wrong for 3, "can't say" for 6 |
| Was **a side contact** ground too? | [31 of 32](#was-a-side-contact-ground) at 0.2 mm, 11 of 32 at 0.1 mm, 0 of 66 untouched crowns wrongly marked |
| Is a piece missing from **the edge**? | [all 198 chips](#is-a-piece-missing-from-the-edge) of 0.3 mm depth or more found, 0 of 66 sound crowns wrongly marked |
| Does the crown **sit where it was planned**? | [agrees within about 0.03 mm](#does-the-crown-sit-where-it-was-planned) with gaps the authors of the scans measured themselves, on 32 real crowns |
| How could **the design change** if the crown is made again? | [about 90% of the ground volume](#if-the-crown-is-made-again-a-changed-design) already taken away in the changed design |
| Is the **same mistake repeated** over several crowns? | [2 of 2 hidden habits found](#several-crowns-is-there-a-repeated-mistake) in groups of eight crowns, 0 of 2 random groups wrongly called a habit |

**What these numbers are not:** apart from the row about the crown's position, the grinding and chips were always added on the computer, on scans of real printed crowns or on real
crown designs. Some of the crowns behind the first row were also used to set the limits. The tool hasn't been tested on
crowns ground by a dentist yet. It measures with plain geometry, without a trained model.

The project began with a different question, [is this crown what the dentist asked for?](#the-first-part-is-this-crown-what-the-dentist-asked-for),
where a language model reads the dentist's note and plain rules check its answer.

## After the dentist: where was the crown ground?

A crown can arrive a little too high. The dentist grinds it in the mouth and doesn't send it back, so the
lab counts it as a success and may repeat the mistake. If the crown is scanned again later, `grind.py`
compares that scan with the design and shows where material is missing. Over many crowns this can show a
place that should be designed lower.

### Tested on real scans

My first version was set on crowns ground on the computer, with scan errors that I guessed. Then I tried it on
real scans, and it marked 16 of 32 crowns that nobody had ground. Real printing and scanning errors were larger
than my guess. I raised the limit from 0.06 to 0.10 mm.

**32 printed crowns.** Each crown was printed and scanned by [He et al.](https://figshare.com/articles/dataset/34067511),
who also share the designs. I chose the limit on 16 crowns and checked it on the other 16. The crowns and scans
are real. The grinding was still added on the computer.

| Check on 16 printed crowns | Limit 0.06 mm | Limit 0.10 mm |
|---|---|---|
| Untouched crowns wrongly marked | 7 | **0** |
| Ground places of 0.5 mm² or more, found | 60 of 65 | 48 of 65 |
| Smaller places, found | 2 of 31 | 1 of 31 |
| Extra false places on the ground crowns | 49 | 2 |

The price is clear: it now misses light or small grinding, but a marked place can be trusted more.

**8 real teeth, three years apart.** [Towle et al.](https://zenodo.org/records/11801183) scanned models of baboon
teeth made in 1999 and 2002 and [measured the wear](https://doi.org/10.7717/peerj.17614). I compared the same
second molars:

![Teeth of two animals in 1999 and 2002, with the worn places in red](docs/real_teeth.jpg)

- The amount of material lost followed their values (correlation 0.93 on 8 teeth).
- The deepest point did not agree with theirs, so I don't trust single depth values on worn teeth.
- Red on the gums is not wear. The models differ there.

To repeat these tests, download the scans as described in `real_scans/crowns.py` and `real_scans/teeth.py`.

### The example on the web page

Eight crowns were ground on the computer with one repeated mistake hidden in them on purpose. The page shows
only what the tool found. On 20 other crowns ground the same way, with the 0.10 mm limit, it found 32 of 37
places of 0.5 mm² or more and none of 23 smaller ones, and marked none of the 20 untouched crowns.

### Try it with your own files

**Open it in your browser:** [huggingface.co/spaces/Rody144/crown-grinding-check](https://huggingface.co/spaces/Rody144/crown-grinding-check)

`space/app.py` is a small web page: upload the design of a crown and a later scan, both as STL, and see in 3D where
material is missing. The files can lie in any position, and the scan can also show the teeth beside the crown.
`check_scan.py` lines them up and refuses files that don't belong together. To run it on your computer:

    pip install -r space/requirements.txt
    python space/app.py

I tested the whole path, from file to answer, on the same printed crowns: 32 scans of the crown alone, and 8 scans
of the crown between teeth. The scan files were ground on the computer and saved in a random position:

| Test | First version | Now |
|---|---|---|
| Ground places of 1 mm² or more, found | 47 of 50 | **50 of 50** |
| Places of 0.5 to 1 mm², found | 3 of 10 | **9 of 10** |
| Places smaller than 0.5 mm², found | 0 of 20 | 7 of 20 |
| Untouched crowns wrongly marked | 2 of 40 | 1 of 40 |
| Extra false places on the 40 ground crowns | 2 | 4 |
| Crown of the other side, or a changed shape, refused (limit set on some of these pairs) | 6 of 6 | 6 of 6 |

**Why small places were missed.** A printed crown is a little rounder than its design, so some material is "missing" on every
cusp without any grinding. The first version could only ignore all small differences. Now `grind.py` estimates this
rounding from the crown itself and takes it away first. I set this on 16 crowns. On the other 16, with many more
grindings, it found 44 of 49 places of 0.5 to 1 mm².

An earlier version of this page said that places under 2 mm² were missed. I had measured the size of the ground places
too roughly in that test. The table above uses their exact size.

Very small places are still missed, and there are slightly more false places on ground crowns. If the design and the scan of a
single crown are swapped, the page can't always notice. The tables above this section, and the example on the first web page,
use the first version.

### Does it work on other teeth?

All the printed crowns above have nearly the same shape. So I also tried the whole path on 34 other crown designs, molars and
premolars. The files are not shared here. In this test the scans were made on the computer too, with rounding, bending
and noise, and saved in a random position. For 30 of the crowns I also had the real teeth beside them.

| Test | Crown alone | Crown between its own neighbours |
|---|---|---|
| Crowns with an answer | 34 of 34 | 30 of 30 |
| Ground places of 1 mm² or more, found | 57 of 57 | 43 of 43 |
| Places of 0.5 to 1 mm², found | 3 of 4 | 6 of 8 |
| Places smaller than 0.5 mm², found | 2 of 7 | 4 of 9 |
| Untouched crowns wrongly marked | 0 of 34 | 0 of 30 |
| Extra false places on the ground crowns | 2 | 0 |

Four scans of a whole jaw worked as well. Then I tried bad files on purpose. A hole in the scan and a noisy scan were no
problem on 7 crowns each. Designs exported with very large triangles made the tool stop on 5 of 7 crowns. That is
fixed now, and 14 of 14 give an answer.

**Front teeth.** I had no open designs of front teeth, so I made test crowns: 13 natural front teeth from jaw scans, turned into
hollow crowns on the computer, each with a straight and a curved lower edge. That gives 26 crowns, scanned and
ground on the computer like the ones above:

| Test on 26 front-tooth crowns | Result |
|---|---|
| Ground places of 1 mm² or more on the biting edge, found | 39 of 41 |
| Ground places of 1 mm² or more on the tongue side, found | 50 of 52 |
| Places of 0.5 to 1 mm², found | 4 of 4 |
| Places smaller than 0.5 mm², found | 0 of 6 |
| Untouched crowns wrongly marked | 0 of 26 |

At first, 6 of 48 large places were missed on the crowns with a straight edge. The tool measured the size of a place by counting
design points, and steep surfaces have fewer of them. It now uses the real distance between the points. I repeated the
tests on this page that use this part of the tool: one number got better, and the others stayed the same.

These scans are cleaner than real ones, so the first table says more about real scanning. For front teeth, only finding the
ground places is tested. The question about the bite is not, and the names of the places for several crowns are made
for back teeth. Bridges are not tested.

### If the crown is made again: a changed design

Crowns break, or are made a second time. If the lab uses the old design again, the new crown may need the same grinding again. So the
page also gives back a changed design as STL: the same crown in the same position, lowered where the scan shows missing
material (`adjust.py`). It also shows how thick the crown would be there, and warns if that is less than the
minimum you choose for your material.

I ground 24 real scans of printed crowns on the computer, two flat places on each, and compared the changed design with
the shape it should have:

| Test | Result |
|---|---|
| Ground volume that the changed design already takes away | about 90% |
| Taken away too much | about 4% |
| Changed designs where the tool finds no more grinding needed | 24 of 24 |
| Files with a closed surface | 24 of 24 |

The remaining 10% is mostly the edges of the ground places and small places the tool didn't find. In the worst case,
0.17 mm was left. I checked the thickness with a second method on four designs, and the two were within 0.02 mm.

It is a starting point for the designer and not a finished design. The tool can't be sure why the crown was ground,
and it doesn't rebuild the anatomy. I haven't made a crown from a changed design.

### Was the bite the reason?

Lowering the design only helps if the design was the problem. If you also add the opposing teeth, `bite.py` asks a simple
question: if the crown was too high, the opposing teeth reach the closest places first. Is an untouched place
clearly closer to them than the ground place? Then the bite alone doesn't explain it.

If the bite does explain it, the page also says how much closer the teeth came than in the files. That points to the
bite scan or the seating of the crown, which are worth a check before anyone changes the design.

I tested it on 29 real crown designs with their opposing teeth (the files are not shared here). The grinding and the scan errors
were made on the computer. I set the limits on 15 crowns and checked them on the other 14:

| Ground places on 14 crowns | Right | Wrong | "Can't say" |
|---|---|---|---|
| Ground because the bite was too high | 95 of 104 | 3 | 6 |
| Ground somewhere clearly farther from the opposing teeth | 22 of 25 | 0 | 3 |

- On most of these crowns, how much closer the teeth came was right within about 0.04 mm.
- With all files tilted by 6 degrees, the results were nearly the same (92 of 104 and 21 of 25).
- When the place was only 0.2 to 0.45 mm farther from the opposing teeth than the closest place, 8 of 26 were
  wrongly put down to the bite. The files can't really tell these apart.
- It looks only at closed teeth. Sideways movements are not included.
- The opposing teeth in the example on the page are made up.

### Was a side contact ground?

In a [survey of 1,777 US dentists](https://pmc.ncbi.nlm.nih.gov/articles/PMC5793929/) (2017), a bad fit to the next tooth was ranked third of five
reasons for making a crown again, close behind looks and shade. Occlusion was ranked last. The first versions of this tool looked
only at the biting side, so they couldn't see a side contact that was too tight.

Now `grind.py` checks the side walls too. It compares each place with the wall around it, because a scan placed only 0.02 mm to one side
already looks like grinding there. If the biting side was ground as well, the page suggests looking at the contact first: a tight
contact can keep a crown from going all the way down, and then the bite seems too high.

One flat side contact per crown, ground on the computer, from file to answer:

| Depth of the grinding | Real scans of printed crowns | 34 other designs, scans made on the computer |
|---|---|---|
| 0.2 mm | 31 of 32 | 30 of 34 |
| 0.15 mm | 25 of 32 | 23 of 34 |
| 0.1 mm | 11 of 32 | not tested |
| Not ground, wrongly marked | 0 of 32 | 0 of 34 |

I set the limits on 16 of the 32 real scans, using other grindings. Real side adjustments are often smaller than 0.1 mm, so many of them will be
missed: a mark means something, no mark means little. The page says a little less than was really taken away, for example 0.14 mm
instead of 0.2. It needs a scan of the crown alone, because the teeth beside it hide the contact. It can't see a contact that is too loose.

### Does the crown sit where it was planned?

A crown can feel too high although its design is right, if it doesn't go all the way down. If you add the jaw scan that the crown was
designed on, `seat.py` lines up the teeth beside the crown in both scans and measures where the crown ended up.

This is the only part tested on something that really happened. The [open scans](https://figshare.com/articles/dataset/34067511) by He et al. show 32 printed crowns
pressed onto prepared model teeth with 2 kg. The authors also published how much each tooth differs from its plan, and the gap between
tooth and crown. A crown should sit higher by exactly these two together:

| Biting surface of the tooth | Tooth error + gap, compared with the height measured here |
|---|---|
| Cheek side | differs by 0.03 mm (standard deviation within the four groups), correlation 0.68 |
| Tongue side | differs by 0.03 mm, correlation 0.81 |

- The gap alone doesn't correlate with the height. I had expected that at first. Most of the height differences in this study come from the
  tooth being higher or lower than planned. The gap still adds something: shuffled gaps did as well in 0.1 to 2.5% of the tries.
- The crowns sat between 0.17 mm deeper and 0.14 mm higher than planned. Only differences of 0.1 mm or more are called higher or deeper.
- With the crown lifted by 0.1, 0.2 or 0.3 mm on the computer, all 96 heights were right within 0.001 mm. That is an easy test, because
  nothing else changed.
- These were model teeth and one tooth shape. In a mouth, the teeth beside the crown can move or be ground, and then the answer is wrong.
- None of these crowns was ground. One of the 32 was wrongly marked as ground on the biting side.

The tool can't say why a crown sits high. I also tried to find lumps inside the crown that could hold it up. On the same 32 crowns the
marked ones didn't sit higher than the others, so I left that out.

### Is a piece missing from the edge?

In the same [survey of 1,777 dentists](https://pmc.ncbi.nlm.nih.gov/articles/PMC5793929/), open or badly fitting margins were the first reason for making a
crown again. There are many causes, such as the preparation, the scan or the design. This tool can check only one of them: whether
the edge of the finished crown is complete. A lab can do that before the crown goes out.

`edge.py` walks around the edge of the design and asks at each point how far away the scanned crown is. A printed edge is about
0.1 mm shorter and rounder everywhere, so only a place that is clearly worse than the edge around it is reported.

One chip per crown, made on the computer, from file to answer:

| Chip | Real scans of printed crowns | 34 other designs, scans made on the computer |
|---|---|---|
| 0.3 mm deep, 2 mm wide | 32 of 32 | 34 of 34 |
| 0.5 mm deep, 1 mm wide | 32 of 32 | 34 of 34 |
| 0.3 mm deep, 1 mm wide | 32 of 32 | 34 of 34 |
| No chip, wrongly marked | 0 of 32 | 0 of 34 |

- Two earlier versions wrongly marked four sound crowns among the 34 designs. Finding out why led to this version, so those 34 are not an
  independent test of it.
- In a quicker test, chips of only 0.2 mm were found about half of the time. The depth of narrow chips is reported too small.
- These chips are round and clean. Real ones are not, and I haven't tested any.
- It compares the crown with its design and not with the tooth. If the design has the wrong margin, or the edge is too short all the
  way around, it says nothing. It needs a scan of the crown alone that shows the edge.

### Several crowns: is there a repeated mistake?

One ground crown is a repair. The same place on many crowns is something to change in the design. The second tab
takes 5 to 12 crowns. For each ground crown you give the tooth number and click on its cheek side, and
`pattern.py` names every place, counts them, and says whether one place comes back more often than chance would
usually give.

I tested it on the 32 printed crowns, in four groups of eight. The grinding was added on the computer, every file was
turned to a random position, and the clicks on the cheek side were off by about 10 degrees.

| Test | Result |
|---|---|
| Groups with a hidden repeated mistake (6 of 8 crowns), found | 2 of 2 |
| Groups ground at random, called repeated | 0 of 2 |
| Places shown that were really ground there | 41 of 42 |

In thousands of made-up groups, about 1 random group in 20 was called repeated. A mistake on 80% of the crowns was
noticed in about 9 of 10 groups of eight, and one on 60% in about 7 of 10.

This test also showed me a mistake of my own. The first version could look at a crown from an angle that was up to 40 degrees
off when the file lay in an unusual position, so it gave places the wrong names. Now the crown is set straight on
its lower edge, which came within 4 degrees of the plane of the teeth beside it in the scan I checked.

### Several crowns: did one shared cause make them too high?

If the teeth come closer than in the files by the same amount on every crown, changing single designs doesn't help. One shared cause is likelier: the
bite scans, the seating of the crowns or how they are made. If you add the opposing teeth of each crown, the page compares how much
closer the teeth came on each one. It speaks of a shared cause only if at least 5 crowns agree within 0.08 mm and few
others speak against it. A crown that wasn't ground counts too: it shows that the teeth didn't come that close.

I used the 29 real designs with their opposing teeth again, ground on the computer. I set the rule on one half. On the other
half, the tool named an amount for 60 of 65 crowns that were too high by 0.1 mm or more, usually within 0.06 mm, and
for none of 45 crowns that weren't ground. Then I drew 600 groups of each kind from these crowns:

| Groups called "one shared cause" | 6 crowns | 8 crowns | 12 crowns |
|---|---|---|---|
| The same amount on all crowns (teeth 0.45 to 0.65 mm closer) | 79% | 90% | 98% |
| Each crown by its own random amount | 2% | 0% | 1% |
| Only half of the crowns share it | 18% | 10% | 15% |

The groups come from the same 13 crowns, so they are not independent. Two crowns that overlap the opposing teeth in the files by more
than 0.2 mm were left out. The rule can't say which shared cause it is, and it assumes that the teeth just
touched after grinding. In the example on the page the answer is that the amounts differ, because those
crowns were ground to different depths.

### What this doesn't show

I had no scans of crowns ground by a dentist, so this doesn't show where dentists really grind. All 32 printed
crowns have nearly the same shape. The method also needs a scan after the crown is fitted, which not every
clinic takes. Small studies have measured grinding this way before; the part added here is counting it over
many crowns.

## The first part: is this crown what the dentist asked for?

**Try it:** [huggingface.co/spaces/Rody144/crown-note-check](https://huggingface.co/spaces/Rody144/crown-note-check)

A dentist's note to the lab is often short, vague or missing something. This tool reads the note,
lists what was asked for, points out what needs a question, and then checks a finished crown
design against it.

![The page: a note, a summary and the measured crown](docs/page.png)

### The idea

1. The dentist sends a note with the case: "light contact, 0.3 mm clearance, minimum thickness 1.5 mm".
2. The designer makes the crown.
3. The tool puts the two side by side and says what matches, what doesn't, and what to ask the dentist.

In real work each case has its own note and its own crown. In the demo you choose the note, and the
crown stays the same, so you can see how the answer changes with what the dentist asked for.

| Result | What it means for the designer |
|---|---|
| Met | the crown is as requested |
| Not met | it differs from the request, so check it |
| The designer decides | the request is a word such as "light", with no number |
| Unclear | ask the dentist before going on |
| Not written | the note says nothing about it |

### What it does

1. **Reads the note.** A language model running on the same computer fills in three items for each
   crown: side contacts, bite clearance and minimum thickness.
2. **Checks the reading.** Plain rules go over every answer. The words have to be in the note, the
   number has to be in the note, and wording such as "a bit low" or "same as last time" becomes
   *unclear: ask the dentist*. I added this because the model on its own never said "unclear".
3. **Measures the crown.** Ordinary geometry, no AI: the gap to the opposing teeth, the gap or overlap
   with each neighbour, and the thinnest part of the biting surface.
4. **Compares.** Each request is shown as met, not met, or left to the designer. "Light contact" has no
   agreed number, so the tool shows the measurement and does not decide.

### How well it works so far

| Test | Model alone | With the rules |
|---|---|---|
| 10 new notes | 21 of 30 | 28 of 30 |
| 6 more new notes, some in microns | 14 of 18 | 16 of 18 |

These are the first results on notes the rules had not been adjusted to. The mistakes were used to
improve the rules afterwards, so running the tests today gives higher numbers.

The measurements are tested on shapes of known size and come within 0.02 mm for gaps and 0.05 mm for
thickness.

I also measured 30 real crowns with a second method and compared the two:

| Measurement | Both methods within 0.05 mm |
|---|---|
| Bite clearance | 28 of 29 |
| Side contacts | 33 of 48 |
| Thickness of the biting surface | 26 of 30, and all within 0.07 mm |

Bite clearance is steady. Side contacts are less so, often on the distal side.
The two methods share the same scans and the same choice of neighbouring teeth, so this is a consistency
check and not proof.

One distance could be checked against the design program itself. The case files keep the cement gap the
program was set to, which is the small space between the inside of the crown and the prepared tooth. I
measured that gap on the same 30 crowns. The result was within 0.01 mm of the setting on 26 of them and
within 0.02 mm on all 30. All 30 used the same setting. This supports the way distances are measured. It
does not check the bite and side contact numbers themselves.

Thickness gave some impossible results at first, because a deep groove on the outside could be taken for
the inside of the crown. The tool now uses the prepared tooth to tell the two apart. After the fix, 25 of
the 30 crowns were at or above the minimum thickness set in the program, and the other 5 were up to
0.12 mm below it. The program allows a designer to go below that minimum, so those 5 may be real.

When a number looks very unlikely, the page says so and gives no verdict, but it may not catch every
mistake.

### From one crown to a list

A designer or a reviewer has many crowns to look at, not one. The web page also has a review list: nine
crowns with nine made-up notes, sorted by what needs attention first.

1. Ask the dentist first: something is unclear, or the note says nothing.
2. Check the design: a request is not met.
3. The designer decides: the request is a word with no number.
4. Matches the note.

Opening a crown shows where on it each problem is: thin areas in red, and rings at the contacts and at the
closest bite spot. "Not met" comes from the made-up notes and says nothing about the original work.

## Limits

- The notes are made up, some of them modelled on wording that dental labs publish. No real
  prescriptions were used. The same person wrote the notes, the answers and the rules.
- None of the three results has been compared directly with the number a dental design program shows.
- The tolerances (0.10 mm for the bite, 0.02 mm for side contacts) are starting values, not a standard.
- Thickness covers the biting surface only, not the walls.
- The measured crowns are test cases. They are not my own designs. The web page
  has a separate part with pictures of designs I made in 3Shape.
- This is a learning project, not a medical device. The designer decides.

## Run it on your computer

You need Python 3.11 or later and [Ollama](https://ollama.com) with a model:

```
ollama pull qwen2.5vl:7b
python app.py
```

The page opens at http://localhost:8765 and nothing leaves the computer. On Windows you can
double-click `start.bat`.

To measure a crown (needs `pip install -r requirements.txt`):

```
python measure.py CASE.zip
python picture.py CASE.zip
```

Case files are not included. Only open scan files can be read; locked ones have to be exported from
the design program first.

Tests: `python -m pytest`

## The web page

`web/` is a version that runs in any browser with no installation. It has eight notes with the model's
answers saved in advance, and a box for typing your own. The box uses plain rules instead of the
model, because a model small enough for free hosting made too many mistakes (66 of 99 against 98 of 99
on the same notes, with the rules on). On 12 notes written before the box was tested it got 34 of 36
right, and the mistakes were fixed afterwards. Words it does not understand are shown, not guessed.

`python build_web.py` saves the answers again, `python build_queue.py CASES.json` prepares the review list, and `node web/check.js` tests the box.
`node web/hard.js` tries wording that could fool it, such as "do not make the contacts tight" or
"at least 0.3 mm". Those are treated as unclear, so the dentist is asked.

## Files

| File | What it is |
|---|---|
| `read_note.py`, `rules.py` | reading the note and checking the answer |
| `measure.py`, `compare.py` | measuring the crown and comparing it with the note |
| `picture.py` | the picture of the crown |
| `grind.py`, `simulate.py`, `build_grind.py` | finding where a crown was ground, and the test for it |
| `check_scan.py`, `pattern.py`, `adjust.py`, `bite.py`, `edge.py`, `seat.py`, `space/` | comparing your own STL files, finding a repeated place, the changed design, the reason, the edge, the position, and the web page |
| `real_scans/` | the tests on real scans of crowns and teeth |
| `build_web.py`, `build_queue.py` | preparing the data for the web page |
| `app.py`, `page.html` | the local page, in Arabic and English |
| `notes*.json`, `score.py` | the made-up notes with answers, and the scoring |
| `web/` | the version that runs in a browser |
| `docs/sources.md` | where the lab wording comes from |

Raghad Kafafy
