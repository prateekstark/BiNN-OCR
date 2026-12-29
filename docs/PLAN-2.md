# BiNN-OCR: plan for the next version

Status, 2026-12-23: stages 0 and 1 are done (results in section 9). Stages 2 to 8 are not started.
Extends [PLAN.md](PLAN.md); its goals S1 to S9 and its size limit still hold.

## 1. Where we are

olmOCR-bench, all 1,403 PDFs, `eval/official/score.py`. Targets are goals, not forecasts.

| Category | BiNN now | OCRia-nano-1 | Target | Stage |
|---|---|---|---|---|
| arxiv_math | 76.7 | 53.6 | 80 | 4 |
| headers_footers | 92.0 | 88.8 | 93 | 4 |
| long_tiny_text | 65.6 | 65.4 | 75 | 3 |
| multi_column | 68.2 | 69.8 | 75 | 4 |
| old_scans | 14.3 | 24.3 | 28 | 6 |
| old_scans_math | 11.8 | 0.0 | 30 | 5 |
| tables | 62.7 | 70.8 | 74 | 4 |
| baseline | 99.3 | 98.9 | 99.3 | - |
| **Overall** | **61.3** | **59.0** | **69** | |

On the held-out split OCRia still leads, 65.9 to 62.8. "Best in class" means winning there too.

## 2. What must not change

- Pure C++ and CPU only at run time. No Python, no GPU, no large libraries.
- 1-bit weights. All models together stay under 5 MB (now 2.83 MB; PLAN.md allows 10 MB).
- Printed papers and books in English and 12 Indian languages come first. No change may lower Mozhi accuracy
  by more than 0.3 points.
- LaTeX, reading order and tables are the product. Benchmark-only tricks are not accepted.

## 3. Can BiTorch make it faster without losing accuracy?

Not by swapping kernels. Measured on the i7-8550U on 2026-12-23:

| Question | Result |
|---|---|
| BiTorch's table-lookup idea at our layer sizes | Exact same integers, but 0.31x to 1.00x the speed of our `w1a8` (prototype, one thread) |
| BiTorch's own `W1A8` call at similar sizes | 30 to 116 GMAC/s including quantization; our kernel alone runs 104 to 114 |
| Best possible gain from any `W1A8` kernel | 1.35x: the kernel is only 26% of one-thread time on a scanned page |
| Switching to `W1A1` | Kernel 2.4x faster, whole page about 1.18x. Needs retraining, and the earlier untuned `W1A1` runs had CER 0.41 against 0.068 |

BiTorch's tables pay off on wide layers. Ours have 32 to 1,152 outputs, so building the tables costs more than
it saves. Repeat this test only if a layer with 2,048 or more outputs is added.

**Where BiTorch does help: training on Colab.** It gives one tested set of 1-bit layers instead of the copies
pasted into each notebook, and packed inference for GRPO rollouts and validation. The adapter's notes claim
8-10x for small rollout batches on the 940MX. That is unverified on Colab GPUs, so stage 2 measures it first.

**The real speed problem is PNG compression.** `pdftoppm -png` takes 3.65 s on `old_scans/12.pdf`, and the page
takes 4.67 s in total. Writing PGM instead takes 0.055 s. The pixels were identical on all 4 pages checked, and
`load_gray_image` already reads PGM.

## 4. Stages

Each stage ends with a gate. A failed gate means the change is not shipped.

### Stage 0: safe starting point
1. Commit the user's earlier kernel and BiTorch edits, then the benchmark work, as separate commits on a branch.
2. Add `eval/gate.py`: runs olmOCR dev, Mozhi, tests, model size and speed, then prints pass or fail against
   the last release.
3. Build a new hold-out of 30 scanned math pages from books that are not in olmOCR-bench. The current held-out
   split has none.
4. Run the official `parse-bench` scorer on ParseBench-2, and OCRia on Mozhi. Neither has been done. The
   README's ParseBench-2 numbers come from 32 PDFs and our own metric.
5. Correct the old comparison in the PowerPoint deck.

**Gate:** two runs of the same build give the same scores.

### Stage 1: speed with identical output (local, no training)
1. `tools/binnocr_server.cpp`: render to PGM in `render_pdf_page_png`.
2. Reuse text already read while choosing between the two line finders. Today up to about 28 lines are read twice.
3. Run `deskew_image` on a reduced image and on several threads (12.5% of one-thread time).
4. Vectorize the recognizer's attention and patch gathering (about 18% of one-thread time together).
5. Use one shared thread pool instead of new threads for each step.

**Gate:** steps 1, 2 and 5 give byte-identical Markdown on all 1,403 PDFs. Steps 3 and 4 may differ in rounding
but must not lower any category. Target: old scans from about 4.7 s to under 1 s per page.

### Stage 2: Colab training base
1. Move the shared model code out of the notebooks into `research/`, on top of `research/bitorch_backend.py`.
   Notebooks only install, mount Drive and call scripts.
2. Build BiTorch on Colab. Compare 500 training steps and a GRPO rollout against plain PyTorch with mixed
   precision. BiTorch converts to 32-bit inside `sign_ste`, so plain PyTorch may win. Use the faster one.
3. Test that both backends give the same output from the same weights, and that the exported `.binn` matches
   PyTorch on 200 lines.
4. Save to Drive every few minutes and resume automatically. Datasets stay on Colab: the laptop has 6 GB free.

**Gate:** the parity tests pass, and a killed run resumes correctly.

### Stage 3: larger recognizer (core of the project)
The recognizer has 4 layers of width 256 (598 KB). OCRia's report found that recognition is limited by model
size, and 1-bit weights make size cheap.

1. Train width 384 with 6 layers, about 1.4 MB, starting from `colab/phase1_birec_mozhi.ipynb`.
2. Data: full Mozhi training split, now with Tamil and Malayalam (0 samples today, 82.7% and 82.3%); the existing
   13-language lines; and new small, blurred and typewritten English lines for tiny text.
3. Train with float activations, then fine-tune with the same 8-bit rounding that the C++ engine uses.
4. Distil from a full-precision copy of the same network. Finish with the existing GRPO script.

**Gate:** Mozhi 6-language mean from 91.0 to at least 94.5 (Tesseract: 93.2), tiny text at least 72 on dev, and at
most 15 ms per line on one thread (now about 6.5). If it is too slow, use width 320.

### Stage 4: tables and reading order
OCRia alone passes 196 table tests, we alone pass 113, and both fail 185.

1. Sort our table failures on dev by cause and fix the rule-based ones first in `src/structure/rule_table.cpp`.
2. Train the small structure network from PLAN.md section 3.4. For each pair of words it predicts same row, same
   column, same cell or next block. It works for digital and scanned pages. Limit: 1 MB.
3. Data: PubTables-1M plus synthetic tables without rules. Stream it on Colab, since it is 117 GB.
4. Use the same network for column order, keeping the current rules when its confidence is low.

**Gate:** tables at least 72 and multi_column at least 72 on dev, with no loss in arxiv_math or headers_footers.

### Stage 5: scanned math
1. Measure first: how many formulas are missed, cropped badly, or misread. Current notes suggest many are missed.
2. Retrain the 182 KB page network for display and inline formulas, using typeset pages with simulated scan damage.
3. Retrain the math model on whole lines of mixed text and formulas. Keep the 2.07 MB size.
4. Reward rendered equality in GRPO, not string similarity, because the benchmark compares rendered formulas.

**Gate:** old_scans_math at least 25 on dev, with a similar gain on the new hold-out from stage 0.

### Stage 6: handwriting pack (optional)
PLAN.md put handwriting out of scope, but most of `old_scans` is cursive letters.

1. Train a separate English handwriting model of at most 1 MB, loaded only for cursive pages. The main recognizer
   stays untouched.
2. Data: the Library of Congress and National Archives parts of `olmOCR-mix-1025`, about 20,000 pages with human
   transcripts. Align lines to transcripts with the current recognizer and drop poor matches.
3. The `old_scans` test pages also come from the Library of Congress. Remove every training page that matches a
   test page by image or text before training.

**Gate:** old_scans at least 24 on dev, which is OCRia's level. Otherwise the pack is not shipped.

### Stage 7: beyond olmOCR-bench
1. ParseBench-2 (OCRia reports 59.2). Start with what needs no model: interactive form fields, bold, underline and
   strikeout from PDF fonts and lines, and element positions. Then vector charts, where OCRia scores 3.1.
2. LaTeX: compile every output and reach the 99% target (S4). No earlier measurement was found.
3. Indic PDFs with old non-Unicode fonts: detect a wrong text layer and use OCR instead.

### Stage 8: release
Score the held-out split once, rerun all benchmarks, and publish wins and losses in the README.

## 5. Colab budget

Community reports put the rates at about 1.1-1.2 units per hour for a T4, 1.5-1.7 for an L4 and 5.3-7.5 for an
A100, at $9.99 per 100 units. These are spending caps, not estimates. The stage 2 timing test shows what fits.

| Work | GPU | Cap (units) |
|---|---|---|
| Stage 2 tests | T4 and L4 | 10 |
| Stage 3 recognizer | L4 | 70 |
| Stage 4 structure network | L4 | 35 |
| Stage 5 page and math networks | L4 | 45 |
| Stage 6 handwriting | L4 | 40 |
| **Total** | | **200 (about $20)** |

With only 100 units: do stages 2 and 3, then stage 4 if units remain.

## 6. Rules for every experiment

1. Tune on dev only. Look at held-out scores only at release.
2. Run short tests with two seeds before a long run. Change one thing at a time.
3. Never train on benchmark PDFs. Check new data for overlap by image and by text.
4. Record every run, including failures, in `research/full/results.tsv`.

## 7. Risks

| Risk | Response |
|---|---|
| Larger recognizer is too slow | Width 320, or `W1A1` in the widest layers only, if accuracy holds |
| New languages hurt old ones | Keep the existing KL anchor and check each language |
| Scan gains do not transfer from synthetic data | Mix in real pages early and stop at the gate |
| Data licences | Mozhi and Bentham copies list no licence; IAM's terms need checking. Resolve before commercial use |
| Dev scores overfit | Fresh math hold-out, ParseBench-2 as a second benchmark |

## 8. Order

Stage 0, then 1, then 2 and 3. Stage 4's rule fixes can run on the laptop while Colab trains stage 3.
Then stages 5, 6, 7 and 8.

## 9. Results of stages 0 and 1 (2026-12-23)

**Stage 0**
- `eval/gate.py` checks a build against `eval/release.json`. Two runs of the same build gave identical Markdown on all
  1,403 PDFs, so scores are repeatable.
- Official ParseBench-2: BiNN 48.9, OCRia 59.2 (published). BiNN leads on forms (73.0 against 69.8; best local parser
  70.2) and trails most on layout (44.3 against 72.4) and formatting (67.2 against 82.2).
- Mozhi with the same input for both: BiNN 91.4, OCRia 83.7. BiNN loses only Tamil, 82.6 to 96.8.
- New scanned-math hold-out (159 formulas): BiNN 10.1%, OCRia 0.6%.
- The deck and the README show the corrected numbers.

**Stage 1**

| Pages | Before (ms) | After (ms) |
|---|---|---|
| Old scans | 4,646 | 899 |
| Scanned math | 1,320 | 777 |
| Tiny text | 1,631 | 829 |
| arXiv | 69 | 50 |
| Tables | 62 | 41 |

Markdown is byte-identical on all 1,403 PDFs. The retention loop was left alone: after the other changes the binary
kernel is the largest single cost, at 39% of one-thread time.

**What this changes in the plan**
- Tamil is the largest Indic gap, so it leads the stage 3 data.
- ParseBench-2 layout and formatting need no training for their first gains: figure regions, bold, underline and
  strikeout. Do them alongside stage 4 instead of waiting for stage 7.
- JPEG input is missing. It costs 21 ParseBench-2 pages and blocks phone photos.

## 10. Progress of stages 2 to 7 (2026-12-24)

Scores are on the olmOCR-bench dev split unless noted. "Before" is the release at the start of the plan.

| Item | Before | Now | Gate | OCRia |
|---|---|---|---|---|
| Tables | 62.1 | 72.7 | 72 | 72.5 |
| Scanned math | 11.8 | 28.6 | 25 | 0.0 |
| Scanned math, independent hold-out | 10.1 | 34.0 | similar gain | 0.6 |
| Multi-column | 68.4 | 68.9 | 72 | 67.8 |
| Pages whose LaTeX compiles | 84.2 (formulas were printed as text) | 99.4 | 99 | - |
| ParseBench-2 formatting | 67.2 | 81.1 | - | 82.2 |
| ParseBench-2 layout | 44.3 | 54.5 | - | 72.4 |

**Training**
- The Google account in the browser has no Colab compute units, so nothing was spent. The larger recognizer (D=384, 6 layers)
  ran on a free T4 at 515 lines/s until the free quota ended, 5.6 of 8 million lines in. Only the weights at 2.0 million
  lines had been copied. The laptop lowers their learning rate to zero over another 0.5 million lines (26 lines/s).
- Learning rates for batch 128 destroy the weights at batch 32: loss 0.45 rose to 1.43 in 800 steps with 1e-3 / 5e-2.
  2.5e-4 / 1e-2 is stable.
- The math model was fine-tuned on the laptop for 250,000 formulas typeset like old textbooks, with scan damage
  applied before the same crop preparation as in C++ (`research/prepare_textbook_math.py`, `research/train_math_v4.py`).

**What did not work**
- Rendering small scanned book pages at their native resolution: scanned math fell from 28.6 to 25.5.
- Multi-column failures are mostly not order errors. They are single characters that differ from the reference and poor hidden
  OCR layers, so the remaining gain has to come from the recognizer.

ParseBench-2 has no dev split. Table and layout rules were tuned on half of its pages (even MD5 of the page name) and
checked on the other half; both halves gained alike (layout +6.1 and +3.7).

**Update, 24 December, afternoon**
- The Colab Pro account (200 units, cap 100) is used through the `colab` command. The larger recognizer now trains there on a T4
  (2.2 units per hour) for 16 million lines, with 500,000 new English lines: public-domain prose, print and typewriter fonts, half
  of them small, with the scan-damage model of the math trainer (`research/prepare_print_lines.py`).
- After 1.5 million of the 16 million lines it already gives, on dev: tables 74.7, tiny text 83.0, multi-column 71.3, old scans 19.0,
  and a Mozhi mean of 94.5 (Tamil 97.6, Malayalam 98.6).
- The desktop app was closed three times by the kernel because memory ran out. The ParseBench scorer starts 8 processes of 1.5 GB;
  `eval/parsebench_provider.py` now limits them. The server returns memory after each job, and long runs have a memory limit.
- PDF pages are now read in one frame, the visible (cropped, rotated) page. Before, formulas and text could be shifted against each
  other on cropped pages, and text outside the visible page was included.

## 11. Goals added on 25 December

Order of the layout work: box check, page network, table-structure model. The others have no fixed order. The 100-unit Colab cap holds.

| # | Work | Gate or stop rule |
|---|---|---|
| 1 | Box tightness: compare our block boxes with the reference per class and side | Correct only offsets that make geometric sense; confirm on the check half |
| 2 | Page network marks pictures, text blocks and tables on digital pages too | Small test first; stop if it does not beat the rules. No DocLayNet page of ParseBench-2 in training. Watch speed |
| 3 | Table-structure model (section 12) | Section 12 |
| 4 | About 200 real documents: invoices, statements, forms, Indian-language scans, phone photos, old court judgments | Fix the bugs found |
| 5 | Confidence per block and per table cell | Calibrated against measured error rates |
| 6 | Small character language model per script, for words of low confidence only, never for digits | Fewer errors on every validation set |
| 7 | Line finding on handwriting: some crops hold two lines | old_scans on dev |
| 8 | Vector charts: 483 of the 568 ParseBench-2 chart pages are vector drawings | Done for bars and lines, see section 13 |
| 9 | Recognizer under 15 ms per line, measured on an idle machine | `eval/gate.py` |
| 10 | More Latin-script languages with generated text | No loss on the present languages |
| 11 | `pip install`, browser demo, one comparison page | Built locally; published only with the owner's explicit approval |

**Release rules**
1. Overall score above OCRia on olmOCR-bench and on ParseBench-2 (OCRia 59.2), confirmed by a full run with the final build and models.
   Single categories may stay behind.
2. No ParseBench-2 part (text, formatting, tables, charts, layout, forms) falls by more than 0.5 against `eval/parsebench2_official.json`.
3. The speed rule of `eval/gate.py` (at most 25 % slower per page) stays as it is.

Set aside for later: one shared page backbone with several heads, and JEPA pretraining.

## 12. A small table-structure model

Learn the grid of digital tables from word boxes instead of adding more hand-tuned rules.

- **Input:** words from the parser (box, size, bold, is-number) and ruling lines. No image. **Output:** for neighbouring words, same cell,
  same row or same column; plus heading, spans, and "not a table". Text is always copied, never generated.
- **Size:** 0.3 to 1 million 1-bit weights, 50 to 150 KB. Scans could use it later, because OCR also gives words with boxes.
- **Data:** public table sets, only after their licences and formats are checked, and tables generated from HTML with the hard cases that
  the rules get wrong: wrapped headings, separate currency columns, missing rules, spanning headings.
  100 of the 149 `complex_table_headers` pages of ParseBench-2 come from PubTabNet, so those papers must be left out of training.

| Step | Work | Gate |
|---|---|---|
| 1 | Float model, digital tables only | Clearly better than the rules on olmOCR dev tables and the ParseBench tuning half, else stop |
| 2 | 1-bit weights, C++ port, rules as the fallback when the model is unsure | Same scores as step 1 |
| 3 | Confirm | ParseBench check half |

The 100-unit Colab cap still holds. The main risk is that public tables are cleaner than real filings.

## 13. Vector charts

483 of the 568 chart pages of ParseBench-2 are vector drawings with live text, so no network is needed: `src/structure/chart_read.cpp` measures
bars and lines and reads the scale from the axis labels, the grid or the printed values. Official chart score 3.7 -> 37.6 on all pages
(OCRia 3.1). Pie and scatter charts, series names from coloured text and slanted labels are open.

A chart leaves few numbers inside of it unexplained. Without that check, shaded cells of insurance tables were read as bars. Charts are
read before tables, so that text around a chart is never lost.

## 14. Progress on 25 December

olmOCR-bench is the dev split. ParseBench-2 is the official scorer on all pages, with the build of the morning.

| Item | Release | Now | OCRia |
|---|---|---|---|
| olmOCR-bench, overall | 63.5 | 70.4 | 59.4 |
| Scanned math | 11.8 | 39.5 | 0.0 |
| Scanned math, independent hold-out (159 formulas) | 10.1 | 45.9 | 0.6 |
| ParseBench-2, overall | 48.9 | 62.7 | 59.2 |
| ParseBench-2, layout | 44.3 | 67.4 | 72.4 |
| ParseBench-2, tables | 48.0 | 55.8, later builds below | 59.5 |

**Tables.** On the tuning half the weighted table score rose from 56.1 to 60.3 in the afternoon: number triangles, stacked tables, headings
centred over several columns, columns taken from the rows of numbers, dotted leaders, pages that lie upside down, picture fonts, and page
images instead of scrambled text layers.

**Speed.** Measured against the reference build on the same machine: scans 1.0 s per page (limit 1.12), scanned math 0.9 s (limit 0.97).
The formula decoder spent most of its time streaming attention keys from memory; it now shares them between the search beams, keeps them as
half floats, and multiplies 1-bit weights by table lookup, which is faster for one to three rows. The page network runs beside the first readings.

**Training lesson.** Plain CTC training after reinforcement learning undid its gains. The main cause was BatchNorm: every batch comes from one
source, so its statistics differ from the average used for reading, and only the RL trainers kept the statistics fixed. Errors after the
same 300,000 lines, starting from the best RL model:

| Set | Start | Statistics per batch | Statistics fixed |
|---|---|---|---|
| Old scans | 3.2 % | 4.7 % | 3.5 % |
| Tiny text | 6.0 % | 8.8 % | 6.2 % |
| Real letters | 14.9 % | 14.1 % | 13.0 % |

`research/train_rec.py --freeze-bn --anchor 0.5` is now the way to continue from an RL model. The current round adds 149 letters and signs
(European Latin letters, section and degree signs, check boxes) that the recognizer could not output at all.

## 15. Progress on 26 December

The recognizer of the release is `rec_retnet_13lang_d384_v16`, the larger model after a round on European Latin letters and a long RL round.
A further round on letter-spaced and faint print (v17) changed nothing on whole pages (olmOCR old scans 25.9 against 26.1, scanned math 38.4
against 40.0, ParseBench-2 scans 19.9 against 20.0), so more data of the same kinds is no longer the way forward. Colab: 74.5 of 100 units used.

ParseBench-2 with the build of the evening before: 64.2 overall (OCRia 59.2). Parts measured one by one since then:

| Part | 25 December | 26 December | OCRia |
|---|---|---|---|
| Text | 61.9 | 63.0 | 68.5 |
| Layout | 69.7 | 72.2 | 72.4 |
| Charts | 37.5 | 52.5 | 3.1 |

Every chart rule was made on the tuning half of the pages. The other half rose from 32.9 to 47.5.

**Faults that lost text without a sign**

- Lines wider than 480 pixels are read in pieces. The cut went to the whitest column, and in clean print the gap between two letters is as
  white as a word space, so words were split. The cut now needs a gap as wide as a word space.
- The page network outlined a table too narrowly, and the lines were cut at that outline. The area now covers whole lines.
- One box that reached past the page edge made the layout scorer misread every box of the page. Boxes are now clipped to the page.

**Text layers that lie**

- Composite fonts whose table calls several letters a space: the glyph number less 29 is the ASCII letter in most TrueType fonts.
- Indic text with impossible vowel signs is read from the image.
- Pieces of words with no typed space between them are joined, pieces of lines in the text layers of scans too.

**Charts**

- Names at an angle, letters drawn as shapes, marks over the bars, years under every third bar, shaded bars, and bar charts that are pictures.
- What is left: line charts that are pictures, scatter plots, pies, logarithmic scales, dashed lines.

**Speed**

The features of the last days had made some pages several times slower. Measured side by side with the previous release:

- Poppler decodes a JPEG 2000 image completely to learn its colour format. The glyph dump now shows it an empty image of the same size.
- A page is rendered once, not up to three times. The text layer of a scan is judged from its words first: on 33 development pages
  the look at the image had changed the result 3 times, and all three had visibly poor text.
- Ruling lines of a scan are looked for only where rows look like a table. Beside formulas, short rules are fraction bars.
- `pdftotext` and the glyph dump run at the same time.
- Two shortcuts cost accuracy and were taken back: ignoring letters drawn as shapes when six numbers stand nearby (charts 56.8 -> 53.0),
  and trusting the first line finder at a confidence of 0.88 instead of 0.90 (four formulas of one page).

Scanned math stays about a quarter slower than in the previous release, because the larger recognizer reads every line. The release
gate reports such a group with `--allow-slower` and keeps the old time as the reference.

## 16. Release of 26 December

All numbers come from one build and one set of models, on every page of both benchmarks.

| | Previous release | This release | OCRia |
|---|---|---|---|
| olmOCR-bench, all PDFs | 61.3 | 69.4 | 59.0 |
| olmOCR-bench, held-out PDFs | 62.8 | 69.5 | 65.9 |
| ParseBench-2, overall | 48.9 | 67.5 | 59.2 |
| ParseBench-2, mean without charts | 57.9 | 70.5 | 70.5 |
| Mozhi words, mean of six scripts | 91.0 | 97.5 | |
| Mozhi lines, mean of six scripts | 91.4 | 95.0 | 83.7 |
| Scanned-math hold-out | 10.1 | 45.3 | 0.6 |

Behind OCRia: old scans (22.2 against 24.3), ParseBench-2 text (62.9 against 68.5), held-out multi-column pages (68.2 against 73.0).
Lower than before: Mozhi lines in Kannada and Telugu, 0.9 points each.

Next: a small network for tables without rules, handwriting, the text score on scans, and the speed of scanned math.

## 17. After the release

**Charts.** Tuning half 56.8 -> 63.5, check half 47.5 -> 51.9. The gains came from pages with a score of zero: years under some of the bars, scales that
run downwards or are logarithmic, lines that are clipped at the plot, panels that share a legend, bars drawn as thick strokes, dot plots. Tables did not change.
One page of the check half was looked at by mistake while the rule for thick strokes was made.

**Handwriting.** `src/vision/hand_lines.cpp` finds whole lines by their even pitch. The lines are nearly perfect on the pages that were looked at, but the olmOCR tests
stay the same (90 of 352): the recognizer reads "portunity to send a line by him to you" as "fohonly to ere a berie by hen to gore". The letters it was
trained on were cut by the old finders, which chop words and merge lines.
Cutting 200 pages of Library of Congress letters again with the new finder gave only 3 to 8 % more usable text (2,418 lines against 2,358, and 3,014 against
2,851), nearly all of it typed. The transcripts keep the line breaks on 16 of 200 pages, so lines cannot be matched by their number, and keeping lines by
their position between two good ones adds about 1 to 3 %, some of them wrong. The line finding of section 11 is done, without a gain in the score. Old handwriting
needs a recognizer trained for it (stage 6, about 40 Colab units).

**Letter models.** `models/indic_letters.bin` (665 KB, made by `train/export_letter_lm.py` from the training texts) says for nine scripts how likely a letter is
after the last three of its word. The recognizer uses it only for lines below a confidence of 0.985 and never for digits. Errors:

| Set | Without | With |
|---|---|---|
| Scanned words, validation | 2.49 % | 2.10 % |
| Printed lines, validation | 3.48 % | 2.37 % |
| Mozhi test, character accuracy | 97.48 % | 97.92 % |
| Mozhi line pages, character accuracy | 94.96 % | 95.76 % |

Every language gains on every set. The printed lines come from the same generator as the training texts, so their gain is flattered.

## 18. Table-structure model: first tests (26 and 27 December)

Question: does a small model find columns and rows clearly better than the rules? If not, this part stops here.

- **Model** (`research/table_net.py`): 0.95 million weights, float for now. It sees the words of one table (place, shape, hashed text), 128 places across the table and the text lines. It answers where the column borders are and which line begins a new row. It copies no text.
- **Data**: FinTabNet.c and a third of PubTables-1M (both CDLA-Permissive 2.0), word boxes and structure only. A tenth of the companies and papers is kept for validation and never trained on; the official test part is left out.
- **Augmentation** (`research/table_aug.py`): every sample is made afresh. About 60 % are set again from the cell contents with other widths, alignments, line breaks, spacing, and some of the rows and columns. Most samples then get the damage of scans and OCR: skew, waves, uneven boxes, joined and split words, misread letters, lost words, specks. It works on word boxes, not on pixels: the model never sees the image.
- **Label repair**: the boxes of FinTabNet.c cut through leader dots, so part of the dots counted as numbers. Leader dots are removed before training, and must be removed before the model is asked.
- **Rules on 749 validation tables of FinTabNet.c** (no ruling lines given, so this is a little unfair to them):

| | relation F1 | table exactly right | columns | rows |
|---|---|---|---|---|
| as printed | 0.873 | 0.491 | 0.908 | 0.724 |
| augmented | 0.710 | 0.280 | 0.712 | 0.511 |

**First answers (27 December).** The float model at a third of its training, put into the parser in place of the rules' grid but inside the regions that the rules find,
on the tuning half of the ParseBench-2 table pages (weighted): rules 61.4, model on tables without a drawn grid 62.7, model on all tables 60.6. So drawn grids stay with the rules.

**Leak found.** 35 papers of the benchmark (58 tables, behind `complex_table_headers`) were in the PubTables-1M sample of this float model. It will not ship and teaches no other
model; its numbers for `complex_table_headers` do not count. `research/table_benchmark_papers.json` keeps all 101 papers out of every later run.

**W1A8 in the parser, unfinished (step 52,000 of the first run):** 61.2, below the rules (61.4). Taking the better of the two on every page would give 64.7. Two causes that more training
does not remove: the model did not see ruling lines, and 128 places are too few for tables of 30 columns. The next run has synthetic ruling lines, 192 places and repeated
columns, and starts from those weights.

**What ships is W1A8:** 1-bit weights and 8-bit activations in all large layers and in the word table (2.6 of 2.7 million weights); the small layers for the 20 features and the
answers are not 1-bit. It is trained from scratch with straight-through signs; `--rule ivon` and `--rule bayes` learn the same model with IVON-sign or BayesBiNN 2.0 for comparison.

## 19. Charts, second round (27 December)

Tuning half 63.5 -> 67.3, check half 51.9 -> 55.2 (looked at once, for confirmation). 1,710 other pages (olmOCR dev set and ParseBench-2 tables, tuning half) did not change.
New: pies and rings (share of a slice = its area, printed values where they agree), single and stacked areas, categories in two levels ("2020 Q2"), sideways names,
scales on the right. The three scatter pages with a score of zero are pictures and stay unread.

Third round, same night: tuning half 67.3 -> 69.2, check half 55.2 -> 56.3; 350 other pages did not change. New: bar panels side by side that share their row names,
stacks drawn as nested bars, two-digit years, one series in two shades, numbers of a line that crosses the bars. About 1.2 of the 1.9 points come from one report.

## 20. The table model is in the parser (27 December)

`models/table_1bit.bin` (0.47 MB, W1A8, 0.95 million weights; all models together 4.98 of 5 MB). It sets the grid of every table without drawn columns. Drawn grids stay with the rules.
Without the file the parser works with the rules alone.

| | rules | with the model |
|---|---|---|
| ParseBench-2 table pages, tuning half (weighted) | 61.42 | 63.97 |
| ParseBench-2 table pages, check half (looked at once) | 58.74 | 60.64 |
| olmOCR-bench tables, dev half | 76.7 | 77.6 |

Every one of the five ParseBench-2 table groups gains on both halves. The other olmOCR groups that were tested (headers and footers, columns, tiny text) did not change.

- **Final training:** 202,000 steps on a T4 with synthetic ruling lines, 192 places and repeated columns. Validation tables fully right: 72 % as printed, 67 % with scan damage.
- **The model alone was not enough.** Put in as it was, it lost 3 points on olmOCR tables (76.7 -> 73.4). What it needed around it (`TableNet::rebuild`): words one space apart
  answer together; the words of a text line vote on their row; a number under a number begins a new row; borders and rows of the rules count when the model gives them at least 15 %;
  no columns that hold only spanning cells; and when it is unsure about columns or rows, the grid of the rules stays.
- **Straight-through signs against Bayesian rules**, 8,000 steps each on the same data: loss 1.29 (straight-through), 1.40 (IVON-sign), 1.89 (BayesBiNN); tables fully right as printed
  12.9 %, 9.4 %, 2.5 %. Straight-through stays. A longer run could still order the first two differently.
- **Speed:** 15 ms for a table of 240 words. The table group of the gate takes about 66 ms a page against 57 ms for the release, measured side by side; the times were noisy that day,
  so the gate has to confirm it on a quiet machine. (The recorded 41 ms of the release cannot be reached on this machine at present, by the release either.)
- **Next lever:** tables that stand close together are read as one (24 of 242 pages in the heaviest group score zero, several for this reason). The model could learn to mark the first
  line of a new table from stacked pairs of training tables.

**Fault of the release found on the way:** the English word list was looked for in the working folder only. A server started elsewhere with `--models-dir` ran without it and without a
warning: scans were read slightly worse, and pages with broken fonts came out as garbage. The published numbers are not affected, they were measured from the project folder. Fixed.

## 21. Small pictures of tables, confidence, and the next recognizer (27 December, running)

- **Largest hole found:** 55 of the 78 `complex_table_headers` pages of the tuning half are pictures about 490 pixels wide; 44 of them scored zero. Now they are enlarged smoothly and
  stretched in contrast, taken as one table, and cells such as `n = 115` stay text. Cells read right: 30 % -> 39.5 %; pictures with one table of the right size: about 10 -> 22 of 55. The group
  score moves little (20.4 -> 21.7), because one wrong letter costs a row. Scans, tables and tiny text of olmOCR (dev) kept their scores.
- **Reading is the limit there:** the shipped recognizer has 20 % wrong letters on such print, 3 to 6 % on normal print. `research/prepare_screen_lines.py` makes that print from real table cells.
- **Round v18, on the laptop:** 27 % small screen print; the rest is Indic, European Latin and handwriting, so that nothing is forgotten. `--guard` measures the shipped model on every set and
  language and lets a checkpoint that reads one of them worse lose the choice. `augment.screen` gives the same damage to every script while training; handwriting now gets the strong augmentation.
- **Confidence in JSON:** `confidence` per block, `cell_confidence` for tables read from pixels, `grid_confidence` for tables set by the table model. The last one is a probability: measured on 3,000
  validation tables, half with scan damage; on the unseen half the mean gap to the true share was 0.026. The reading confidence was measured later, with v18 (section 27).

**Training tables were being thrown away (found 27 December, by the session that tests looped models).** `parse()` counted captions and text around a table as strays and refused the table. The
shipped table model therefore learned from 38,676 of 304,091 tables, those without text around them. Checked on 5,500 sampled tables: PubTables-1M 7 % -> 99 % usable, FinTabNet.c 32 % -> 98 %, no
table lost or changed. On the kind it never saw, the shipped model gets 74 % fully right as printed, against 82 % on the kind it knows; its grid confidence holds on both. Validation now keeps the two
kinds apart (`val`, `new`). Open: whether training on all tables raises the benchmark scores.

## 22. Reading the output by hand (27 December)

The owner looked at a comparison page and found that OCRia-nano-1 reads well although we pass more tests. Seven random pages were read against the original: ours was better on two, OCRia on one (a slide), four
were level or failed on both sides. **The olmOCR tests do not see what a reader sees:** after the changes below 398 of the development pages differ and the score is the same (71.3). ParseBench-2,
tuning half: text 64.46 -> 64.60, formatting 82.18 -> 83.19.

- **Fixed:** nested lists; raised and lowered letters (`u<sub>total</sub>`); one paragraph per reference; captions apart from the text; tables after the text beside them in two-column pages;
  section numbers with their headings; headings by type size; no tables from scraps of handwriting; list items that go on with a capital letter; frames around links are no underlines.
- **Text that was lost:** a legal notice at the foot of a page was dropped as a running foot except for its last line. Paragraphs at the page edge are now kept.
- **Accepted:** two tests of olmOCR fail because they expect `S K` where the page has a lowered K.
- **Still worse than it should be:** papers from the 1990s with Type 3 fonts have no headings; words that a PDF draws twice come out twice; pull quotes break into parts; handwriting and
  determinants are not read. Rule for later work: read a fresh random sample by hand before a release, not only the scores.

## 23. 200 real documents (27 December)

Pages of the National Archives and the Library of Congress (olmOCR-mix-1025, ODC-BY; none of them is a benchmark page), parsed without a crash or an error. Words found: 73 % on the National Archives
(typed letters, forms, some handwriting), 41 % on the Library of Congress (mostly handwriting). These pages serve to find faults and are also training material for the recognizer, so the numbers are no score.

- **Speed fault:** a scan with a colour profile took up to 78 s, nearly all of it in `pdftoppm -gray`, which sends every pixel through the profile. Such pages are now rendered in colour and made gray by us: 78 s -> 4 s.
- **Mirrored scans** (thin paper scanned from behind) came out as garbage. When hardly a line reads, a few lines are tried mirrored, and the page is turned over if they read clearly better.
- **Pictures and posters:** single stray signs, also of other scripts, are dropped on pages with six or more of them.
- Words that a PDF draws twice come out once; papers with Type 3 fonts get their section headings.
- **Open:** blurred carbon copies (a typed profit and loss statement: right table, wrong letters) and handwriting; both depend on the recognizer round that is running. Still to test: phone photos, invoices, Indian-language scans.

**Recognizer round, corrected:** after 192,000 lines the small print was at 10.9 % errors (from 20.3 %), but Indic words had gone from 2.6 to 3.1 % and old print from 3.2 to 3.9 %. The guard showed it; the round
starts again from its best checkpoint with half the learning rate, twice the tie to the shipped model, less small print, and the real letters.

## 24. Phone photos and white text on dark ground (27 December)

Test set: 40 English pages of Real5-OmniDocBench (Apache-2.0; real phone photos of printed pages), each in five conditions. It is only used for measuring, never for training. Score: share of the words of the page
that come out (recall). The new steps were developed on these same 40 pages, so the "now" column is a little flattering; the other 1,315 pages of the set are untouched.

| Condition | before | now |
|---|---:|---:|
| flat scan | 0.854 | 0.922 |
| tilted | 0.625 | 0.887 |
| bent paper | 0.766 | 0.814 |
| bad light | 0.773 | 0.866 |
| photo of a screen | 0.799 | 0.881 |

What was added (`src/vision/photo.cpp`):

- **The sheet is found and flattened.** Each side of the sheet is a curve on which the picture steps from dark to light. Slant and curl are undone together. A side outside the picture is taken parallel to the opposite one. An edge
  does not count when paper just as light goes on beyond it, so no column is cut off.
- **Even light.** The page is divided by the brightness of the paper when that varies (shadow of a hand, a lamp from one side).
- **White letters on dark ground** (slides, banners, table headings) could not be read at all, also in plain scans: three slides went from nearly nothing to nearly everything. A dark area is turned over only
  when the recognizer then reads clearly more there, so photographs and pages in deep shade stay as they are.
- **Headlines** many times larger than the text are looked for in a smaller copy of the page. One is taken only when it reads surely and reads more than the lines found there before.
- The test for sideways pages uses both line finders; without a sheet a photo may lean up to 20 degrees; PNG files are turned upright by their EXIF tag, as JPEG files already were.

The steps for sheets and dark areas also run on scanned PDF pages. olmOCR-bench dev stays at 71.3. The first version, before dark areas and headlines, changed none of 40 archive pages by more than 0.013. In JSON, the coordinates of a photo refer to the flattened page.

**Open:** strongly crumpled paper (the curl is taken from the edges only), motion blur, white-on-black print in pictures that are photographs at the same time, and speed (4 to 9 seconds for a 12-megapixel photo while a training runs
on the same laptop).

**Recognizer training:** single states of 1-bit weights swing between the languages (Indic words 2.4 % errors at 128,000 lines, 2.8 % at 192,000). `train_rec.py --ema 0.999` keeps a running average, which is what gets checked and kept.
The first check of the average, at 256,000 lines, is the best so far: every set is better than with the shipped model (Indic words 2.49 against 2.56 %, small print 11.3 against 20.3 %, typed and handwritten letters 15.0 against 17.0 %).

**Table model trained on all 304,091 tables** (192,000 steps, Colab; the shipped one saw 39,000 of them). The model alone is better, most of all on tables with text around them:

| Validation tables fully right | shipped | new |
|---|---:|---:|
| as printed | 72.7 % | 74.4 % |
| with scan damage | 67.3 % | 70.4 % |
| with scan damage and text around | 60.6 % | 66.0 % |

In the parser most of that does not arrive. ParseBench-2 tables, tuning half: 64.60 -> 64.83 (95 % interval of the difference -0.4 to +0.9; 114 of 893 pages changed). olmOCR tables dev: 78.3 -> 77.5 (6 tests won, 11 lost of 644, which can be chance).
Insurance filings, 72.0 -> 70.1, is the only group with a difference beyond chance. Of its largest losses, one page has a better header than before (right column names where the shipped model mixes two up) and two merge a label cell with the sentence beside it.
The limits and votes around the model were set with the shipped weights, which favours them. Decided on 27 December: the shipped weights stay for now (changed on 28 December, section 26). Before the new ones are judged for good, the rules need to be fitted to them.

## 25. Indian-language pages (28 December)

Test set: the small split of Sarvam Indic OCR Bench (Apache-2.0; 918 text blocks of real pages in 18 languages we support, 19th century to today). Only for measuring; its full test split is untouched. Empty output counts as wrong. Same recognizer in both columns; the steps
were developed on these blocks.

| | before | now |
|---|---:|---:|
| words right | 50.7 % | 63.2 % |
| characters right | 75.5 % | 85.2 % |
| empty blocks | 28 | 1 |

Mozhi (single clean words, 97.9 % of characters) had hidden this gap. Most of it was line finding, not reading:

- **Signs back to their lines** (`gather_signs`): vowel signs above and half letters below were cut off or taken for lines of their own, so lines were read without them. On pages in Indian scripts both line finders now run on the whole
  page, every sign goes to the line it touches, and the set that reads the most text surely is kept. A line is read with and without its signs when they could belong to the next line.
- **Cut-outs get margins** (`set_on_page`): in a picture of one line or paragraph the stems of large letters were erased as table rules.
- **Indian text is no formula:** the page network took some lines for formulas and replaced them.
- **Letters that only the page tells apart** (`settle_scripts`): Assamese and Bengali ra, and the visarga of Sanskrit that reads as a colon.

Checks: 120 photos score the same as before; of 431 olmOCR dev pages one differs (scribble in both versions). Pages in Indian scripts take up to twice as long.

**Open:** Sanskrit (31.7 % of words), Odia (44.4 %) and Dogri (46.1 %), very small print, old print, handwriting: reading errors, for the recognizer. About a quarter of the remaining loss is text of neighbouring blocks that is on the picture but not in the transcript.

**Receipts, first test:** 80 of 361 receipts of the SROIE test part (CC-BY-4.0, only for measuring): 75.5 % of the words found, totals 89 %, dates 85 %, company names 47 % right. The errors are till-printer fonts (RM read as RH, MART as HART).

## 26. Table model on all tables, compared again with limits of its own (28 December)

The limits that decide when the model is overruled had been set with the shipped weights. Both models got their own, from the certainty logged for every table: doubt about the columns 0.10 (shipped) and 0.15 (new) instead of 0.06, doubt about the rows 0.14 instead of 0.10, and no limit on
words outside their columns.

| | ParseBench-2 tables, tuning half | same, untouched half | olmOCR tables dev |
|---|---:|---:|---:|
| shipped weights, old limits | 64.60 | 61.17 | 78.2 |
| shipped weights, new limits | 64.95 | 61.61 | 78.5 |
| new weights, old limits | 64.83 | 62.21 | 77.5 |
| new weights, new limits | 65.13 | 62.38 | 77.7 |

On the untouched half the new weights win by 0.77 over the shipped ones with new limits (95 % interval 0.03 to 1.53) and by 1.21 over what was in the parser (0.51 to 2.03). The loss on insurance filings of the tuning half does not come back there (-0.25). On olmOCR they win 5 tests and
lose 10 of 642, which can be chance. Blends of the old and new weights (they differ in 9.6 % of the bits) are worse than either.

**Decided on 28 December: the new weights are in `models/table_1bit.bin`**, with `kDoubt` 0.15 and `kAstray` 0.14. The parser gives the tested output on all 305 pages compared. The certainty curve `right_share` was measured for the new weights as well and stays. This replaces the advice of section 24.

## 27. Recognizer v18 finished (28 December)

900,000 lines on the laptop: small screen print, European Latin, letters of archives, all Indian scripts and handwriting, averaged weights. Same parser in both columns.

| | shipped (v16) | v18 |
|---|---:|---:|
| Mozhi words, six languages, characters right | 97.92 % | 98.20 % |
| Indian-language blocks, words right | 63.2 % | 64.7 % |
| tables in pictures (ParseBench-2, tuning half) | 23.0 | 31.7 |
| olmOCR dev overall | 70.3 | 70.8 |
| of which old scans | 25.6 | 27.8 |
| of which old scanned math | 40.2 | 39.3 |
| receipts, words found | 75.5 % | 79.3 % |
| phone photos, words found (mean of five conditions) | 87.4 % | 88.0 % |

Losses: English blocks of the Indian-language set 91.3 -> 89.3 % of words (51 blocks, at the edge of chance; the largest is one block set as a table), old scanned math (7 tests won, 11 lost), receipt dates 85 -> 80 % (3 won, 7 lost, single letters such as 06/O1/2018, now corrected
by a rule). Punjabi words are 0.65 points over the limit on one training check, but 75.3 -> 77.2 % on real blocks. Same size and speed.

**Decided on 28 December: v18 is the recognizer in use** (`models/best.binn` points to `rec_retnet_13lang_d384_v18.binn`). Only local, not in a release yet.

**Reading confidence, now measured** (`eval/confidence.py`: 4,000 lines of eight validation sets, curve fitted on one half and checked on the other). Mean distance between the confidence and the share of characters that are right: 4.5 points with v16 and 2.7 with v18
as they are, 0.6 with the curve for v18. The JSON output uses that curve, so `confidence`, `cell_confidence` and `conf` are now the share of characters expected to be right. Per kind of print the distance is 0.7 to 3.2 points, largest for handwriting. The limits inside the parser
still use the confidence as it comes from the network. The curve belongs to v18 and has to be measured again with every new recognizer.

**Next round, running on the laptop** (800,000 lines, from v18): lines of 566 real receipts of the SROIE training part (`research/prepare_receipts.py`; its transcripts are all in capitals, the true case is the spelling the recognizer finds most likely), drawn till-printer lines, and lines
rich in joined letters of Indian scripts (`prepare_indic_lines.py --joined`), because most errors in Odia and Sanskrit are joined letters. The limits for every language are now those of v18.

## 28. Table grids without training (28 December)

On the tuning half of ParseBench-2, pages with at least 98 % of the words right still lost 18 points of the table score. The shared causes, and what was done:

- **Headings left above the table** (149 pages): `add_headings` takes them in, over several lines, with groups spread over their columns by the line drawn under them or by equal parts. A single phrase over many columns is a title and stays outside.
- **Tables cut from top to bottom:** `join_beside` joins two parts whose rows line up when the right one has no row names; it also takes in row names on the left of a table of numbers.
- **Two numbers in one cell** in most rows become two columns (`part_number_pairs`); "24 211" and codes such as "01 15" stay whole.
- **Second heading rows** above columns of numbers are marked as headings (`mark_heading_rows`), and "$100" over 10 %, 20 %, 30 % spans the three (`spread_groups`).

| | before | after |
|---|---:|---:|
| ParseBench-2 tables, tuning half | 66.38 | 67.52 |
| same, untouched half | 64.16 | 64.94 |
| olmOCR tables, dev | 78.7 | 79.2 |
| olmOCR dev, all tests | | 5 won, 0 lost |

Before means recognizer v18 with the old rules. On the untouched half 43 pages are better and 16 worse.

**Formulas, found on the comparison page:** drawn arrows of exact sequences and diagrams are read (`0 \to M \to N \to P \to 0`), a tilde over an equals sign from another font is `\cong`, a word with a superscript right above a subscript is one formula instead of a broken line, and the sign at the end of a proof stays in the text.

Large signs such as a sum hang from a point that may lie in a word of the line above; the word was cut there ("comu ltiplication"). 63 such words on 38 of the development pages from arXiv are whole again; no test changes.

**Open:** tables with one label for several rows of staggered text, forms with cells of running text, several small tables in one frame, tables of two text columns (term and definition), and pictures of tables, which are a matter of reading.

## 29. Plain text of ParseBench-2, and unreadable pages (28 December)

Every wrong, lost or invented number costs a flat 10 points on a page, so small shared slips matter. On the tuning half digital pages lost as much (17.2 points) as scans without a text layer (17.9). Fixed:

- **Large paper was rendered too coarsely:** Legal and A3 pages were read at 115 to 135 dpi, a limit meant for posters. Several pages went from 0 to between 0.4 and 0.8.
- **A text layer without letters** counted as 100 % English and was trusted; now the page is read from its image (0 to 0.87).
- **Letter pairs and accented letters whose code table is wrong** (`f_t` shown as "!", `Ccaron` as "#") take the name of the glyph.
- "15th" with raised letters stays one word, a hyphen at the end of a line stays in a web address, and look-alike letters for apostrophes and quotation marks are replaced.

| | before | after |
|---|---:|---:|
| ParseBench-2 text, tuning half | 64.30 | 65.2 |
| same, untouched half | 61.76 | 62.3 |

Tried without gain: other resolutions than 200 dpi, and replacing the text layer of scans more often (both readings know about equally many words).

**Unreadable text:** on a page where less than 70 % of the characters are expected to be right and hardly any line is read surely, Markdown and LaTeX show *[illegible]* instead of noise (`hide_illegible`). JSON keeps every line with its confidence. 30 of 67 old scans of the olmOCR development half get the note; no test changes. Receipts are as before, Indian-language blocks
64.71 -> 64.69 % of words (3 blocks). One of 40 badly lit photos, a newspaper of which a third of the words were right, is hidden as well.

olmOCR tables: 2 tests won and 3 lost on one page.

## 30. Recognizer v19 (28 December)

The round described at the end of section 27 is finished (800,000 lines from v18, on the laptop). Its best checkpoint (step 24,000) and its last one were compared with v18, all with the same parser:

| | v18 | v19 (best) | last |
|---|---:|---:|---:|
| olmOCR dev, seven categories without arXiv | 70.9 | 71.4 | 71.2 |
| of which old scans | 27.8 | 29.8 | 28.4 |
| of which old scanned math | 39.3 | 40.2 | 41.0 |
| of which tables | 79.0 | 80.7 | 80.6 |
| of which long tiny text | 85.0 | 84.3 | 84.3 |
| receipts, words found | 79.4 % | 89.4 % | 89.4 % |
| receipts, right date / total | 84 / 89 % | 90 / 94 % | 90 / 94 % |
| tables in pictures (ParseBench-2, 78 pages) | 31.6 | 34.7 | 34.3 |
| Mozhi, characters, six languages | 98.20 % | 98.37 % | 98.42 % |
| Indian-language blocks, words | 64.7 % | 65.2 % | 65.4 % |

Phone photos are unchanged. Losses: long tiny text (2 of 306 tests), Malayalam blocks 67.6 -> 65.6 % and Punjabi 77.2 -> 75.6 % of words (51 blocks each), although single Malayalam words improve.

The receipts of this test come from the test part of the collection whose training part was used, so the gain on receipts from elsewhere may be smaller.

**The best checkpoint is the recognizer in use** (`rec_retnet_13lang_d384_v19.binn`, same size). The confidence curve was measured again: 2.6 points from the truth as it comes, 0.6 with the curve.

## 31. Release 0.3.0 (28 December)

- **Gate passed** with `--allow-slower`, on the user's decision: speed is left for later work on the 1-bit kernels. olmOCR 69.4 -> 70.3, ParseBench-2 67.5 -> 70.7, Mozhi 97.5 -> 98.4 %, models 4.98 MB (limit 5).
- **Untouched half of ParseBench-2:** tables 53.1 -> 60.6, charts 47.5 -> 56.3, text 61.7 -> 62.8. **Held-out olmOCR:** 69.5 -> 70.2; tables +3.5 and tiny text +4.4, but old scans 15.5 -> 13.8 (3 tests) and multi-column 68.2 -> 67.4 (3 tests).
- **281 unused receipts:** 86.8 % of the words. They exposed a memory fault: the black ground beside a pale receipt counted as a letter and the page grew to gigabytes (fixed, with a test).
- **Speed, side by side:** old scans 703 -> 1093 ms, table pages 49 -> 73, scanned maths 923 -> 988. Of a scan's time, the check for mirrored pages and the search for handwriting take 200 to 400 ms; on digital table pages the table model takes 5 to 14 ms. Running the check for turned pages on all cores brings such a page from 2.0 to 1.3 s with the same output; not in this release, because every change of the program asks for the full tests again.
- **Read by hand (8 random pages):** letters of slanted watermarks between the lines (2 pages, older than this release), a legible letter by hand shown as *[illegible]*, a slide whose bullets run into the table beside them.

## 32. Table grids after the release (28 December, not released)

Counted again with 0.3.0: 129 of 893 tuning pages score below 0.1. The table score starts at 1 and loses 0.10 for every wrong row or column, so ten of them make zero.

- **A rule of our own cut tables:** `part_tables` looks for a heading that comes again further down, and took rows of values with the same first names for one. Such a row must now consist of names.
- **`join_below`:** pieces of one width close below each other, whose columns line up, are one table; a line between them is the name of a section. Not when the lower piece has a heading of its own.
- **Scans use the same rules now:** joining and headings were only applied to digital pages.
- **First row or heading:** numbers where numbers stand below, and nowhere a name above numbers, make it a row like the others, so the search for the heading above goes on. A single name close above a column counts as well.

| ParseBench-2 tables | 0.3.0 | now |
|---|---:|---:|
| tuning half | 67.80 | 68.64 |
| untouched half | 65.23 | 65.45 |
| olmOCR development tables | 80.7 | 81.1 (2 won, 0 lost) |

**The pages near zero hardly change** (129 -> 128, untouched half 158 -> 156): most of them have several faults at once. On 33 of the 129 fewer than 80 % of the words are right, which is a matter of reading. Among the others are tables side by side, one label for several rows, and forms.

**Would a network that finds the tables help?** Tested with perfect regions: on 601 of the 893 tuning pages the true region follows from the words of the expected table, and the parser was given exactly these (no heading or joining rules). The table score goes from 68.64 to 71.34 (179 pages better, 80 worse), pages below 0.1 on the 601 pages from 47 to 38.
So a perfect finder is worth 2.7 points of the table score on two thirds of the pages, less than half a point of ParseBench-2 overall, and a real one less. Most pages near zero stay there. Not worth 0.3 to 0.5 MB and the time per page now.

## 33. BiTorch's C library against our kernels (28 December)

`libbitorch_c` 1.2.0 (BiTorch commit fab18d9) reads our weight layout as it is. Its GOPS count multiplications and additions, twice our GMAC. All its matrix kernels give the same integers as ours.

| GMAC/s, one thread, seven of our layer shapes | ours | BiTorch |
|---|---:|---:|
| W1A8, byte weights (used on pages) | 45 to 112 | 57 to 124 (4 to 27 % faster) |
| W1A8, table lookup (used for single positions) | 56 to 109 | 14 to 92 |
| W1A1 (not used by the shipped models) | 135 to 228 | 144 to 190 |

On 30 scanned pages in the parser: 37.7 s with ours, 37.6 s with BiTorch's matrix kernels, output identical. With its steps around them as well (range, 8-bit values, patches) 37.6 s, but 17 of 30 pages change, because some values are rounded differently; its patch step takes 1.5 times as long.

The W1A8 kernel is about 38 % of the processor time of a page. With eight threads each one reaches only 29 GMAC/s on pages instead of about 105 alone. A faster kernel hardly shows; fewer readings (checks for mirrored pages and handwriting) and better use of the four cores would. The laptop was not quiet during the test.

## 34. Speed after release 0.3.0 (29 December)

Measured page by page, all builds running side by side and taking turns in changing order. Other ways to measure misled by up to 20 % on the laptop: under load it is held at 2 to 2.5 GHz by its power limit, and whichever build ran on the cooler processor won.

| Mean ms per page | 0.3.0 | now | processor time |
|---|---:|---:|---:|
| old scans | 1456 | 1199 | -22 % |
| scanned maths | 1031 | 912 | -17 % |
| long tiny text | 1146 | 989 | -21 % |
| table pages | 286 | 232 | -6 % |
| arXiv | 174 | 168 | -7 % |

- **Lookup kernel for layers with 384 and more outputs:** the 16 sums of every four inputs come from two multiplications with 0/1 masks, two positions share the unpacking of the weights, and the ending is vector code. In total 382 GMAC/s against 301 for the byte kernel (384 to 1152, eight threads); same integers.
- **Dry run before table cells are read:** on 35 sampled pages 986 of 1059 cell readings were on pages where no table came out. The builder now runs first with the words of the lines dealt out to the cells, and with a number in every cell; without a table in either the cells are not read. Small pictures that are one table, and pages with up to 40 unread cells, are always read: without that two of 361 receipts lost their table. The dry run takes 14 ms for 30 pages.
- **Smaller:** readings of the script check are kept, turned pages are checked on all cores, the page picture is not rendered again for formulas, OpenJPEG decodes on several cores.

**Output compared on 6,231 pages** of all test sets and 918 Indian-language blocks: identical but for three pages, two with figures and one badly lit photo, where noise is no longer set as a table (the photo is noise either way).

**Tried without gain:** fewer threads, half-byte lookup tables, 1-bit weights unpacked on the fly, rendering the first page before its text layer is read, rendering colours beside the grey page, keeping freed memory. Exact repeats are only 3 % of all readings.

**Where the time goes now:** about a tenth is `pdftoppm`, mostly for JPEG 2000 pictures; the rest is reading lines.

## 35. Notes in the margin of scans (29 December, not released)

Law reports print the names of the parties, the judge and the letters A to H beside the text. On more than half of the scanned pages these ended up between the lines of a sentence or were read as one line with it. The old check for margin notes switched itself off as soon as one such joined line made the page look wider.

- **Edges of the text** (`src/vision/margin_notes.cpp`): the straight line that most long rows share on either side; it may lean. Rows cut into pieces are put together first, a quotation that is set in does not count as the edge, and a gap at the same place in half of the rows means columns, which are left alone.
- **Before reading**, lines that reach across the edge are cut at the gap next to it. Notes stay out of tables and formulas and follow at the end of the page, in the JSON with the role `margin`.
- **After reading**, pieces of one line are joined again on pages with one justified column.
- Citations such as "(2) [1917] 2 K.B. 433." are no longer read as formulas.

**Result:** 428 scanned pages from 1950 to 2015: pages with something in the wrong place went from 213 to 33 (what is left is mostly stray marks and pages with quotations that the measure miscounts), blocks of text from 8,011 to 3,589, no words lost. olmOCR dev: all groups unchanged, tables as before.

**Tried without gain:** filling in lost footnote numbers, "()" for "(1)", from their neighbours is right only half of the time. They need a second look at the picture.
