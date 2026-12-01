# BiNN-OCR: project plan

Status: draft for review, 2026-11-25. No code exists yet.
Sizes, speeds and durations marked (est.) are estimates until a gate measures them.

## 1. Goal

A CPU-only document parser in C++ that turns papers and books (PDF or page images, English and
Indian scripts) into compilable LaTeX, with text in true reading order. Its models are 1-bit.

In scope for v1:
- Printed papers and books, born-digital or scanned.
- English, Hindi, Marathi, Sanskrit, Bengali, Assamese, Gujarati, Punjabi (Gurmukhi), Odia, Tamil,
  Telugu, Kannada and Malayalam.
- Paragraphs, headings, lists, footnotes, captions, tables, equations, figures (as crops).

Also in scope, delivered after the v1 core (see M9 to M11): charts to data, forms to key-value pairs,
and our own PDF reader.

Out of scope: handwriting (including handwritten form entries), scene text, Urdu, office formats.

### Success criteria

| # | criterion | target |
|---|---|---|
| S1 | Indic printed text, character error rate (CER) | Lower than LiteParse + ocria-nano on every v1 script, on our frozen test set |
| S2 | Reading order on multi-column pages and books | Beat LiteParse on olmOCR-bench `multi_column` and on our flow-link F1 |
| S3 | Math | Non-zero on scanned math, where ocria-nano recovers nothing |
| S4 | LaTeX | At least 99% of output files compile without manual edits |
| S5 | Size | Models at most 10 MB; CLI without PDFium at most 3 MB more |
| S6 | Speed | At most 426 ms per page on one core, measured beside LiteParse on the same machine |
| S7 | Overall | ParseBench-2 and olmOCR-bench reported in full, including categories we lose |
| S8 | Charts | Beat 3.1 (ocria-nano) on ParseBench-2 Charts |
| S9 | Forms | Beat 70.2 (Indra, best local CPU) on ParseBench-2 Forms; stretch goal |

S1 to S3 decide whether we "beat LiteParse". S7 is a reporting commitment, not a promised win.

## 2. Competitor: LiteParse

There are two LiteParse configurations, and they are very different opponents.

| | ParseBench-2 | olmOCR-bench | pages/s, 16 vCPU |
|---|---|---|---|
| default (PDFium, heuristics, Tesseract) | 48.7 | 45.7 | 14.2 |
| with ocria-nano (8.1M parameters, opt-in) | 59.2 | 60.9 | 27.8 |

Source: the OCRia-nano-1 technical report (November 2026), vendor-run. Reproduce before relying on it.

Facts from that report which shape this plan:
- **The PDF text layer alone scores 46.3.** Matching LiteParse on PDFs requires reading the text layer.
- **Layout matters more than OCR.** LayoutNet adds 8.1 points; replacing their OCR with a 9x larger
  one adds 0.9.
- **Detector and layout model are not capacity-bound.** More parameters gave nothing.
- **The recognizer is capacity-bound.** Growing it from 0.76M to 9.56M parameters cut HierText CER from
  0.162 to 0.116, but cost 7x more CPU per line (2.9 to 21.6 ms). They shipped the small one.
- **Indic is weak in training data.** Their agreement filter dropped 53% of world-script lines, and most
  Indic scripts rely mainly on synthetic pages. One 0.97M "world" recognizer covers about 17 scripts.
- **No scanned math, no LaTeX, no chart model.** Charts score 3.1.
- **Footprint:** 30 MB of models in a 59.9 MB Linux install.

### Where we win, and where we do not

| area | view |
|---|---|
| Indic text | Best chance: dedicated capacity and real data |
| Scanned math, LaTeX | Open field |
| Cross-column and cross-page continuity, books | Good chance; explicit target |
| Size | Near certain |
| Tables (59.5) and layout grounding (72.4) | Hard; they have an 87-point teacher and a private corpus |
| English born-digital text | Parity at best; both read the same text layer |
| Charts | Good chance on vector charts; local CPU parsers score about 3 |
| Forms | Hard; local CPU parsers already score about 70 |

### Central hypothesis

Binary weights let us afford the recognizer capacity that they could not. A 10M-parameter recognizer is
1.25 MB at 1 bit. This only helps if binary kernels also make it fast enough, so Gate G0 tests speed
before any large training run.

## 3. System design

```
PDF / image
  -> input: PDFium text layer, or page image (deskew, dewarp, split two-page spreads)
  -> page network (1-bit): text lines, region classes, flow field
  -> recognizer (1-bit CTC + language pack)      only where the text layer is missing or bad
  -> structure network: same paragraph / next block / none; table relations
  -> formula model (1-bit encoder, small decoder), table assembler
  -> document IR (tree with boxes and confidences)
  -> emitters: LaTeX (primary), JSON, Markdown (benchmarks only)
```

### 3.1 Input
- PDFium is an optional build module. Images use vendored single-file decoders.
- Per-page decision: keep the text layer, OCR it, or mix. Indic PDFs often use legacy non-Unicode fonts
  (for example Kruti Dev), whose text layer is wrong although it looks valid. Compare a sample of lines
  against OCR and discard the layer on disagreement. This is a distinctive Indic feature.
- Books: spread splitting, page curvature, show-through, warped lines.

### 3.2 Page network
- Input about 1600 px on the long side, grayscale. BiUNet-style, with Bi-Real shortcuts and no depthwise
  convolutions.
- Heads: line probability (DB), region class, and flow vector to the next line.
- About 3M parameters. Larger is not justified, since theirs is not capacity-bound at 0.08M.

### 3.3 Recognizer
- 32 px line crops, grayscale, 4 px horizontal stride. Binary 2-D convolutions, then dilated 1-D
  convolutions. No LSTM. Sizes 4M and 10M are both trained; G0 speed decides which ships.
- **Phonetic head.** Predict the script per line, then one of 128 ISCII-aligned offsets shared across
  Brahmic scripts. Latin, digits, and punctuation get their own classes. Control: separate heads.
- **Visual-order labels.** Reorder Unicode to drawing order for CTC, then invert with rules. Property
  test: the round trip must be lossless on the whole corpus after NFC normalization; codepoint sequences
  the rules cannot invert are listed and excluded explicitly.
- **Language packs.** Sparse XOR mask over the shared bits, plus scales and norms. At 10M weights and
  1-2% flips, entropy coding gives about 100-180 KB each (est.). Ship only packs that improve CER.
- Mixed-script lines (Hindi with English) are normal. Script is predicted per segment, not only per line.

### 3.4 Structure network (reading order)
- Nodes are lines. Candidates: 8 nearest lines, plus all column tops and the next page's first lines.
- Output per pair: same paragraph, next block, or none. A global solve gives each line at most one
  successor and predecessor and forbids cycles.
- Features: geometry, page-network features, and recognizer features at line ends.
- Table relations (same row, column, cell) share the same encoder, as LayoutNet does.
- About 2-4M parameters, INT8 first; binarize only if the loss is negligible.
- Separate flows: main text, footnotes, captions, sidebars, page furniture. Footnotes and paragraphs may
  continue on the next page.

### 3.5 Formulas and tables
- Formula: image to LaTeX tokens. 1-bit encoder, 2-layer autoregressive decoder. About 12M parameters (est.).
- Table: relations to `tabular` with `\multirow` and `\multicolumn`.
- Fallback: below a confidence threshold, emit a cropped image and its box. Never invent content.

### 3.6 LaTeX emitter
- All output comes from the IR, so emitters are pure functions and easy to test.
- Compiles with XeLaTeX or LuaLaTeX, using `fontspec` and one open font per script.
- Semantic output: `\section`, `\footnote`, `\caption`, `\label`, lists, `tabular`, display math. The
  source's columns are not reproduced by default; text is continuous. A flag restores `twocolumn`.
- Books: `\chapter`, front matter, verse and shloka blocks, drop caps, running heads removed.
- Escaping is strict: recognized text can never become a LaTeX command. Math comes only from a token
  whitelist. This matters because documents are untrusted input.
- Optional `--check` compiles with shell escape disabled. On failure, isolate the block and replace it
  with a crop.
- Why still Markdown: ParseBench and olmOCR-bench score Markdown, so comparison needs that emitter.

### 3.7 Size budget (est.)

| part | weights | size |
|---|---|---|
| page network | 3M, 1-bit | 0.5 MB |
| recognizer + heads | 10M, 1-bit | 1.5 MB |
| structure network | 3M, INT8 | 3.0 MB |
| formula model | 12M, mostly 1-bit | 2.0 MB |
| language packs | 9 if all needed | 0.9-1.6 MB |
| chart keypoint network (M9) | 3M, 1-bit | 0.5 MB |
| **total** | | **8.4-9.1 MB** |

The total fits S5 (10 MB) with about 0.9 MB spare. If it grows, binarize the structure network first.

### 3.8 PDF data
- v1 uses PDFium for text, fonts, vector paths, images, links, form fields and the structure tree.
- All PDF access goes through one `PdfSource` interface, so the backend can be replaced.
- Our own reader (M11): objects, xref and repair, Flate, text operators, encodings and `ToUnicode`,
  vector paths, AcroForm. It does not render pages. Scanned pages work when they hold one
  decodable image (JPEG or Flate; CCITT and JBIG2 decoders are later work); anything else needs PDFium.
- It must match PDFium text on the test PDFs and survive fuzzing before it becomes the default.

### 3.9 Charts to data
- **Vector charts** (born-digital): read paths and text from the PDF. Find axes, fit tick labels to
  coordinates (linear or log), match legend colours, then read bars, lines and scatter points
  geometrically. No large model; a small classifier picks the chart type.
- **Raster charts:** a 1-bit keypoint network finds axes, ticks, bars, points and line pixels; the same
  geometry code then computes values. It covers bar, line, scatter and pie. About 3M parameters (est.).
- Output: data table, plus `pgfplots` LaTeX and JSON. Estimated values are marked as estimated.
- Low-confidence axes mean a cropped image and no numbers. A wrong number is worse than none.
- Training data: charts generated with matplotlib and pgfplots, so values are exact.

### 3.10 Forms
- **Interactive PDF forms:** read AcroForm fields directly; exact, no model. XFA is not supported.
- **Flat or scanned forms:** the structure network gets a `field -> value` link type, and the page network
  gets checkbox and radio states.
- Output: JSON key-value pairs, and a two-column LaTeX table. Missing values stay empty.

## 4. Bayesian training

Methods compared, with identical architecture, data and tuning budget, 3 seeds:
float, INT8 QAT, STE, BayesBiNN 2.0, IVON-sign.

What earlier experiments in `bayesbinn2.0` support:
- Bernoulli BayesBiNN lost to STE on language models, and beat it on ISBI segmentation (one seed).
- IVON-sign tied STE within noise on language models, and gave a better forgetting frontier on adaptation.
- Curvature-shaped noise did not beat uniform noise, so curvature is not an established explanation.
- Monte Carlo ensembles and calibration gave no reliable gain. They are not selling points.

Roles for Bayes here, each with its own test:
1. Page network: BayesBiNN 2.0 or IVON-sign against STE.
2. Language packs: CER against pack bytes, posterior-as-prior against STE with L2-SP. **Main claim.**
3. Recognizer base training: IVON-sign against STE.

Any role where STE ties or wins uses STE, and we say so.

Order for binarization (changed after M1): W1A1 first; W1A8 only as a fallback per layer, since M1 measured no
speed gain from it. Before M1 the order was the reverse. W1A8 saves memory;
W1A1 is what makes XNOR-popcount speed possible.

### 4.1 Choosing designs by autoresearch

The designs in sections 3 and 4 are starting points. An autoresearch loop (karpathy/autoresearch style,
reusing the structure of `retnet-optim`) chooses the final ones. The gates in section 8 stay as they are.

**Fixed, never edited by the loop:** data, splits, label rules, metric code, time and byte meters, and
the frozen test set, which the loop cannot read.

**Score, one per component, lower is better:**

| component | metric on the search validation set | hard limits |
|---|---|---|
| recognizer | mean CER, averaged equally over scripts | bytes; C++ latency per line |
| page network | 1 - mean of line F1, region mAP and flow accuracy | bytes; latency per page |
| structure network | 1 - link F1 | bytes; latency per page |
| formula, chart | 1 - exact-match rate | bytes; latency per crop |

Latency comes from the real C++ kernels (M1) on the i7-8550U, never from FLOP counts. In `retnet-optim`,
the winner at a fixed token budget (1.700 against 1.727) lost at equal wall clock (1.726 against 1.670) to the
memory-free variant (val bits per byte, seed 0). Limits must therefore be part of the search from the start.

**Rules**
1. One change at a time against the current best; crashes and failures stay in `results.tsv`.
2. Every architecture and every optimizer gets the same number of tuning runs.
3. Noise floor first: 5 baseline seeds. Keep a change only if its 3-seed mean gain exceeds 2 standard
   errors of the difference.
4. Short runs screen, long runs decide: 1x budget for all, 4x for the top quarter, full for the top 2.
   Check rank correlation between short and full budget on 8 configurations before trusting screening.
5. After combining winners, remove each again and keep only those still needed.
6. Final choice is confirmed on new seeds, then once on the frozen test set. A test result that disagrees
   is reported, not searched again.

**Search space (recognizer first):** width, depth, stride; kernel and dilation; shortcut type; which
layers stay INT8; W1A8 or W1A1 per layer; training method and its noise, temperature and learning rates;
phonetic or separate head; visual or Unicode order; distillation weight; augmentation strength.

**Architecture candidates (sequence mixers).** None is favoured in advance.

| candidate | recognizer | structure network | formula decoder | note |
|---|---|---|---|---|
| dilated convolution | baseline | - | - | binarizes easily |
| Transformer (attention) | yes | baseline | baseline | attention maps and softmax stay INT8 or higher |
| linear attention | yes | yes | yes | no softmax; cheaper kernel |
| RetNet | yes, two directions | - | yes | decay and state stay INT8 or higher |
| BDH (arXiv 2509.26507) | yes, two directions | yes, no position decay | yes | see below |
| script-routed mixture of experts | yes | - | - | one expert runs per line: bytes grow, compute does not |
| bidirectional state-space model | yes | - | yes | include only if a sequential kernel meets the latency limit |

BDH is the most interesting match to binary weights, as a hypothesis. Its activations are positive and
reported about 5% non-zero, so a layer can add only the 1-bit weight columns that fire, instead of a full
popcount. It also shares weights across layers, which saves bytes. Open questions: whether sparsity
survives binarization and small scale; whether irregular access beats dense AVX2 popcount, which is hard
at 5%; and how to make it non-causal for CTC. A G0 microbenchmark of the sparse kernel decides whether it
enters the search.

**Optimizer candidates**

| group | candidates |
|---|---|
| binary weights, latent | Adam + STE, AdamW + STE, SGD momentum + STE, Muon + STE, Lion + STE |
| binary weights, direct flips | Bop (arXiv 1906.02107), second-order Bop (arXiv 2104.05124) |
| binary weights, Bayesian | BayesBiNN 2.0, IVON-sign |
| real weights (scales, norms, heads, INT8 layers) | AdamW (baseline), Muon on matrices, schedule-free AdamW |

Muon uses the latent matrix only where it is 2-D after flattening a convolution; scales, norms and
one-dimensional weights stay on AdamW. Weight decay on latents is tuned per optimizer: with a sign
forward pass it changes only how easily bits flip.

**Order, to avoid a full cross product**
1. Tune Adam + STE per architecture (equal learning-rate trials); rank architectures under the limits.
2. On the top 2 architectures, compare all optimizers with equal trials each.
3. Cross the top 2 architectures with the top 3 optimizers, 3 seeds, full budget.
4. Interaction check: run the best Bayesian optimizer and Muon on the third-ranked architecture too, so an
   architecture that only suits a different optimizer is not lost.

**Not searched:** gates, competitor settings, LaTeX rules, security behaviour.

**Budget (est.):** at most 150 screening runs for the recognizer and 100 for each other large component. The 940MX takes small proxies; Colab
T4 takes full runs. Measure seconds per run in M3 and cut the search space to fit.

## 5. C++ engine

- C++20, CMake, GCC and Clang. No exceptions across the public API. No runtime dependencies in the core;
  PDFium optional.
- Public interfaces: CLI `binnocr`, C ABI, then Python binding and WASM later.
- Kernels: scalar reference, AVX2, NEON; runtime dispatch. Each SIMD kernel must match scalar exactly
  for integer paths.
- Kernel families: W1A8 convolution, W1A1 XNOR-popcount convolution, INT8 convolution and linear, norms,
  pooling, CTC decode.
- Model file: single flat little-endian file, memory-mapped, versioned, checksummed, bounds-checked.
- Text: own UTF-8, NFC for our scripts, visual-order reordering. No ICU.
- Training stays in Python, reusing PyTorch and `bayesbinn2`. Nothing Python ships. Exported logits must
  match the PyTorch model within tolerance on a fixed test set.
- Quality: unit and golden tests, ASan and UBSan in CI, libFuzzer on every parser of untrusted bytes
  (images, model files, PDF glue).

### Repository layout

```
include/binnocr/    public headers
src/core/           tensors, kernels, model file
src/input/          images, PDFium, dewarp
src/vision/         page network, recognizer
src/structure/      linker, tables, formulas
src/text/           Unicode, reordering, language packs
src/emit/           LaTeX, JSON, Markdown
tools/              CLI, benchmarks, data generator
train/              Python training and export
eval/               metrics and competitor runners
tests/  fuzz/  docs/
```

## 6. Data

| data | use | note |
|---|---|---|
| LaTeX recompiled from arXiv sources | flow, regions, formulas, tables | exact labels; same text rendered in 1, 2 and 3 columns; keep per-paper licenses |
| Synthetic Indic pages, XeLaTeX and HTML | all models | correct shaping; many fonts; scanner and camera noise |
| Mozhi | printed Indic recognition, 13 languages | no license found; ask CVIT before releasing trained weights |
| IndicDLP | region classes | gated, about 120k pages; reading-order labels not confirmed |
| Public-domain Indic books | real test and fine-tuning | human-checked transcription |

- Every source gets a recorded license. Do not train on competitor outputs unless their terms allow it.
- Split by document and by font, never by line. Test fonts are unseen in training.
- **Frozen test set**, built before training: at least 200 lines per script and 300 pages (papers and
  books, born-digital and scanned), with human-checked text and flow links.
- Local disk has 19 GB free. Training data must be generated in shards, or stored elsewhere.

## 7. Evaluation

- Text: CER and WER after NFC; also exact-line accuracy and grapheme-cluster error for Indic.
- Reading order: link F1, normalized edit distance, paragraph-join F1, cross-page F1.
- Layout: mAP. Tables: TEDS. Formulas: compile rate and rendered-image match.
- LaTeX: compile rate; text recovered from the recompiled PDF against ground truth.
- Public: olmOCR-bench, ParseBench-2, OmniDocBench.
- Baselines: LiteParse default, LiteParse + ocria-nano, PP-OCR (v6 English, v5 Indic), Tesseract, XY-cut.
- Speed on this i7-8550U, one thread, warm and cold. Memory and install size reported.
- Report 95% bootstrap intervals over documents, not lines.

## 8. Milestones and gates

Durations are estimates for one person part-time. A failed gate changes the plan; it is not skipped.

| stage | work | exit gate | est. |
|---|---|---|---|
| **M0** Baselines | frozen test set; run LiteParse (both modes), PP-OCR, Tesseract | Baselines measured by us. If ocria-nano is already under 2% CER on all v1 scripts, rethink S1 | 2 wk |
| **M1 / G0** Kernels | C++ skeleton; W1A8, W1A1, INT8 kernels; random weights | Binary 10M recognizer at most the latency of an INT8 2.5M one. If not, use a smaller model and drop the capacity hypothesis | 2 wk |
| **M2 / G1** Reading order | ground-truth lines; XY-cut against linker | Linker clearly beats XY-cut on hard pages (interval excludes zero). Otherwise ship XY-cut | 2 wk |
| **M3 / G2** Recognizer | Hindi + English; autoresearch over architectures and optimizers, against float and INT8 | Best binary within 1 CER point of float, and better than INT8 at equal bytes and equal latency. Otherwise INT8 recognizer | 4 wk |
| **M4 / G3** Scripts and packs | all v1 scripts; phonetic head; XOR packs | Shared head loses at most 0.3 CER points; Bayes packs beat STE packs. Otherwise STE packs | 4 wk |
| **M5 / G4** Page network | lines, regions, flow on real pages | Line F1 at least matches PP-OCRv6 tiny on our pages | 3 wk |
| **M6** IR and LaTeX | emitters, escaping, compile check | S4 on synthetic and real pages | 3 wk |
| **M7** Tables and formulas | relations, formula model | Formula compile rate at least 98%; scanned math above zero on olmOCR-bench | 5 wk |
| **M8** Books | spreads, dewarp, cross-page flow, legacy fonts | S2 | 3 wk |
| **M9** Charts | vector first, then raster | S8; vector values within 2% of axis range | 5 wk |
| **M10** Forms | AcroForm, then flat forms | AcroForm exact; flat-form field F1 reported against LiteParse | 4 wk |
| **M11** PDF reader | own C++ reader behind `PdfSource` | Text equals PDFium on at least 99% of test pages; clean fuzzing. Otherwise keep PDFium | 6 wk |
| **M12** Release | full benchmark, fuzzing, packaging, write-up | S1 to S9 reported | 3 wk |

M1, M2 and M3 are the cheap tests of the three risky ideas, so they come first. M6 can overlap M4 and M5.

## 9. Risks

| risk | response |
|---|---|
| W1A1 costs too much accuracy on thin Indic strokes | Keep W1A8; mix precisions per layer |
| Binary is not faster than INT8 on this CPU | G0 catches it in week 4 |
| Bayes adds nothing | Ship STE; the product does not depend on it |
| Tables remain far behind ocria-nano | State it; do not claim an overall win |
| Too little real Indic ground truth | Budget human checking; public-domain books |
| Data licenses block release | License register from day one; synthetic-only fallback |
| No suitable GPU (940MX, 4 GB) | Colab T4 for training; local smoke tests only |
| Search overfits the validation set | Separate search and test sets; new-seed confirmation; one look at the test set |
| Scope too wide | M0 to M6 alone are a usable parser: text, order, and LaTeX, with tables and math as crops |

## 10. Decisions needed

1. **Training language.** Proposed: Python for training, C++ for everything that ships. Pure C++ training
   with libtorch would mean rewriting `bayesbinn2`.
2. **PDFium.** Proposed: v1 backend, optional at build time, replaced by our reader if M11 passes.
   Without any PDF reader, beating LiteParse on born-digital PDFs is unrealistic.
3. **License of this project.** Proposed: Apache-2.0 for code; weights decided after the data review.
4. **Name.** "BiNN-OCR" undersells a parser. Not urgent.
