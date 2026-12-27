# BiNN-OCR

**A small (`3.85 MB`, three 1-bit models) document parser in pure C++20 for the CPU: text in 13 languages, tables, charts and LaTeX math.**

No Python at run time and no GPU. It scores above OCRia-nano-1 (`30 MB`) on both olmOCR-bench (`69.4` against `59.0`) and ParseBench-2 (`67.5` against `59.2`), and above **Tesseract 5** (`~150 MB` for the Indic languages) on words from real Indian books (`97.5%` against `93.2%`).

<p align="center">
  <img src="docs/size_vs_accuracy.png" alt="BiNN-OCR Size vs Accuracy" width="88%"/>
</p>

---

## Highlights

- **3.85 MB in three 1-bit models** (plus a `332 KB` English word list):
  - **`Rec-RetNet` (`1,494 KB`)**: CNN + RetNet recognizer for **13 languages** (English, Hindi, Marathi, Sanskrit, Bengali, Assamese, Gujarati, Punjabi, Odia, Tamil, Telugu, Kannada, Malayalam), with European Latin letters, signs, and some cursive handwriting.
  - **`PageNet-Multi v4` (`186 KB`)**: U-Net with **8 layout heads**, trained on synthetic pages and `4,700` real `DocLayNet-v1.2` pages.
  - **`BiMathNet v7` (`2.17 MB`)**: CNN + 6-layer Transformer that turns formula images into LaTeX.
- **Tables and charts without a network** ([`rule_table.cpp`](src/structure/rule_table.cpp), [`chart_read.cpp`](src/structure/chart_read.cpp)): tables from ruling lines and alignment; bar and line charts become tables, with the scale read from the axis labels.
- **Text layers are checked**: a layer that contradicts the page (wrong character tables, somebody else's poor OCR) is replaced by our own reading.
- **Exact born-digital math without a network** ([`src/input/glyph_math.cpp`](src/input/glyph_math.cpp)): LaTeX rebuilt from glyph names, baselines and fraction bars, about `0.05 s` per page.
- **Pure C++20 + AVX2 Inference Engine**: Custom 1-bit packed weight kernels, multi-threaded page/line parallelism, zero Python/PyTorch/ONNX runtime dependencies in production.
- **Live Web UI**: Built-in HTTP server (`binnocr-server`) with drag-and-drop PDF/PNG/JPEG upload, live **KaTeX** math rendering, and Markdown / LaTeX (`.tex`) / JSON export.

---

## Architecture

<p align="center">
  <img src="docs/architecture.png" alt="BiNN-OCR System Architecture" width="96%"/>
</p>

```mermaid
flowchart LR
    A["Input PDF / Photo"] --> B{"Born-Digital\nText Layer?"}
    B -- "Yes (Clean CMap)" --> C["pdf_bbox Fast Path\nUnicode→LaTeX + Sub/Sup"]
    B -- "No / Scanned / Broken PUA" --> D["PageNet-Multi v4 (186 KB)\n8-Head 1-Bit Layout U-Net"]
    C --> E["Display Math Groups"]
    E --> F["BiMathNet v7 (2.17 MB)\n1-Bit 2D CNN + 6L Transformer"]
    D --> G["Rec-RetNet (1,494 KB)\n13-Lang 1-Bit CTC + Lexicon"]
    D --> F
    C --> H["Structure & Emitters\nMulti-Col Order • Table Grid • De-Hyphen"]
    G --> H
    F --> H
    H --> I["Markdown (KaTeX) / LaTeX / JSON"]
```

---

## Verified Public Benchmarks & Methodology Notes

The rules were tuned on a development split of olmOCR-bench and on one half of the ParseBench-2 pages. The other parts only served to confirm the result.

<p align="center">
  <img src="docs/benchmark_comparison.png" alt="BiNN-OCR Verified Public Benchmarks" width="98%"/>
</p>

### 1. `Mozhi`: words from real Indian books, official test split, 400 words per script

| Script | BiNN-OCR (`1,494 KB`) | Tesseract 5 (`~150 MB`) | Google Vision (cloud) |
| :--- | :---: | :---: | :---: |
| Telugu | **`97.6%`** | `95.4%` | `98.9%` |
| Kannada | **`97.1%`** | `88.7%` | `97.5%` |
| Bengali | **`95.6%`** | `91.3%` | `96.2%` |
| Hindi | **`96.3%`** | `95.0%` | `97.3%` |
| Tamil | **`99.4%`** | `91.6%` | `98.3%` |
| Malayalam | **`98.9%`** | `97.3%` | `99.5%` |
| **Mean** | **`97.5%`** | `93.2%` | `98.0%` |

The recognizer was trained on the official `train` split of all 11 Mozhi languages; the `test` split was never opened for training.

### 2. `allenai/olmOCR-bench`: full suite, all `1,403` PDFs / `8,413` tests

| Category | Tests | BiNN-OCR (`3.85 MB`) | OCRia-nano-1 (`30 MB`) | Previous release |
| :--- | :---: | :---: | :---: | :---: |
| `arxiv_math` | `2,927` | **`76.8`** | `53.6` | `76.7` |
| `headers_footers` | `760` | **`91.8`** | `88.8` | `92.0` |
| `long_tiny_text` | `442` | **`79.0`** | `65.4` | `65.6` |
| `multi_column` | `884` | **`71.5`** | `69.8` | `68.2` |
| `old_scans` | `526` | `22.2` | **`24.3`** | `14.3` |
| `old_scans_math` | `458` | **`40.2`** | `0.0` | `11.8` |
| `tables` | `1,022` | **`73.7`** | `70.8` | `62.7` |
| `baseline` | `1,394` | **`99.7`** | `98.9` | `99.3` |
| **Overall (8-category mean)** | `8,413` | **`69.4`** | `59.0` | `61.3` |

Scored with [`eval/official/score.py`](eval/official/score.py), a reimplementation of the official rules (KaTeX rendering, fuzzy matching, HTML tables with spans, `baseline` category). The official scorer (`olmocr 0.4.27`) gives this release `69.5` ([`eval/olmocr_official_scorer.json`](eval/olmocr_official_scorer.json)). For OCRia-nano-1 our scorer gives `59.0`, against `60.9` in its technical report. Per-test results: [`eval/olmocr_official_full.json`](eval/olmocr_official_full.json).

**How sure is the lead?** The paired bootstrap 95% interval for the `10.4`-point difference is `[8.3, 12.6]`.

**Held-out check.** On the PDFs that were never used for tuning, BiNN scores `69.5` (previous release: `62.8`) and OCRia-nano-1 `65.9`. That split has no `old_scans_math` PDFs, the category OCRia cannot do.

**Correction.** Earlier versions of this README reported `40.6` vs `17.5` in favour of BiNN. That comparison was wrong: OCRia was run in plain-text instead of Markdown mode, and the scorer used string matching for math. Under the rules above the old pipeline scored `46.7` and OCRia `59.0`.

### 3. `llamaindex/ParseBench-2`: full suite, official scorer

All 13 subsets (`4,317` cases), scored by the unmodified `parse-bench 2.3.0` package through [`eval/parsebench_provider.py`](eval/parsebench_provider.py). The other systems are the published numbers from the [OCRia-nano-1 report](https://arxiv.org/abs/2611.38018), not our runs.

The leaderboard entry on [Hugging Face](https://huggingface.co/starkprateek1/BiNN-OCR) is `67.6`: the same pages, scored again with dataset v2.19 and `parse-bench 2.4.0`, which changed the references of the forms.

| Dimension | BiNN-OCR | LiteParse + OCRia-nano-1 | Indra 1.1.2 | LiteParse (Tesseract) |
| :--- | :---: | :---: | :---: | :---: |
| Text | `62.9` | **`68.5`** | `68.4` | `58.8` |
| Formatting | **`83.4`** | `82.2` | `76.1` | `78.0` |
| Tables | **`60.1`** | `59.5` | `47.6` | `36.2` |
| Charts | **`52.6`** | `3.1` | `3.1` | `1.2` |
| Layout | `72.3` | **`72.4`** | `65.2` | `49.4` |
| Forms | **`73.5`** | `69.8` | `70.2` | `68.5` |
| **Overall** | **`67.5`** | `59.2` | `55.1` | `48.7` |

The lead comes mostly from charts, which the other systems hardly read. Without charts the mean of the other five parts is `70.5` for BiNN and `70.5` for LiteParse + OCRia-nano-1. Chart rules were tuned on half of the pages: `56.9` there, `47.5` on the other half.

### 4. Mozhi against OCRia-nano-1

Real Mozhi word images pasted as text lines on white pages, identical input for both systems ([`eval/bench_mozhi_pages.py`](eval/bench_mozhi_pages.py), 400 words per script, character accuracy without spaces):

| | Hindi | Bengali | Tamil | Kannada | Telugu | Malayalam | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BiNN-OCR | **`96.4`** | **`97.9`** | `96.5` | **`93.4`** | **`94.8`** | **`90.7`** | **`95.0`** |
| OCRia-nano-1 | `87.9` | `88.9` | **`96.8`** | `65.1` | `78.8` | `84.5` | `83.7` |

### 5. New scanned-math hold-out

`159` formulas on 30 pages of six books that are not in olmOCR-bench ([`eval/heldout_math`](eval/heldout_math)): BiNN `45.3%` (previous release `10.1%`), OCRia-nano-1 `0.6%`.

### Speed

Median milliseconds per page through the server on a 4-core i7-8550U, development-split pages, one at a time:

| | Old scans | Scanned math | Tiny text | arXiv pages | Table pages |
| :--- | :---: | :---: | :---: | :---: | :---: |
| This release | `873` | `981` | `859` | `32` | `48` |
| Previous release | `904` | `788` | `837` | `54` | `45` |

Both were measured side by side on the same day. Pages with pictures or drawn charts take longer than before, up to about a second, because those are now read.

---

## Quick Start

### Prerequisites
- C++20 compiler (`g++ >= 11` or `clang++ >= 14`) & CMake (`>= 3.20`)
- `libpng` and, for JPEG pages, `libjpeg`
- `poppler-utils` (`pdftotext`, `pdftoppm`) for PDF ingestion
- `libpoppler-private-dev` for `binnocr-pdfglyphs`, the glyph reader behind exact math and ruled tables. It is a separate program because Poppler is GPL. Without it the server falls back to the older, much weaker math path.

### Build & Run the Live Web UI

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

./build/binnocr-server --port 8080 --models-dir models --web-dir web
```

Open **`http://127.0.0.1:8080`** in your browser to drag-and-drop PDFs, PNG or JPEG page images and view live KaTeX-rendered Markdown, LaTeX, or JSON output.

### Python package

Built from this folder, not on PyPI. It has no Python dependencies; PDF files need `poppler-utils`.

```bash
pip install .
```

```python
import binnocr
text = binnocr.parse("report.pdf")                 # Markdown
data = binnocr.parse("report.pdf", format="json")  # blocks, boxes, tables and confidences
```

`binnocr report.pdf` prints Markdown, `binnocr -f json -o out *.pdf` writes files, and `binnocr serve --open` shows the demo page on this computer.

### Command line

PDFs go through the server API; the `binnocr` program itself takes page images only.

```bash
curl -s --data-binary @input.pdf "http://127.0.0.1:8080/api/parse?filename=input.pdf&format=md&pdf_mode=auto" | python3 -c "import json,sys; print(json.load(sys.stdin)['output'])"
```

```bash
./build/binnocr --model models/best.binn --pagenet models/pagenet_multi_1bit.binn page.png
```

### Reproduce the benchmark

`score.py` needs Node 22+, Google Chrome, and `katex.min.js` / `katex.min.css` in `~/.cache/binn-olmocr-bench/katex`.

```bash
python eval/bench_olmocr_full.py --tag run --ocria --resume && python eval/official/score.py binn=$HOME/.cache/binn-olmocr-bench/out/run ocria=$HOME/.cache/binn-olmocr-bench/cache/ocria_markdown
```

### Check a change before release

```bash
python eval/gate.py --tag my-change
```

Runs the tests, the olmOCR development split, Mozhi and the speed pages, and fails when anything drops below [`eval/release.json`](eval/release.json). `--allow-slower` only reports a slower group.

---

## Training & GRPO Reinforcement Learning

All 1-bit models are trained in PyTorch with Straight-Through Estimator (STE) binarization (`W1A8` / `W1A1`) and post-trained with **GRPO (Group Relative Policy Optimization)** on discrete OCR/LaTeX rewards:

- **Recognizer** ([`research/train_rec.py`](research/train_rec.py), [`research/train_rec_rl.py`](research/train_rec_rl.py)): width 384 and 6 layers, trained with CTC on printed and scanned lines of 13 languages, the Mozhi `train` split, table cells, tiny print and cursive hand, then with reinforcement learning on the character error rate. Continued CTC training after reinforcement learning loses its gains unless the BatchNorm statistics stay fixed: use `--freeze-bn --anchor 0.5`.
- **Formulas** ([`research/train_math_v4.py`](research/train_math_v4.py), [`research/train_math_rl.py`](research/train_math_rl.py)): `UniMER-Train`, `LaTeX_OCR`, and old-print formulas set with `pdflatex`, degraded like scans, followed by reinforcement learning with a supervised anchor.
- **Export to `.binn`**:
  - Recognizer: `python train/export_rec.py <ckpt.pt> models/rec.binn`
  - Math Transformer: `python train/export_math.py <ckpt.pt> models/math_1bit.binn`
  - Layout U-Net: `python train/export_pagenet.py <ckpt.pt> models/pagenet_multi_1bit.binn`

---

## Roadmap & Known Limitations

- **Handwritten letters (`old_scans` `22.2`)** are mostly unread.
- **Scanned math (`40.2`)**: more than half of the formulas in old books still have an error.
- **Tables (`60.1` on ParseBench-2)**: tables without ruling lines, and small tables that are pictures.
- **Charts**: scatter plots, pies, logarithmic scales, and line charts that are pictures are not read.
- **Next steps**: [`docs/PLAN-2.md`](docs/PLAN-2.md).

---

## License

MIT License.
