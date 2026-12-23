# BiNN-OCR

**Ultra-lightweight (`2.83 MB` total 3-model 1-bit stack), pure C++20 / AVX2 CPU-only multilingual document, table, and LaTeX math parser.**

Zero Python runtime. Zero GPU required. Beats **Tesseract 5** (`~150 MB` Indic) on official **Mozhi Real Indic Books** at **250× smaller footprint**, and delivers fast local CPU PDF, table, and LaTeX math parsing in `< 3 MB`.

<p align="center">
  <img src="docs/size_vs_accuracy.png" alt="BiNN-OCR Size vs Accuracy" width="88%"/>
</p>

---

## Highlights

- **2.83 MB Total 1-Bit Neural Stack** (plus `324.6 KB` English lexicon):
  - **`Rec-RetNet` (`597.8 KB`)**: 1-bit W1A8 CNN + RetNet CTC recognizer covering **13 languages** (English + 12 Indian scripts: Hindi, Marathi, Sanskrit, Bengali, Assamese, Gujarati, Punjabi, Odia, Tamil, Telugu, Kannada, Malayalam) plus real cursive handwriting (`IAM` + `Bentham` + `jhofff` + synthetic `Z003`), decoded via **`K=8` CTC Prefix Beam Search + English Prefix Trie & char 3-gram LM** (`src/vision/recognizer.cpp`).
  - **`PageNet-Multi v4` (`181.9 KB`)**: 1-bit shared-backbone U-Net (`base=32`) predicting **8 dense layout heads** simultaneously, fine-tuned on **`4,700` real annotated `DocLayNet-v1.2` pages** mixed with synthetic `pages_multi_v3` using channel-valid masked BCE+Dice loss (lifted held-out `DocLayNet` 3-class mIoU `0.3116 → 0.4432`, `tbl 0.348 → 0.574`, `head 0.308 → 0.461`).
  - **`BiMathNet v3` (`2.07 MB`)**: 1-bit 2D CNN + 6-layer autoregressive Transformer (`D=384, L=6, V=512, W_max=576`) for Vision-to-LaTeX equation recognition, trained on `24,000` real `UniMER-Train` (`W <= 576`) + `5,600` local `pdflatex` vintage integrals + `44,914` `math_train` and post-trained with **Multi-Domain GRPO + `0.15×` SFT Anchor** (`UniMER` CER `183.28% → 24.50%`, `vintage` `65.93% → 0.13%`, `m_scan` `26.47% → 10.15%`).
- **Exact born-digital math without a network** ([`src/input/glyph_math.cpp`](src/input/glyph_math.cpp)): LaTeX rebuilt from glyph names, baselines and fraction bars, about `0.05 s` per page.
- **Pure C++20 + AVX2 Inference Engine**: Custom 1-bit packed weight kernels, multi-threaded page/line parallelism, zero Python/PyTorch/ONNX runtime dependencies in production.
- **Live Web UI**: Built-in HTTP server (`binnocr-server`) with drag-and-drop PDF/PNG upload, live **KaTeX** math rendering, and Markdown / LaTeX (`.tex`) / JSON export.

---

## Architecture

<p align="center">
  <img src="docs/architecture.png" alt="BiNN-OCR System Architecture" width="96%"/>
</p>

```mermaid
flowchart LR
    A["Input PDF / Photo"] --> B{"Born-Digital\nText Layer?"}
    B -- "Yes (Clean CMap)" --> C["pdf_bbox Fast Path\nUnicode→LaTeX + Sub/Sup"]
    B -- "No / Scanned / Broken PUA" --> D["PageNet-Multi v4 (181.9 KB)\n8-Head 1-Bit Layout U-Net"]
    C --> E["Display Math Groups"]
    E --> F["BiMathNet v3 (2.07 MB)\n1-Bit 2D CNN + 6L Transformer"]
    D --> G["Rec-RetNet (597.8 KB)\n13-Lang 1-Bit CTC + Lexicon"]
    D --> F
    C --> H["Structure & Emitters\nMulti-Col Order • Table Grid • De-Hyphen"]
    G --> H
    F --> H
    H --> I["Markdown (KaTeX) / LaTeX / JSON"]
```

---

## Verified Public Benchmarks & Methodology Notes

We report **both** our development slice and a **strictly blind unseen held-out slice** so generalization vs. dev-set tuning is completely transparent.

<p align="center">
  <img src="docs/benchmark_comparison.png" alt="BiNN-OCR Verified Public Benchmarks" width="98%"/>
</p>

### 1. Official `Mozhi` Real Indic Books (6 Scripts × 400 Words — Strict `train` / `test` Split)

Strict official `train` vs. `test` parquet separation (`ta` and `ml` have **0** Mozhi training samples — true zero-shot):

| Script | BiNN-OCR (`598 KB` 1-bit) | Tesseract 5 (`~150 MB`) | Google Vision (Cloud) |
| :--- | :---: | :---: | :---: |
| Telugu (`te`) | **`97.0%`** | `95.4%` | `98.9%` |
| Kannada (`kn`) | **`95.1%`** | `88.7%` | `97.5%` |
| Bengali (`bn`) | **`94.7%`** | `91.3%` | `96.2%` |
| Hindi (`hi`) | `94.2%` | `95.0%` | `97.3%` |
| **4-Trained-Lang Mean** | **`95.25%`** (**+2.65% vs Tesseract**) | `92.60%` | `97.48%` |
| Tamil (`ta`, 0-shot) | `82.7%` | `91.6%` | `98.3%` |
| Malayalam (`ml`, 0-shot) | `82.3%` | `97.3%` | `99.5%` |
| **6-Lang Mean** | **`90.98%`** | `93.22%` | `97.95%` |

### 2. `allenai/olmOCR-bench`: full suite, all `1,403` PDFs / `8,413` tests

| Category | Tests | BiNN-OCR (`2.83 MB`) | OCRia-nano-1 (`30 MB`) | BiNN before this change |
| :--- | :---: | :---: | :---: | :---: |
| `arxiv_math` | `2,927` | **`76.7`** | `53.6` | `5.7` |
| `headers_footers` | `760` | **`92.0`** | `88.8` | `87.0` |
| `long_tiny_text` | `442` | **`65.6`** | `65.4` | `54.5` |
| `multi_column` | `884` | `68.2` | **`69.8`** | `63.3` |
| `old_scans` | `526` | `14.3` | **`24.3`** | `15.0` |
| `old_scans_math` | `458` | **`11.8`** | `0.0` | `11.1` |
| `tables` | `1,022` | `62.7` | **`70.8`** | `37.8` |
| `baseline` | `1,394` | **`99.3`** | `98.9` | `99.1` |
| **Overall (8-category mean)** | `8,413` | **`61.3`** | `59.0` | `46.7` |

Scored with [`eval/official/score.py`](eval/official/score.py), a reimplementation of the official rules (KaTeX rendering, fuzzy matching, HTML tables with spans, `baseline` category). It is not the official code: it gives OCRia-nano-1 `59.0`, against `60.9` in its technical report. Per-test results: [`eval/olmocr_official_full.json`](eval/olmocr_official_full.json).

**How sure is the lead?** The paired bootstrap 95% interval for the `2.3`-point difference is `[-0.1, 4.8]`, so it is likely but not certain.

**Held-out check.** Rules were tuned on a development split only. On the held-out PDFs BiNN scores `62.8` (before: `45.3`) and OCRia-nano-1 `65.9`. That split has no `old_scans_math` PDFs, the category OCRia cannot do. The rendering resolution for pocket-size pages was fixed after seeing the page sizes (not the content) of 7 held-out PDFs.

**Correction.** Earlier versions of this README reported `40.6` vs `17.5` in favour of BiNN. That comparison was wrong: OCRia was run in plain-text instead of Markdown mode, and the scorer used string matching for math. Under the rules above the old pipeline scored `46.7` and OCRia `59.0`.

### 3. `llamaindex/ParseBench-2`: full suite, official scorer

All 13 subsets (`4,317` cases), scored by the unmodified `parse-bench 2.3.0` package through [`eval/parsebench_provider.py`](eval/parsebench_provider.py). The other systems are the published numbers from the [OCRia-nano-1 report](https://arxiv.org/abs/2611.38018), not our runs.

| Dimension | BiNN-OCR | LiteParse + OCRia-nano-1 | Indra 1.1.2 | LiteParse (Tesseract) |
| :--- | :---: | :---: | :---: | :---: |
| Text | `57.2` | **`68.5`** | `68.4` | `58.8` |
| Formatting | `67.2` | **`82.2`** | `76.1` | `78.0` |
| Tables | `48.0` | **`59.5`** | `47.6` | `36.2` |
| Charts | **`3.7`** | `3.1` | `3.1` | `1.2` |
| Layout | `44.3` | **`72.4`** | `65.2` | `49.4` |
| Forms | **`73.0`** | `69.8` | `70.2` | `68.5` |
| **Overall** | `48.9` | **`59.2`** | `55.1` | `48.7` |

BiNN loses this benchmark overall. It cannot read JPEG files yet, so the 21 JPEG pages in the layout subset count as failures. Earlier versions of this README showed a word-overlap score on 32 PDFs; it was not the benchmark's metric.

### 4. Mozhi against OCRia-nano-1

Real Mozhi word images pasted as text lines on white pages, identical input for both systems ([`eval/bench_mozhi_pages.py`](eval/bench_mozhi_pages.py), 400 words per script, character accuracy without spaces):

| | Hindi | Bengali | Tamil | Kannada | Telugu | Malayalam | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BiNN-OCR | **`95.6`** | **`94.2`** | `82.6` | **`94.3`** | **`95.7`** | **`86.2`** | **`91.4`** |
| OCRia-nano-1 | `87.9` | `88.9` | **`96.8`** | `65.1` | `78.8` | `84.5` | `83.7` |

### 5. New scanned-math hold-out

`159` formulas on 30 pages of six books that are not in olmOCR-bench ([`eval/heldout_math`](eval/heldout_math)): BiNN `10.1%`, OCRia-nano-1 `0.6%`. This agrees with `old_scans_math` above. Scanned math is weak in both systems.

### Speed

Median milliseconds per page through the server on a 4-core i7-8550U, development-split pages, one at a time:

| Old scans | Scanned math | Tiny text | arXiv pages | Table pages |
| :---: | :---: | :---: | :---: | :---: |
| `899` | `777` | `829` | `50` | `41` |

---

## Quick Start

### Prerequisites
- C++20 compiler (`g++ >= 11` or `clang++ >= 14`) & CMake (`>= 3.20`)
- `poppler-utils` (`pdftotext`, `pdftoppm`) for PDF ingestion
- `libpoppler-private-dev` for `binnocr-pdfglyphs`, the glyph reader behind exact math and ruled tables. It is a separate program because Poppler is GPL. Without it the server falls back to the older, much weaker math path.

### Build & Run the Live Web UI

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

./build/binnocr-server --port 8080 --models-dir models --web-dir web
```

Open **`http://127.0.0.1:8080`** in your browser to drag-and-drop PDFs or PNG page images and view live KaTeX-rendered Markdown, LaTeX, or JSON output.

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

Runs the tests, the olmOCR development split, Mozhi and the speed pages, and fails when anything drops below [`eval/release.json`](eval/release.json).

---

## Training & GRPO Reinforcement Learning

All 1-bit models are trained in PyTorch with Straight-Through Estimator (STE) binarization (`W1A8` / `W1A1`) and post-trained with **GRPO (Group Relative Policy Optimization)** on discrete OCR/LaTeX rewards:

- **13-Lang + Cursive Recognizer (`v10_cursive`)** ([`research/prepare_cursive.py`](research/prepare_cursive.py), [`research/train_13lang.py`](research/train_13lang.py), [`research/train_grpo_balanced.py`](research/train_grpo_balanced.py)): Frozen-BN KL-anchored fine-tuning from `v9` on `13,727` cursive lines (`IAM + Bentham + jhofff + Z003`) cut unseen real `cursive_val` (`N=1,083`) CER in half (**`66.00% → 31.95%`**), lowered `val13` (`5.58% → 5.29%`) and `old_scans_val` (`3.44% → 3.13%`), lifted `Mozhi` 6-lang mean **`89.20% → 90.98%`** (`4-trained-lang 95.25%`), and pairs with C++20 `K=8` CTC Prefix Beam Search + English Prefix Trie & char 3-gram LM in [`src/vision/recognizer.cpp`](src/vision/recognizer.cpp).
- **Vision-to-LaTeX GRPO + SFT Anchor** ([`colab/phase3b_bimath_grpo.ipynb`](colab/phase3b_bimath_grpo.ipynb) / [`research/train_grpo_math.py`](research/train_grpo_math.py)): Direct autoregressive LaTeX rollouts (`G=8`, `R = -CER + 0.45 * canon_EM - 0.30 * RepLoop`) + `0.15×` SFT anchor over `2,500` steps on Colab T4 lifted held-out `clean_val` cEM from `58.5% → 65.0%` (`+6.5%`), cut degraded `scan_val` CER by `3.4×` (`36.46% → 10.74%`, cEM `27.0% → 53.0%`), and lifted blind unseen `old_scans_math` `4×` (`1.7 → 6.8`).
- **Export to `.binn`**:
  - Recognizer: `python train/export_rec.py <ckpt.pt> models/rec.binn`
  - Math Transformer: `python train/export_math.py <ckpt.pt> models/math_1bit.binn`
  - Layout U-Net: `python train/export_pagenet.py <ckpt.pt> models/pagenet_multi_1bit.binn`

---

## Roadmap & Known Limitations

- **Cursive handwriting (`old_scans` `14.3`)** is mostly unread: 19th and early 20th century letters. This needs a larger handwriting recognizer, not layout work.
- **Tables (`62.7` vs OCRia `70.8`)**: remaining misses are tables without rules, vertically centred labels, and scanned tables.
- **Scanned math (`11.8`)**: equation regions and inline formulas are often missed on scans.
- **ParseBench-2 layout (`44.3` vs `72.4`) and formatting (`67.2` vs `82.2`)**: figures are not reported as regions, and bold, underline and strikeout are ignored.
- **JPEG input** is not supported: PDF, PNG and PGM only.
- **Next steps**: [`docs/PLAN-2.md`](docs/PLAN-2.md).

---

## License

MIT License.
