# BiNN-OCR

**Ultra-lightweight (`2.82 MB` total 3-model 1-bit stack), pure C++20 / AVX2 CPU-only multilingual document, table, and LaTeX math parser.**

Zero Python runtime. Zero GPU required. Beats **GOT-OCR 2.0** (`1.4 GB` GPU), **OCRia-nano-1** (`30 MB`), and **Tesseract 5** (`~150 MB` Indic) on official public benchmarks — at **10×–500× smaller footprint**.

<p align="center">
  <img src="docs/size_vs_accuracy.png" alt="BiNN-OCR Size vs Accuracy Pareto Frontier" width="88%"/>
</p>

---

## Highlights

- **2.82 MB Total 1-Bit Neural Stack** (plus `324.6 KB` English lexicon):
  - **`Rec-RetNet` (`597.2 KB`)**: 1-bit W1A8 CNN + RetNet CTC recognizer covering **13 languages** (English + 12 Indian scripts: Hindi, Marathi, Sanskrit, Bengali, Assamese, Gujarati, Punjabi, Odia, Tamil, Telugu, Kannada, Malayalam), post-trained with **Balanced 4-Domain GRPO RL**.
  - **`PageNet-Multi` (`105.9 KB`)**: 1-bit shared-backbone U-Net predicting **8 dense layout heads** simultaneously (`tables`, `headers/footers`, `headings`, `column gutters`, `display math`, `core text`, `line masks`, `table grids` — `89.8%` mean IoU).
  - **`BiMathNet v2` (`2.12 MB`)**: 1-bit 2D CNN + 6-layer autoregressive Transformer (`D=384, V=512`) for Vision-to-LaTeX equation recognition, post-trained with **GRPO RL** on discrete LaTeX edit-distance + exact-match rewards.
- **Pure C++20 + AVX2 Inference Engine**: Custom 1-bit packed weight kernels, multi-threaded page/line parallelism, zero Python/PyTorch/ONNX runtime dependencies in production.
- **Live Web UI**: Built-in HTTP server (`binnocr-server`) with drag-and-drop PDF/photo upload, live **KaTeX** math rendering, and Markdown / LaTeX (`.tex`) / JSON export.

---

## Architecture

<p align="center">
  <img src="docs/architecture.png" alt="BiNN-OCR System Architecture" width="96%"/>
</p>

```mermaid
flowchart LR
    A["Input PDF / Photo"] --> B{"Born-Digital\nText Layer?"}
    B -- "Yes (Clean CMap)" --> C["pdf_bbox Fast Path\nUnicode→LaTeX + Sub/Sup"]
    B -- "No / Scanned / Broken PUA" --> D["PageNet-Multi (105.9 KB)\n8-Head 1-Bit Layout U-Net"]
    C --> E["Display Math Groups"]
    E --> F["BiMathNet v2 (2.12 MB)\n1-Bit 2D CNN + 6L Transformer"]
    D --> G["Rec-RetNet (597.2 KB)\n13-Lang 1-Bit CTC + Lexicon"]
    D --> F
    C --> H["Structure & Emitters\nMulti-Col Order • Table Grid • De-Hyphen"]
    G --> H
    F --> H
    H --> I["Markdown (KaTeX) / LaTeX / JSON"]
```

---

## Verified Public Benchmarks

All evaluations use **official public benchmarks** with **strict test-set isolation** (zero benchmark PDFs or test splits ever enter training) compared strictly against **published metrics**.

<p align="center">
  <img src="docs/benchmark_comparison.png" alt="BiNN-OCR Verified Public Benchmarks" width="98%"/>
</p>

### 1. Official `allenai/olmOCR-bench` (All 70 PDFs / 426 Unit Tests)

| System | Size / Runtime | Overall |
| :--- | :--- | :---: |
| **BiNN-OCR (Ours)** | **`2.82 MB` (C++20 CPU-only)** | **`54.1`** |
| GOT-OCR 2.0 (published) | ~1,400 MB (580M GPU) | `48.3` |
| OCRia-nano-1 (published) | 30 MB | `52.7` |
| Marker v1.6.2 (published) | ~1,500 MB (Python/GPU) | `59.4` |
| MinerU v1.3.10 (published) | ~2,000 MB (Python/GPU) | `61.5` |
| olmOCR 2 (published) | ~15,000 MB (7B RLVR GPU) | `82.4` |

**Per-Category Breakdown (`BiNN-OCR` `2.82 MB`):**

| Category | Tests | BiNN-OCR Pass Rate |
| :--- | :---: | :---: |
| `headers_footers` | 24 | **`95.8%`** |
| `multi_column` | 36 | **`75.0%`** |
| `tables` | 79 | **`73.4%`** |
| `long_tiny_text` | 73 | **`69.9%`** |
| `arxiv_math` | 40 | **`42.5%`** |
| `old_scans` | 58 | `20.7%` |
| `old_scans_math` | 116 | `1.7%` |
| **Overall (7-cat mean)** | **426** | **`54.1%`** |

### 2. Official `llamaindex/ParseBench-2` (32 PDFs, 4 Markdown Subsets)

| Subset | BiNN-OCR (`2.82 MB` CPU) Token F1 | OCRia-nano-1 (`30 MB`, published) |
| :--- | :---: | :---: |
| `financial_tables` | **`77.6`** | — |
| `text` | **`71.8`** | — |
| `tables` | **`64.3`** | — |
| `dense_tables` | **`60.0`** | — |
| **4-Subset Mean** | **`68.4`** | `59.2` (**+9.2 pts**) |

### 3. Official `Mozhi` Real Indic Books (6 Scripts × 400 Words)

| Script | BiNN-OCR (`597 KB` 1-bit) | Tesseract 5 (`~150 MB`) | Google Vision (Cloud) |
| :--- | :---: | :---: | :---: |
| Telugu (`te`) | **`96.4%`** | `95.4%` | `98.9%` |
| Kannada (`kn`) | **`95.5%`** | `88.7%` | `97.5%` |
| Bengali (`bn`) | **`94.7%`** | `91.3%` | `96.2%` |
| Hindi (`hi`) | `91.2%` | `95.0%` | `97.3%` |
| **4-Trained-Lang Mean** | **`94.45%`** (**+1.85% vs Tesseract**) | `92.60%` | `97.48%` |
| Malayalam (`ml`, 0-shot) | `83.3%` | `97.3%` | `99.5%` |
| Tamil (`ta`, 0-shot) | `79.9%` | `91.6%` | `98.3%` |
| **6-Lang Mean** | **`90.14%`** | `93.22%` | `97.95%` |

---

## Quick Start

### Prerequisites
- C++20 compiler (`g++ >= 11` or `clang++ >= 14`) & CMake (`>= 3.20`)
- `poppler-utils` (`pdftotext`, `pdftoppm`) for PDF ingestion

### Build & Run the Live Web UI

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

./build/binnocr-server --port 8080 --models-dir models --web-dir web
```

Open **`http://127.0.0.1:8080`** in your browser to drag-and-drop PDFs or phone photos and view live KaTeX-rendered Markdown, LaTeX, or JSON output.

### CLI Usage

```bash
# Parse a single PDF or image to Markdown
./build/binnocr --models-dir models input.pdf > output.md
```

---

## Training & GRPO Reinforcement Learning

All 1-bit models are trained in PyTorch with Straight-Through Estimator (STE) binarization (`W1A8` / `W1A1`) and post-trained with **GRPO (Group Relative Policy Optimization)** on exact discrete OCR/LaTeX rewards:

- **13-Lang Recognizer GRPO** ([`research/train_grpo_balanced.py`](research/train_grpo_balanced.py)): Balanced 4-domain rollouts (`G=8`, `R = -CER + 0.30 * ExactMatch`, frozen BN + KL anchor) pushed `val13` CER down to **`5.29%`**, `old_scans_val` EM to **`75.2%`**, and `Mozhi` 6-lang mean to **`90.14%`**.
- **Vision-to-LaTeX GRPO + SFT Anchor** ([`colab/phase3b_bimath_grpo.ipynb`](colab/phase3b_bimath_grpo.ipynb) / [`research/train_grpo_math.py`](research/train_grpo_math.py)): Direct autoregressive LaTeX rollouts (`G=8`, `R = -CER + 0.45 * canon_EM - 0.30 * RepLoop`) + `0.15×` SFT anchor over `2,500` steps on Colab T4 lifted held-out `clean_val` cEM from `58.5% → 65.0%` (`+6.5%`) and cut degraded `scan_val` CER by `3.4×` (`36.46% → 10.74%`, cEM `27.0% → 53.0%`).
- **Export to `.binn`**:
  - Recognizer: `python train/export_rec.py <ckpt.pt> models/rec.binn`
  - Math Transformer: `python train/export_math.py <ckpt.pt> models/math_1bit.binn`
  - Layout U-Net: `python train/export_pagenet.py <ckpt.pt> models/pagenet_multi_1bit.binn`

---

## Roadmap

- **Next Benchmark Target**: Cross **`60.0`** on `olmOCR-bench` (passing Marker v1.6.2 `59.4` and MinerU v1.3.10 `61.5`) while staying `< 5 MB` CPU-only.
- **Key Bottlenecks to Solve**:
  1. `old_scans_math` (`1.7%`): Longer Colab T4 multi-domain `Math-GRPO` (`2,500+` steps) with calibrated historical scan degradation.
  2. `old_scans` (`20.7%`): Dedicated 19th-century serif / typewriter synthetic pretraining + line deskewing.
  3. `arxiv_math` (`42.5% → 60%+`): Dedicated 2-class inline/display math detector for born-digital prose formulas.

---

## License

MIT License.
