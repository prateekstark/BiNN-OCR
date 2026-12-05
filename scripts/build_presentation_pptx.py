"""Build a comprehensive 24-slide widescreen 16:9 PowerPoint presentation covering
Multilingual OCR & Document Parsing from scratch through the full BiNN-OCR implementation.

Output: docs/BiNN-OCR_Multilingual_OCR_Presentation.pptx
"""
import json, os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BG_DARK = RGBColor(15, 23, 42)       # #0f172a
CARD_BG = RGBColor(30, 41, 59)       # #1e293b
BORDER = RGBColor(51, 65, 85)        # #334155
TXT_MAIN = RGBColor(248, 250, 252)   # #f8fafc
TXT_MUTED = RGBColor(203, 213, 225)  # #cbd5e1
CYAN = RGBColor(56, 189, 248)        # #38bdf8
GREEN = RGBColor(52, 211, 153)       # #34d399
AMBER = RGBColor(251, 191, 36)       # #fbbf24
PURPLE = RGBColor(167, 139, 250)     # #a78bfa
PINK = RGBColor(244, 114, 182)       # #f472b6

FIG_DIR = "docs/pptx_figs"
OUT_PPTX = "docs/BiNN-OCR_Multilingual_OCR_Presentation.pptx"


def load_bench_summary():
    dev_p = "/tmp/dev_full_v4_v3.json" if os.path.exists("/tmp/dev_full_v4_v3.json") else "eval/olmocr_bench_results.json"
    bld_p = "/tmp/blind_full_v4_v3.json" if os.path.exists("/tmp/blind_full_v4_v3.json") else "eval/olmocr_bench_blind.json"
    dev = json.load(open(dev_p))
    bld = json.load(open(bld_p))
    return dev, bld


def new_slide(prs, title, subtitle="", section_tag=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid(); bg.fore_color.rgb = BG_DARK

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = CYAN; bar.line.fill.background()

    if section_tag:
        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(6.0), Inches(0.3))
        p = tb.text_frame.paragraphs[0]
        p.text = section_tag.upper()
        p.font.size = Pt(10); p.font.bold = True; p.font.color.rgb = CYAN; p.font.name = "DejaVu Sans"

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.42), Inches(12.2), Inches(0.55))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24); p.font.bold = True; p.font.color.rgb = TXT_MAIN; p.font.name = "DejaVu Sans"

    if subtitle:
        tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.95), Inches(12.2), Inches(0.35))
        p2 = tb2.text_frame.paragraphs[0]
        p2.text = subtitle
        p2.font.size = Pt(12.5); p2.font.color.rgb = TXT_MUTED; p2.font.name = "DejaVu Sans"

    # Footer slide number
    idx = len(prs.slides)
    fb = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.28))
    fp = fb.text_frame.paragraphs[0]
    fp.text = f"BiNN-OCR Technical Deck  •  Multilingual OCR, Math & Document Parsing  •  Slide {idx}"
    fp.font.size = Pt(9.5); fp.font.color.rgb = RGBColor(148, 163, 184); fp.font.name = "DejaVu Sans"
    fp.alignment = PP_ALIGN.RIGHT
    return slide


def add_card(slide, x, y, w, h, heading, bullets, accent=CYAN, body_pt=12.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = CARD_BG
    box.line.color.rgb = accent; box.line.width = Pt(1.5)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.18); tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.12); tf.margin_bottom = Inches(0.10)

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(14); p0.font.bold = True; p0.font.color.rgb = accent; p0.font.name = "DejaVu Sans"
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(body_pt); p.font.color.rgb = TXT_MAIN; p.font.name = "DejaVu Sans"
        p.space_after = Pt(4)
    return box


def add_formula_box(slide, x, y, w, h, label, formula, note="", accent=AMBER):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = RGBColor(17, 24, 39)
    box.line.color.rgb = accent; box.line.width = Pt(1.5)
    tf = box.text_frame; tf.word_wrap = True
    tf.margin_left = Inches(0.18); tf.margin_right = Inches(0.16); tf.margin_top = Inches(0.10)
    p0 = tf.paragraphs[0]
    p0.text = label
    p0.font.size = Pt(12); p0.font.bold = True; p0.font.color.rgb = accent; p0.font.name = "DejaVu Sans"
    p1 = tf.add_paragraph()
    p1.text = formula
    p1.font.size = Pt(13.5); p1.font.bold = True; p1.font.color.rgb = TXT_MAIN; p1.font.name = "DejaVu Sans Mono"
    p1.space_before = Pt(3); p1.space_after = Pt(3)
    if note:
        p2 = tf.add_paragraph()
        p2.text = note
        p2.font.size = Pt(10.8); p2.font.color.rgb = TXT_MUTED; p2.font.name = "DejaVu Sans"


def add_table(slide, x, y, w, h, headers, rows, font_pt=10.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    for c, htxt in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(12, 74, 110)
        p = cell.text_frame.paragraphs[0]
        p.text = htxt; p.font.size = Pt(font_pt); p.font.bold = True
        p.font.color.rgb = TXT_MAIN; p.font.name = "DejaVu Sans"
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for r, row in enumerate(rows):
        bgc = CARD_BG if r % 2 == 0 else RGBColor(23, 33, 49)
        for c, val in enumerate(row):
            cell = tbl.cell(r + 1, c)
            cell.fill.solid(); cell.fill.fore_color.rgb = bgc
            p = cell.text_frame.paragraphs[0]
            p.text = str(val); p.font.size = Pt(font_pt)
            p.font.bold = (c == 0)
            p.font.color.rgb = GREEN if ("+" in str(val) or "95.25" in str(val) or "50.0" in str(val)) else TXT_MAIN
            p.font.name = "DejaVu Sans"
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return tbl


def add_img(slide, path, x, y, w=None, h=None):
    if not os.path.exists(path):
        return
    kwargs = {}
    if w is not None: kwargs["width"] = Inches(w)
    if h is not None: kwargs["height"] = Inches(h)
    slide.shapes.add_picture(path, Inches(x), Inches(y), **kwargs)


def build():
    dev, bld = load_bench_summary()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ---- SLIDE 1: TITLE ----
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG_DARK
    topb = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    topb.fill.solid(); topb.fill.fore_color.rgb = CYAN; topb.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(11.7), Inches(1.8))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Multilingual OCR, Math Recognition\n& Document Parsing"
    p.font.size = Pt(42); p.font.bold = True; p.font.color.rgb = TXT_MAIN; p.font.name = "DejaVu Sans"
    p2 = tf.add_paragraph()
    p2.text = "From First Principles (Tokenization, Losses, Decoding & Parsing) to the Complete 2.83 MB Pure C++20 1-Bit BiNN-OCR Implementation"
    p2.font.size = Pt(18); p2.font.color.rgb = CYAN; p2.font.name = "DejaVu Sans"; p2.space_before = Pt(14)

    add_card(s, 0.8, 4.3, 3.7, 2.2, "3-Model 1-Bit Stack (2.83 MB)", [
        "Rec-RetNet v10: 597.8 KB (13 langs + cursive)",
        "PageNet-Multi v4: 181.9 KB (8 layout heads)",
        "BiMathNet v3: 2.07 MB (2D Vision-to-LaTeX)",
    ], accent=GREEN, body_pt=11.5)
    add_card(s, 4.8, 4.3, 3.7, 2.2, "Pure C++20 / AVX2 Engine", [
        "Zero Python runtime, zero GPU in prod",
        "Custom W1A8 binary kernels & .binn format",
        "Live KaTeX Web UI (:8080) + CLI + CTest",
    ], accent=PURPLE, body_pt=11.5)
    add_card(s, 8.8, 4.3, 3.7, 2.2, "Verified Public Benchmarks", [
        "Mozhi Indic: 95.25% (+2.65% vs Tesseract)",
        f"olmOCR-bench Dev: {dev['binn_overall']:.1f} | Blind: {bld['binn_overall']:.1f}",
        "ParseBench-2: 45.7 F1 @ 0.64 docs/s CPU",
    ], accent=AMBER, body_pt=11.5)

    # ---- SLIDE 2: AGENDA ----
    s = new_slide(prs, "Presentation Roadmap", "Five parts taking you from core OCR theory to production C++20 deployment", "Overview")
    parts = [
        ("Part I — Fundamentals & Ingestion (Slides 3–7)", [
            "End-to-end document parsing vs flat OCR",
            "Multilingual Indic abugida & LaTeX tokenization",
            "Born-digital PDF fast path vs visual scan preprocessing",
        ], CYAN),
        ("Part II — Neural Architectures & 1-Bit Quantization (Slides 8–13)", [
            "PageNet-Multi v4 1-bit U-Net & real DocLayNet generalization",
            "1D CTC (Rec-RetNet) vs 2D Autoregressive Transformer (BiMathNet)",
            "W1A8 STE binarization, BatchNorm fusion & AVX2 kernels",
        ], GREEN),
        ("Part III — Loss Functions & RL Post-Training (Slides 14–16)", [
            "CTC, Channel-Masked BCE+Dice, and Autoregressive CE",
            "Frozen-BN + Selective KL-Anchoring for stable 1-bit adaptation",
            "GRPO RL + 0.15x SFT anchor for discrete exact-match rewards",
        ], PINK),
        ("Part IV — Decoding, Parsing & Real Data (Slides 17–21)", [
            "K=8 CTC Prefix Beam Search + Trie/3-Gram LM & Math Beam=3",
            "2D Reading Order, Table Grids, Stacked Math & Emitters",
            "Real training sample galleries across 10 leak-free corpora",
        ], AMBER),
    ]
    for i, (h, bs, col) in enumerate(parts):
        add_card(s, 0.55 + (i % 2) * 6.2, 1.5 + (i // 2) * 2.75, 5.95, 2.5, h, bs, accent=col, body_pt=12)

    # ---- SLIDE 3: END-TO-END PIPELINE ----
    s = new_slide(prs, "What Is Modern Multilingual Document Parsing?", "Flat OCR outputs plain text; Document Parsing recovers reading order, tables, math & layout", "Part I • Fundamentals")
    add_img(s, f"{FIG_DIR}/fig01_pipeline.png", 0.55, 1.45, w=12.2)

    # ---- SLIDE 4: MULTILINGUAL TOKENIZATION ----
    s = new_slide(prs, "Tokenization Fundamentals: Multilingual & Indic Scripts", "Why character-level Unicode NFC beats subword BPE for 13-script visual CTC recognition", "Part I • Tokenization")
    add_img(s, f"{FIG_DIR}/fig02_tokenization.png", 0.55, 1.42, w=12.2)
    add_card(s, 0.55, 5.95, 12.2, 1.05, "Key Takeaway", [
        "BiNN-OCR normalizes all 13 scripts to canonical Unicode NFC (src/text/unicode.cpp) and uses a compact 724-char CTC alphabet + 512-token LaTeX regex vocab.",
    ], accent=CYAN, body_pt=11.5)

    # ---- SLIDE 5: MATH TOKENIZATION DEEP DIVE ----
    s = new_slide(prs, "2D LaTeX Tokenization & Canonicalization", "Designing a compact 512-token vocabulary that models arbitrary 2D mathematical expressions", "Part I • Tokenization")
    add_card(s, 0.55, 1.5, 5.95, 5.3, "Structural Regex Tokenization (V = 512)", [
        "Regex pattern: \\\\[a-zA-Z]+ | \\\\[^a-zA-Z\\s] | [^\\s]",
        "Special tokens: <pad>=0, <bos>=1, <eos>=2, <unk>=3.",
        "Control sequences (\\frac, \\int, \\sum, \\sqrt, \\mathbb, \\begin, \\end) are single tokens — 3x shorter sequences than char-level.",
        "Detokenizer inserts a space ONLY when an alphabetic command (\\alpha) is immediately followed by an alphabetic letter.",
        "Vocab parity: All UniMER, vintage pdflatex, and math_train shards remap cleanly onto BiMathNet's exact 512-token table.",
    ], accent=PINK, body_pt=12)
    add_card(s, 6.8, 1.5, 5.95, 5.3, "Canonical LaTeX Equivalence (GRPO & Eval)", [
        "Multiple valid LaTeX strings render identically: \\varepsilon == \\epsilon, \\leqslant == \\leq, \\dots == \\cdots, \\rm == \\mathrm.",
        "Layout/sizing modifiers (\\displaystyle, \\left, \\right, \\big, \\limits, \\quad) add visual noise without changing semantics.",
        "Both eval/bench_olmocr.py and our GRPO reward (canon_latex) canonicalize cosmetic aliases before computing cCER and cEM.",
        "Prevents penalizing the model for equivalent syntax while keeping strict structural exactness on fractions, bounds, and matrices.",
    ], accent=AMBER, body_pt=12)

    # ---- SLIDE 6: BORN-DIGITAL INGESTION ----
    s = new_slide(prs, "Document Ingestion: Born-Digital Fast Path (pdf_bbox.cpp)", "Exploiting clean PDF vector text layers while catching broken CMaps & equation numbers", "Part I • Ingestion")
    add_card(s, 0.55, 1.5, 5.95, 5.3, "Smart Hybrid Routing", [
        "Extracts word bounding boxes via pdftotext -bbox-layout in ~30-80 ms/page.",
        "Broken CMap / PUA Detector: scans for Private Use Area codepoints (U+E000..F8FF) or garbled glyphs; auto-falls back to visual OCR.",
        "Unicode-to-LaTeX Converter: translates Greek, blackboard bold (ℝ, ℂ, 𝔽, 𝔼), calligraphic, arrows, and math operators.",
        "Sub/Superscript Geometry: detects small adjacent tokens shifted vertically (±0.18*sh) and wraps into _{...} / ^{...}.",
        "Equation-Tag Separation: right-aligned (1), (2.3), (A.1) separated by > 0.25*med_h stay independent LineBoxes.",
    ], accent=CYAN, body_pt=12)
    add_card(s, 6.8, 1.5, 5.95, 5.3, "Born-Digital Display Math Grouping", [
        "is_likely_math_line flags display equations (operators, Unicode math, tall aspect, or pure 's =' prefixes with >=2 non-space chars).",
        "Excludes headers, page numbers (unless has_math_op is true on bottom-of-page equations!), titles, and eq_tags (13)-(17).",
        "MathGroup absorbs nearby fraction numerators/denominators/limits while rejecting multi-word prose (count_prose_words <= 1).",
        "Stacked multi-line align equations (>= 2 vertically separated relation lines with =, <=, >=) split row-by-row cleanly.",
        "Renders single math page at 200 DPI (empirically beat 260 DPI: 50.0 vs 47.5 on Dev arxiv_math) and routes crops to BiMathNet v3.",
    ], accent=GREEN, body_pt=12)

    # ---- SLIDE 7: VISUAL PREPROCESSING ----
    s = new_slide(prs, "Scanned Image & Archival Preprocessing", "Fixing rotation, skew, uneven lighting, ruled notebook lines, and 4K archival resolutions", "Part I • Preprocessing")
    add_img(s, f"{FIG_DIR}/fig03_preprocessing.png", 0.55, 1.5, w=12.2)
    add_card(s, 0.55, 5.85, 12.2, 1.15, "Why Archival Scale & Ascender Preservation Matter", [
        "High-res 4675×6046 scans shattered into 1,075 fragments when ds=2 / table_roi tds=1 ran small Sauvola windows; adaptive ds/tds + tall-block valley threshold (0.05f for bh*ds > 180) keeps cursive ascenders intact without merging dense long_tiny_text (0.10f).",
    ], accent=AMBER, body_pt=11.2)

    # ---- SLIDE 8: PAGENET-MULTI ARCHITECTURE ----
    s = new_slide(prs, "Neural Layout Segmentation: PageNet-Multi v4 (181.9 KB)", "A single 1-bit shared-backbone U-Net predicting 8 dense semantic layout masks simultaneously", "Part II • Layout Architecture")
    add_img(s, f"{FIG_DIR}/fig04_pagenet_unet.png", 0.55, 1.45, w=12.2)
    add_card(s, 0.55, 6.05, 12.2, 0.95, "Runtime Integration in binnocr-server", [
        "ch=7 splits multi-column lines across gutters; ch=4+5 triggers high-res table ROI cell detection; ch=6 extracts 2D display math (guarded by aspect <= 14.0 against wide cursive lines); ch=2/3 tag headings & headers/footers.",
    ], accent=PURPLE, body_pt=11.0)

    # ---- SLIDE 9: DOCLAYNET GENERALIZATION ----
    s = new_slide(prs, "Closing the Synthetic-to-Real Layout Gap with DocLayNet-v1.2", "Training PageNet-Multi v4 on 4,700 real annotated pages lifted unseen DocLayNet IoU by +13.2 pts", "Part II • Layout Training")
    add_img(s, f"{FIG_DIR}/fig05_doclaynet_real.png", 0.55, 1.45, w=12.2)
    add_card(s, 0.55, 6.0, 12.2, 1.0, "Channel-Valid Masked Training Strategy", [
        "Spaced 6 train shards across 72 DocLayNet-v1.2 shards (financial, scientific, laws, manuals, tenders). Applied masked loss to [head, hf, tbl, math] on DocLayNet (55%) and all 8 channels on synthetic pages_multi_v3 (45%), preserving tgrid=0.755 & gutter=0.860.",
    ], accent=GREEN, body_pt=11.0)

    # ---- SLIDE 10: LINE & CELL DETECTION ----
    s = new_slide(prs, "Classical + Neural Hybrid Line & Table-Cell Detection", "Combining Sauvola binarization, RLSA smearing, vertical valleys, and PageNet masks", "Part II • Segmentation")
    add_card(s, 0.55, 1.5, 5.95, 5.3, "detect_lines_impl (src/vision/line_detect.cpp)", [
        "Step 1: Generalized ds×ds min-pooling preserves thin strokes at archival scales.",
        "Step 2: Integral-image Sauvola adaptive thresholding + thin horizontal ruled-line erasure.",
        "Step 3: Horizontal RLSA smearing connects characters into words/lines (smear_scale=4.2 prose, 1.28 table cells).",
        "Step 4: Connected-component extraction with noise/border filtering.",
        "Step 5: Vertical row-projection splitting separates touched lines (0.14f table, 0.10f standard print, 0.05f tall cursive blocks).",
    ], accent=CYAN, body_pt=12)
    add_card(s, 6.8, 1.5, 5.95, 5.3, "Neural Table ROI & Math Block Refinement", [
        "Inside PageNet ch=4 table ROIs (verified not to straddle wide prose), detect_text_lines_table_roi runs tight-smear cell detection (tds=1 for w<1800, scaled for 4K scans).",
        "split_by_mask_cols slices wide table rows along ch=5 neural table-grid vertical separators.",
        "Tall stacked display_math blocks (ch=6, height > 96px) split cleanly along >= 5px horizontal whitespace valleys into 1-equation-per-crop.",
        "Wide-aspect guard (bw <= 14.0 * bh) prevents 30:1 handwritten lines from ever being misrouted to BiMathNet.",
    ], accent=AMBER, body_pt=12)

    # ---- SLIDE 11: REC-RETNET & BIMATHNET ARCHITECTURES ----
    s = new_slide(prs, "Sequence Recognition: 1D Rec-RetNet vs 2D BiMathNet v3", "Matching model inductive bias to 1D monotonic text vs 2D hierarchical equations", "Part II • Recognition Models")
    add_img(s, f"{FIG_DIR}/fig06_rec_vs_math.png", 0.55, 1.48, w=12.2)
    add_card(s, 0.55, 5.95, 12.2, 1.05, "Why Both Models Stay Under 2.7 MB Combined", [
        "Rec-RetNet replaces O(T^2) attention with linear-time RetNet retention (597.8 KB); BiMathNet v3 uses dynamic 2D sin/cos positional embeddings (no fixed-width table!) allowing W_max=576 wide equations in 2.07 MB.",
    ], accent=CYAN, body_pt=11.3)

    # ---- SLIDE 12: BIMATHNET V3 WIDE EQUATIONS & VINTAGE MATH ----
    s = new_slide(prs, "BiMathNet v3: Solving Wide arXiv & Vintage Scan Math", "Why BiMathNet v2 failed on wide formulas (183% CER) and how v3 closed the gap", "Part II • Math Upgrade")
    add_card(s, 0.55, 1.5, 5.95, 5.3, "Diagnosing BiMathNet v2 Bottlenecks", [
        "v2 was trained strictly on W <= 384 narrow formulas (~150-200 DPI): on real wide UniMER (W <= 576), v2 hit 183.28% CER (3.8% cEM) due to out-of-distribution column positions!",
        "On vintage serif/Times/Palatino integrals (old_scans_math style), v2 hit 65.93% CER (1.2% cEM).",
        "Simply raising runtime W_max to 576 on v2 without retraining *hurt* Dev arxiv_math (42.5 -> 35.0) — proving the need for wide training data.",
    ], accent=PINK, body_pt=12)
    add_card(s, 6.8, 1.5, 5.95, 5.3, "BiMathNet v3 3-Stage Local Recipe (940MX 4 GB)", [
        "Architecture: Kept D=384, L=6, V=512 (2.07 MB -> total stack 2.83 MB < 3 MB) so we warm-start from 50k-step v2_grpo.",
        "Stage 1 SFT (2,400 steps): 48% UniMER (W<=576) + 30% vintage pdflatex + 22% math_train -> UniMER 183.3% -> 27.9%, vintage 65.9% -> 0.0%.",
        "Stage 1b Balanced SFT (1,200 steps): 48% math_train + selective KL anchor ONLY on clean math_train -> joint CER 11.16%.",
        "Stage 2 GRPO + 0.15x SFT Anchor (300 steps): joint CER 10.60%, UniMER 24.50% (46.2% cEM), m_scan 10.15%, Dev arxiv_math 42.5 -> 50.0!",
    ], accent=GREEN, body_pt=11.8)

    # ---- SLIDE 13: 1-BIT QUANTIZATION & AVX2 KERNELS ----
    s = new_slide(prs, "1-Bit W1A8 Quantization, STE & Pure C++20 AVX2 Kernels", "Achieving 8x weight compression and CPU-only speed with zero Python dependencies", "Part II • Quantization")
    add_img(s, f"{FIG_DIR}/fig07_quantization_ste.png", 0.55, 1.48, w=12.2)
    add_card(s, 0.55, 5.95, 12.2, 1.05, "Custom .binn Binary Format (src/core/model_file.cpp)", [
        "Flat 8-byte-aligned directory + CRC32 checksum + JSON metadata + packed BIT1/I8/F32 tensors; loads entire 3-model stack in < 50 ms on CPU.",
    ], accent=AMBER, body_pt=11.3)

    # ---- SLIDE 14: LOSS FUNCTIONS PART 1 ----
    s = new_slide(prs, "Loss Functions (Part 1): Supervised Objectives", "Exact mathematical objectives for CTC text, dense layout segmentation, and 2D LaTeX", "Part III • Loss Functions")
    add_formula_box(s, 0.55, 1.48, 12.2, 1.65,
                    "1. CTC + Auxiliary Script Loss (Rec-RetNet — research/train_13lang.py)",
                    "L_rec  =  - log sum_{pi in B^-1(y)} prod_{t=1..T} p_theta(pi_t | x)   +   lambda_s * CE(s_hat, s_script)",
                    "Marginalizes over all valid monotonic frame-to-char paths (blank collapse) without character bounding boxes; script CE trains the 13-language router.", accent=GREEN)
    add_formula_box(s, 0.55, 3.32, 12.2, 1.75,
                    "2. Channel-Masked Weighted BCE + Soft Dice Loss (PageNet-Multi — research/train_pagenet_multi.py)",
                    "L_page = sum_c m_c * BCE_w(z_c, y_c) / sum m_c   +   sum_c m_c * (1 - (2*sum(p_c*y_c)+1)/(sum p_c + sum y_c + 1)) / sum m_c",
                    "pos_w = [2.0, 1.5, 4.0, 5.0, 3.0, 5.0, 5.0, 3.0] prevents sparse classes (headings, math, tgrid) from collapsing; m_c masks unannotated DocLayNet channels.", accent=PURPLE)
    add_formula_box(s, 0.55, 5.26, 12.2, 1.55,
                    "3. Autoregressive Teacher-Forced Cross-Entropy (BiMathNet — research/train_math.py)",
                    "L_SFT  =  - (1 / |T|) * sum_{t=1..|T|} log p_theta(y_t | y_{<t}, Enc_2D(I))",
                    "Parallel causal-masked training over 512 LaTeX tokens (ignore_index=<pad>); fast convergence but suffers from exposure bias & repetition loops without GRPO.", accent=PINK)

    # ---- SLIDE 15: LOSS FUNCTIONS PART 2 (FROZEN-BN + KL ANCHOR) ----
    s = new_slide(prs, "Loss Functions (Part 2): Frozen-BN & Selective KL-Anchoring", "Critical 1-bit domain adaptation discovery that stopped catastrophic forgetting", "Part III • Loss Functions")
    add_formula_box(s, 0.55, 1.48, 12.2, 1.55,
                    "Selective KL-Anchored Adaptation (train_13lang.py & train_math_v3.py)",
                    "L_adapt  =  L_task(x, y)   +   lambda_KL * I[in-domain(x)] * D_KL( p_theta(. | x)  ||  p_ref(. | x) )",
                    "With ALL BatchNorm layers frozen in eval() mode and gentle latent binary learning rate (lrL <= 2.6e-3).", accent=CYAN)
    add_card(s, 0.55, 3.25, 5.95, 3.65, "Why Naive 1-Bit Fine-Tuning Fails", [
        "In 1-bit STE networks, weights near 0 flip sign (+1 <-> -1) on small gradient updates.",
        "Updating BatchNorm running stats on a new domain (cursive or UniMER) shifts pre-activation distributions across every layer.",
        "Observed failure: Unfrozen-BN cursive SFT spiked val13 CER from 5.58% -> 27.54% immediately!",
        "Similarly, AdaBN recalibration on v10_cursive hurt val13 (5.29% -> 5.45%) and old_scans_val (3.13% -> 3.72%), so we rejected it.",
    ], accent=AMBER, body_pt=11.8)
    add_card(s, 6.8, 3.25, 5.95, 3.65, "Why Selective KL-Anchoring Wins", [
        "Freezing BN + anchoring non-cursive batches (lambda=0.35) cut cursive_val CER 66.0% -> 31.95% WHILE improving val13 (5.58% -> 5.29%) and Mozhi (89.2% -> 91.0%)!",
        "Crucial nuance in BiMathNet v3: NEVER KL-anchor OOD UniMER batches to v2 (which had 183% CER on UniMER)!",
        "Anchoring ONLY clean math_train batches to v2 freed UniMER (27.9% -> 24.5%) while pulling m_clean down (25.1% -> 7.6%).",
    ], accent=GREEN, body_pt=11.8)

    # ---- SLIDE 16: LOSS FUNCTIONS PART 3 (GRPO RL) ----
    s = new_slide(prs, "Loss Functions (Part 3): GRPO RL + 0.15x SFT Anchor", "Directly optimizing discrete OCR & canonical LaTeX Exact Match without a critic model", "Part III • Reinforcement Learning")
    add_img(s, f"{FIG_DIR}/fig08_losses_grpo.png", 0.55, 1.48, w=12.2)
    add_card(s, 0.55, 6.02, 12.2, 0.98, "Why GRPO Fits a 4 GB Laptop GPU", [
        "Unlike PPO, GRPO needs NO separate value/critic network — group mean/std across G=4..8 parallel rollouts forms the baseline, directly cutting exposure bias and repetition loops on 940MX 4 GB.",
    ], accent=PINK, body_pt=11.2)

    # ---- SLIDE 17: DECODING & LANGUAGE MODELING ----
    s = new_slide(prs, "Decoding & Language Modeling Techniques", "Fixing multi-character drops/splits in C++20 without slowing CPU inference", "Part IV • Decoding")
    add_img(s, f"{FIG_DIR}/fig09_ctc_beam.png", 0.55, 1.48, w=12.2)
    add_card(s, 0.55, 5.92, 12.2, 1.08, "Autoregressive Math Decoding & Page-Level Script Cleanup", [
        "BiMathNet runs KV-cached Beam=3 (length norm alpha=0.65) with 1/2/3-gram repetition-loop pruning. On scanned pages with >=70% English lines, stray Indic-misfired lines auto-redecode under 'en' script mask.",
    ], accent=GREEN, body_pt=11.2)

    # ---- SLIDE 18: STRUCTURAL PARSING & EMITTERS ----
    s = new_slide(prs, "Structural Document Parsing & Multi-Format Emission", "Reconstructing multi-column flow, tables, headers/footers, and KaTeX Markdown", "Part IV • Structural Parsing")
    add_card(s, 0.55, 1.5, 5.95, 5.3, "Reading Order & Multi-Column Flow", [
        "PageNet ch=7 detects page-spanning vertical column gutters and splits bridging lines cleanly.",
        "flow_link_order (src/structure/reading_order.cpp) builds banded 2D reading order: reads top-to-bottom within each column before crossing gutters.",
        "Multi-page running header/footer deduplication (tag_multipage_furniture) identifies repeated top/bottom bands across multi-page books.",
        "Soft de-hyphenation rejoins split English words across line breaks cleanly.",
    ], accent=CYAN, body_pt=12)
    add_card(s, 6.8, 1.5, 5.95, 5.3, "Table Reconstruction & Emitters", [
        "extract_page_tables (src/structure/table_detect.cpp) clusters horizontal cell spans, strips sibling prose columns next to inset tables, and merges wrapped label continuation rows.",
        "Grid Fill-Density Guard: requires >= 33% fill for 4-col and >= 25% fill for 5+ col tables — stops scattered handwriting & matrices (P_{XY}) from becoming fake tables.",
        "interleave_page_tables reinserts Markdown tables at their exact vertical y0 position.",
        "Emitters (src/emit/emitters.cpp) export clean Markdown (with $$...$$ KaTeX), LaTeX (.tex), or structured JSON.",
    ], accent=AMBER, body_pt=12)

    # ---- SLIDE 19: REAL TRAINING SAMPLES PART 1 (TEXT & CURSIVE) ----
    s = new_slide(prs, "Real Training Data Samples (Part 1): Text, Indic, Tables & Cursive", "Actual crops extracted directly from our training memmaps (research/data/*.bin)", "Part V • Training Data")
    add_img(s, f"{FIG_DIR}/fig10_samples_text.png", 0.55, 1.45, w=12.2)

    # ---- SLIDE 20: REAL TRAINING SAMPLES PART 2 (MATH & DEGRADATION) ----
    s = new_slide(prs, "Real Training Data Samples (Part 2): Wide UniMER, Vintage & GPU Aug", "Wide W<=576 UniMER formulas, pdflatex vintage integrals, and old_scans_math degradation", "Part V • Training Data")
    add_img(s, f"{FIG_DIR}/fig11_samples_math_deg.png", 0.55, 1.45, w=12.2)

    # ---- SLIDE 21: COMPLETE DATASET INVENTORY ----
    s = new_slide(prs, "Complete 100% Leak-Free Training Data Inventory", "Every training corpus is strictly disjoint from Mozhi test, olmOCR-bench, and ParseBench-2", "Part V • Training Data")
    add_table(s, 0.55, 1.48, 12.2, 4.7,
              ["Model", "Dataset Split", "Train / Val Samples", "Data Source & Role"],
              [
                  ["Rec-RetNet v10", "train13_v2 / val13", "13-lang base / 2,600", "Printed & scanned multi-font English + 12 Indic scripts"],
                  ["Rec-RetNet v10", "mozhi_train", "Official train splits", "Real Indic book word crops (hi, bn, te, kn; ta/ml 0-shot)"],
                  ["Rec-RetNet v10", "old_scans_train / val", "~50,000 / 800", "Historical degraded serif, typewriter & aged paper scans"],
                  ["Rec-RetNet v10", "fin_tables_train", "~40,000", "Financial/scientific table cells, currency & decimals"],
                  ["Rec-RetNet v10", "cursive_train / val", "13,727 / 1,083", "Real IAM + Bentham + jhofff + Z003 cursive handwriting"],
                  ["PageNet v4", "pages_multi_v3", "1,200 / 120", "Synthetic multi-col, table, math, tgrid & gutter (8 ch)"],
                  ["PageNet v4", "doclaynet_train / val", "4,700 / 650", "Real DocLayNet-v1.2 (5 collections, bitpacked masks)"],
                  ["BiMathNet v3", "math_train / val", "44,914 / 2,000", "linxy/LaTeX_OCR + OleehyO/latex-formulas (H=64)"],
                  ["BiMathNet v3", "unimer_train / val", "24,000 / 800", "Real alephpi/UniMER-Train up to W_max=576 (4,149 wide)"],
                  ["BiMathNet v3", "vintage_train / val", "5,600 / 400", "Local pdflatex+dvipng (CM/Times/Palatino) integrals & ODEs"],
              ], font_pt=10.0)
    add_card(s, 0.55, 6.25, 12.2, 0.78, "Local PC Engineering Discipline (NVIDIA GeForce 940MX 4 GB, ~7 GB Free Disk)", [
        "Streamed 1 Parquet shard at a time (deleted immediately), packed uint8 memmaps & bitpacked masks, and enforced 93°C/80°C GPU thermal guard.",
    ], accent=CYAN, body_pt=10.8)

    # ---- SLIDE 22: TRAINING PROGRESSION & ABLATIONS ----
    s = new_slide(prs, "Quantitative Training Progression & Empirical Ablations", "Every upgrade validated on held-out splits before updating production .binn symlinks", "Part V • Results")
    add_img(s, f"{FIG_DIR}/fig12_training_curves.png", 0.55, 1.48, w=12.2)
    add_card(s, 0.55, 5.92, 12.2, 1.08, "Disciplined A/B Findings", [
        "1) 200 DPI beat 260 DPI on Dev arxiv_math (50.0 vs 47.5); 2) W_max=576 helped ONLY after training v3 on wide UniMER; 3) Selective KL-anchor on math_train only recovered m_clean without hurting UniMER; 4) Rejecting AdaBN preserved v10_cursive val13=5.29%.",
    ], accent=AMBER, body_pt=10.8)

    # ---- SLIDE 23: PUBLIC BENCHMARKS (MOZHI + OLMOCR + PARSEBENCH) ----
    comb = 0.5 * (dev["binn_overall"] + bld["binn_overall"])
    s = new_slide(prs, "Verified Public Benchmarks: Mozhi, olmOCR-bench & ParseBench-2",
                  f"Dev olmOCR: {dev['binn_overall']:.1f}  |  Blind Unseen: {bld['binn_overall']:.1f}  |  Combined: {comb:.1f}  |  Mozhi 4-Lang: 95.25%  |  ParseBench-2: 45.7 F1",
                  "Part V • Public Benchmarks")
    add_img(s, "docs/benchmark_comparison.png", 0.45, 1.48, w=12.4)
    add_table(s, 0.55, 5.58, 12.2, 1.42,
              ["Benchmark", "Headers/HF", "Long Tiny", "Multi-Col", "Tables", "ArXiv Math", "Old Scans", "Old Math", "Overall"],
              [
                  ["olmOCR Dev (70 PDFs)", f"{dev['categories']['headers_footers']['binn']:.1f}",
                   f"{dev['categories']['long_tiny_text']['binn']:.1f}", f"{dev['categories']['multi_column']['binn']:.1f}",
                   f"{dev['categories']['tables']['binn']:.1f}", f"{dev['categories']['arxiv_math']['binn']:.1f}",
                   f"{dev['categories']['old_scans']['binn']:.1f}", f"{dev['categories']['old_scans_math']['binn']:.1f}",
                   f"{dev['binn_overall']:.1f}"],
                  ["olmOCR Blind (70 PDFs)", f"{bld['categories']['headers_footers']['binn']:.1f}",
                   f"{bld['categories']['long_tiny_text']['binn']:.1f}", f"{bld['categories']['multi_column']['binn']:.1f}",
                   f"{bld['categories']['tables']['binn']:.1f}", f"{bld['categories']['arxiv_math']['binn']:.1f}",
                   f"{bld['categories']['old_scans']['binn']:.1f}", f"{bld['categories']['old_scans_math']['binn']:.1f}",
                   f"{bld['binn_overall']:.1f}"],
              ], font_pt=9.8)

    # ---- SLIDE 24: PRODUCTION DEPLOYMENT & ROADMAP ----
    s = new_slide(prs, "Production C++20 Deployment & Next Research Frontier", "Running locally today at http://127.0.0.1:8080 with 4/4 passing CTest", "Part V • Conclusion")
    add_img(s, "docs/size_vs_accuracy.png", 0.55, 1.48, w=6.8)
    add_card(s, 7.55, 1.48, 5.2, 2.55, "Production System Highlights", [
        "Single native binary (binnocr-server) with 2-level page/line threadpool.",
        "Live drag-and-drop Web UI with real-time KaTeX math rendering.",
        "CTest 4/4 passing (kernels, text, recognizer, parser) in 0.55s.",
        "Beats Tesseract 5 (~150 MB) on Mozhi 4-trained Indic (+2.65%) in 598 KB.",
    ], accent=GREEN, body_pt=11.0)
    add_card(s, 7.55, 4.2, 5.2, 2.65, "Next High-Impact Frontier", [
        "Ruled-paper line removal & ±5° deskew for 1914 archival cursive letters.",
        "Inline math cropping on born-digital bold vector formulas (pg.inline_math).",
        "Cross-attention K/V pre-caching optimization for 3x faster CPU math.",
        "Larger multi-collection DocLayNet + scientific Formula val splits.",
    ], accent=CYAN, body_pt=11.0)

    os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True)
    prs.save(OUT_PPTX)
    mb = os.path.getsize(OUT_PPTX) / 1e6
    print(f"Saved {OUT_PPTX} ({len(prs.slides)} slides, {mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    build()
