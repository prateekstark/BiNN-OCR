"""Generate 12 high-DPI diagrams and real dataset sample figures for the BiNN-OCR PowerPoint deck."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = "docs/pptx_figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
BG = "#0f172a"
PANEL = "#1e293b"
FG = "#f8fafc"
MUTED = "#cbd5e1"
CYAN = "#38bdf8"
GREEN = "#34d399"
AMBER = "#fbbf24"
PURPLE = "#a78bfa"
PINK = "#f472b6"
RED = "#f87171"


def rbox(ax, x, y, w, h, title, sub="", fc=PANEL, ec=CYAN, tc=FG, tfs=10, sfs=8.0, lw=1.8):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.0",
                       facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", color=tc, fontsize=tfs, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", color=MUTED, fontsize=sfs)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", color=tc, fontsize=tfs, fontweight="bold")


def arr(ax, x0, y0, x1, y1, col="#94a3b8", rad=0.0, lw=1.7):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.50",
                                connectionstyle=f"arc3,rad={rad}", color=col, lw=lw))


def fig01_pipeline():
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=180)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
    ax.text(50, 47.5, "End-to-End Multilingual OCR & Document Parsing Pipeline (BiNN-OCR)",
            ha="center", va="center", color=FG, fontsize=13.5, fontweight="bold")
    rbox(ax, 1.5, 19, 13, 12, "1. Ingestion", "PDF / Scan /\nPhone Photo", fc="#172554", ec=FG, tfs=9.5, sfs=8)
    rbox(ax, 18, 32, 18, 11, "2a. Born-Digital Path", "pdftotext -bbox-layout\nCMap/PUA check\nUnicode->LaTeX + EqTag", fc="#172554", ec="#60a5fa", tfs=9.2, sfs=7.6)
    rbox(ax, 18, 6, 18, 19, "2b. Visual Scan Path", "Auto-Rotate (90/270)\nDeskew (±3.5 deg)\nPageNet-Multi v4 (186 KB)\n8 Dense Layout Heads", fc="#1e1b4b", ec=PURPLE, tfs=9.2, sfs=7.6)
    rbox(ax, 40.5, 25, 19, 14, "3a. 1D Text OCR", "Sauvola + Line Detect\nRec-RetNet v19 (1,494 KB)\n13 Scripts + Cursive\nK=8 CTC Beam + Trie LM", fc="#064e3b", ec=GREEN, tfs=9.2, sfs=7.5)
    rbox(ax, 40.5, 6, 19, 14, "3b. 2D Math OCR", "BiMathNet v7 (2.17 MB)\n2D CNN + 6L Transformer\nW_max=576, V=512\nKV-Cached Beam=3", fc="#3b0764", ec=PINK, tfs=9.2, sfs=7.5)
    rbox(ax, 64, 14, 16.5, 23, "4. Structural Parse", "Multi-Col Gutter Split\nBanded 2D Order\nTable Grid & Density\nHeader/Footer Dedup\nSoft De-Hyphenation", fc=PANEL, ec=AMBER, tfs=9.2, sfs=7.6)
    rbox(ax, 84.5, 16, 14, 19, "5. Emitters", "Markdown\n(KaTeX Math)\n\nLaTeX (.tex)\nJSON IR", fc="#0c4a6e", ec=CYAN, tfs=9.5, sfs=8.0)

    arr(ax, 15, 27, 17.5, 36, "#60a5fa")
    arr(ax, 15, 22, 17.5, 16, PURPLE)
    arr(ax, 36.5, 39.5, 63.5, 33, "#60a5fa", rad=-0.10)
    arr(ax, 36.5, 34, 40.0, 14, PINK, rad=0.12)
    arr(ax, 36.5, 19, 40.0, 31, GREEN)
    arr(ax, 36.5, 12, 40.0, 12, PINK)
    arr(ax, 60.0, 31, 63.5, 28, GREEN)
    arr(ax, 60.0, 13, 63.5, 20, PINK)
    arr(ax, 81.0, 25.5, 84.0, 25.5, CYAN)
    ax.text(50, 1.8, "Pure C++20 + AVX2 Production Runtime  •  4.98 MB Total 4-Model 1-Bit Stack  •  Zero Python / Zero GPU",
            ha="center", va="center", color="#94a3b8", fontsize=8.8)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig01_pipeline.png", dpi=180, facecolor=BG); plt.close()


def fig02_tokenization():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(PANEL); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax = axes[0]
    ax.text(50, 92, "A. Multilingual Text Tokenization (Rec-RetNet, V=932)", ha="center", color=GREEN, fontsize=11, fontweight="bold")
    rbox(ax, 5, 68, 90, 16, "Why BPE Fails Visual CTC", "Subword BPE breaks left-to-right frame alignment & bloats V > 10,000", fc="#450a0a", ec=RED, tfs=9.5, sfs=8.0)
    rbox(ax, 5, 44, 90, 18, "Unicode NFC + Character-Level CTC (13 Scripts)", "Token 0 = <blank> | Tokens 1..723 = Latin + 12 Indic Unicode Blocks\nNFC canonicalizes nukta/matra ordering before training & eval", fc="#064e3b", ec=GREEN, tfs=9.5, sfs=7.8)
    rbox(ax, 5, 10, 42, 26, "Indic Abugida Cluster", "Consonant + Virama + Matra\nVisual order != Logical order\nCNN+RetNet learns full context", fc="#172554", ec=CYAN, tfs=9.0, sfs=7.6)
    rbox(ax, 53, 10, 42, 26, "Script-Masked Decoding", "13-class Script Head picks lang\nMasks invalid Unicode blocks\nEliminates cross-script noise", fc="#1e1b4b", ec=PURPLE, tfs=9.0, sfs=7.6)
    arr(ax, 47.5, 23, 52.5, 23, CYAN)

    ax = axes[1]
    ax.text(50, 92, "B. 2D LaTeX Math Tokenization (BiMathNet, V=512)", ha="center", color=PINK, fontsize=11, fontweight="bold")
    rbox(ax, 5, 68, 90, 16, "Regex Structural Tokenizer", r"Regex:  \\[a-zA-Z]+  |  \\[^a-zA-Z\s]  |  [^\s]", fc="#3b0764", ec=PINK, tfs=9.5, sfs=8.5)
    toks = [r"<bos>", r"\int", "_", "{", "0", "}", "^", "{", r"\infty", "}", r"\frac", "{", "dx", "}", "{", "x^2", "}", r"<eos>"]
    x = 4
    y = 48
    for i, t in enumerate(toks):
        w = max(7.5, len(t) * 2.4 + 2.5)
        if x + w > 96:
            x = 4; y -= 14
        col = AMBER if t.startswith("\\") else (CYAN if t in ("<bos>", "<eos>") else "#475569")
        rbox(ax, x, y, w, 10, t, fc="#0f172a", ec=col, tfs=8.0, lw=1.3)
        x += w + 1.5
    rbox(ax, 5, 10, 90, 16, "Why Atomic LaTeX Tokens Win", "Single step per command (\\frac, \\sum, \\mathbb) -> 3x shorter sequences,\nfewer autoregressive exposure errors, compact 512-row INT8 head", fc="#0c4a6e", ec=CYAN, tfs=9.2, sfs=7.8)
    plt.tight_layout(pad=1.0); plt.savefig(f"{OUT}/fig02_tokenization.png", dpi=180, facecolor=BG); plt.close()


def fig03_preprocessing():
    fig, ax = plt.subplots(figsize=(12.2, 4.4), dpi=180)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
    ax.text(50, 41.2, "Scanned Image & Archival Preprocessing Pipeline (line_detect.cpp & math_rec.cpp)",
            ha="center", color=FG, fontsize=12.5, fontweight="bold")
    steps = [
        ("1. Auto-Rotate", "Compare row vs col\nprojection variance\nScore 90° CCW vs CW\nusing top-3 OCR conf", "#172554", CYAN),
        ("2. Deskew (±3.5°)", "4x downsampled ink\nSweep 0.25° steps\nMaximize Σ H(y)²\nBilinear rotate (<3ms)", "#1e1b4b", PURPLE),
        ("3. Archival Scale", "w < 1000 -> ds=1\n1000..3199 -> ds=2\nw >= 3200 -> ds=(w+400)/1100\nTable ROI tds=w/1400", "#064e3b", GREEN),
        ("4. Sauvola + Smear", "Local mean/std window\nErase thin ruled lines\nHorizontal RLSA smear\nRow valley split (0.10/0.05)", "#422006", AMBER),
        ("5. Paper-to-White", "3.3% fg / 80% bg\nhistogram quantiles\nStretch yellowed scan\nto pure 255 white", "#3b0764", PINK),
    ]
    for i, (t, s, fc, ec) in enumerate(steps):
        x = 1.8 + i * 19.6
        rbox(ax, x, 10, 17.6, 25, t, s, fc=fc, ec=ec, tfs=9.5, sfs=7.6)
        if i < len(steps) - 1:
            arr(ax, x + 18.0, 22.5, x + 19.3, 22.5, FG)
    ax.text(50, 4.0, "Real impact: Archival scaling + PageNet v4 cut 4675×6046 old_scans/1.pdf from 1,075 noise boxes & 9 fake tables down to 38 clean lines & 0 tables.",
            ha="center", color=AMBER, fontsize=8.8, fontweight="bold")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig03_preprocessing.png", dpi=180, facecolor=BG); plt.close()


def fig04_pagenet_unet():
    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=180)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
    ax.text(50, 47.2, "PageNet-Multi v4: 1-Bit Shared-Backbone U-Net (base=32, 186 KB Packed, 8 Heads)",
            ha="center", color=FG, fontsize=12.5, fontweight="bold")
    # Encoder
    rbox(ax, 2, 33, 12, 9, "Input\n512×704×1", fc="#172554", ec=FG, tfs=8.5)
    rbox(ax, 16, 33, 12, 9, "Stem + E1\n256×352×32", fc="#1e1b4b", ec=CYAN, tfs=8.5)
    rbox(ax, 22, 21, 12, 9, "E2 (1-bit)\n128×176×64", fc="#1e1b4b", ec=CYAN, tfs=8.5)
    rbox(ax, 28, 10, 12, 9, "E3 (1-bit)\n64×88×128", fc="#1e1b4b", ec=CYAN, tfs=8.5)
    rbox(ax, 42, 3, 14, 9, "Bottleneck E4\n32×44×192", fc="#3b0764", ec=PINK, tfs=8.5)
    # Decoder
    rbox(ax, 58, 10, 12, 9, "U3 (1-bit)\n64×88×128", fc="#064e3b", ec=GREEN, tfs=8.5)
    rbox(ax, 64, 21, 12, 9, "U2 (1-bit)\n128×176×64", fc="#064e3b", ec=GREEN, tfs=8.5)
    rbox(ax, 70, 33, 12, 9, "U1 + 1×1 Head\n256×352×8", fc="#064e3b", ec=GREEN, tfs=8.5)
    # Heads
    heads = "0: line_core (syn)\n1: line_full (syn)\n2: heading (DL+syn)\n3: header/footer (DL+syn)\n4: table_region (DL+syn)\n5: table_grid (syn)\n6: display_math (DL+syn)\n7: col_gutter (syn)"
    rbox(ax, 84.5, 11, 14.5, 31, "8 Output Heads", heads, fc=PANEL, ec=AMBER, tfs=8.8, sfs=7.2)

    arr(ax, 14.4, 37.5, 15.6, 37.5, CYAN)
    arr(ax, 22, 32.6, 25, 30.4, CYAN)
    arr(ax, 28, 20.6, 31, 19.4, CYAN)
    arr(ax, 38, 10.0, 42, 7.5, PINK)
    arr(ax, 56.4, 7.5, 60, 10.0, GREEN)
    arr(ax, 66, 19.4, 68, 20.6, GREEN)
    arr(ax, 72, 30.4, 74, 32.6, GREEN)
    arr(ax, 82.4, 37.5, 84.2, 33.0, AMBER)
    # Skip connections
    arr(ax, 28.4, 37.5, 69.6, 37.5, "#94a3b8", lw=1.2)
    arr(ax, 34.4, 25.5, 63.6, 25.5, "#94a3b8", lw=1.2)
    arr(ax, 40.4, 14.5, 57.6, 14.5, "#94a3b8", lw=1.2)
    ax.text(49, 39.0, "Skip Connections (Bilinear Upsample + Concat)", ha="center", color="#94a3b8", fontsize=8.0)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig04_pagenet_unet.png", dpi=180, facecolor=BG); plt.close()


def fig05_doclaynet_real():
    fig = plt.figure(figsize=(12.2, 4.8), dpi=180)
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.18)
    d = np.load("research/data/doclaynet_val.npz")
    imgs = d["img"]
    msks = np.unpackbits(d["mask_pk"], axis=-1)[..., :256]
    # Pick 2 visually interesting real pages that contain tables + headings + headers/footers
    picks = []
    for i in range(len(imgs)):
        if msks[i, 4].sum() > 2500 and msks[i, 2].sum() > 300 and msks[i, 3].sum() > 150:
            picks.append(i)
            if len(picks) == 2:
                break
    if len(picks) < 2:
        picks = [0, 1]

    for k, idx in enumerate(picks):
        ax = fig.add_subplot(gs[0, k])
        im = imgs[idx]
        rgb = np.stack([im, im, im], axis=-1).astype(np.float32) / 255.0
        # Upsample 2x mask to 704x512
        m = np.repeat(np.repeat(msks[idx], 2, axis=1), 2, axis=2)
        # Overlay: Table=cyan, Heading=amber, Header/Footer=pink
        for ch, col in [(4, np.array([0.22, 0.74, 0.97])), (2, np.array([0.98, 0.75, 0.14])), (3, np.array([0.96, 0.45, 0.71]))]:
            mask2d = m[ch] > 0
            rgb[mask2d] = rgb[mask2d] * 0.55 + col * 0.45
        ax.imshow(np.clip(rgb, 0, 1))
        ax.set_title(f"Real DocLayNet Page #{idx}\n(Cyan=Table, Gold=Head, Pink=H/F)", color=FG, fontsize=8.8, fontweight="bold")
        ax.axis("off")

    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor(PANEL)
    cats = ["Headings\n(ch=2)", "Header/Footer\n(ch=3)", "Tables\n(ch=4)", "3-Class\nMean"]
    v3 = [30.8, 27.9, 34.8, 31.2]
    v4 = [46.1, 29.4, 57.4, 44.3]
    x = np.arange(len(cats)); w = 0.36
    b1 = ax.bar(x - w / 2, v3, w, color="#64748b", label="PageNet v3 (Synthetic-Only)")
    b2 = ax.bar(x + w / 2, v4, w, color=GREEN, label="PageNet v4 (+4,700 DocLayNet)")
    for b, v in zip(b2, v4):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", color=FG, fontsize=8.2, fontweight="bold")
    for b, v in zip(b1, v3):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", color=MUTED, fontsize=7.6)
    ax.set_xticks(x); ax.set_xticklabels(cats, color=MUTED, fontsize=8.5)
    ax.set_ylim(0, 72); ax.set_ylabel("Held-Out DocLayNet IoU (%)", color=FG, fontsize=9)
    ax.set_title("Real DocLayNet Val (650 Unseen Pages)", color=FG, fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle=":", color="#475569", alpha=0.5)
    ax.tick_params(colors=MUTED); ax.legend(loc="upper left", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig05_doclaynet_real.png", dpi=180, facecolor=BG); plt.close()


def fig06_rec_vs_math():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=180)
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(PANEL); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax = axes[0]
    ax.text(50, 93, "Rec-RetNet v19 (1,494 KB) — 1D Text & Cursive", ha="center", color=GREEN, fontsize=10.8, fontweight="bold")
    rbox(ax, 10, 76, 80, 11, "Line Crop: (1, 32, W)", "Variable width, grayscale ink", fc="#172554", ec=FG, tfs=9, sfs=7.5)
    rbox(ax, 10, 58, 80, 13, "1-Bit W1A8 CNN Encoder", "Height 32 -> 1, Width stride = 4\nExtracts (T=W/4, D=384) sequence", fc="#064e3b", ec=GREEN, tfs=9, sfs=7.5)
    rbox(ax, 10, 39, 80, 13, "1-Bit RetNet Sequence Mixer", "Multi-scale exponential retention\nO(T) linear-time CPU recurrence", fc="#064e3b", ec=CYAN, tfs=9, sfs=7.5)
    rbox(ax, 6, 12, 42, 18, "INT8 CTC Head", "Logits (T, 932)\n13 scripts + Latin\nK=8 Beam + Trie", fc="#0c4a6e", ec=CYAN, tfs=8.8, sfs=7.4)
    rbox(ax, 52, 12, 42, 18, "Script Classifier", "Pooled -> 13 langs\nMasks invalid blocks\nEliminates misfires", fc="#422006", ec=AMBER, tfs=8.8, sfs=7.4)
    arr(ax, 50, 75.5, 50, 71.5, FG); arr(ax, 50, 57.5, 50, 52.5, GREEN)
    arr(ax, 35, 38.5, 27, 30.5, CYAN); arr(ax, 65, 38.5, 73, 30.5, AMBER)

    ax = axes[1]
    ax.text(50, 93, "BiMathNet v7 (2.17 MB) — 2D Vision-to-LaTeX", ha="center", color=PINK, fontsize=10.8, fontweight="bold")
    rbox(ax, 10, 76, 80, 11, "2D Formula Crop: (1, 64, W <= 576)", "Paper-to-white norm + tight crop", fc="#172554", ec=FG, tfs=9, sfs=7.5)
    rbox(ax, 10, 57, 80, 14, "1-Bit 2D CNN Encoder (6 BinBlock2d)", "Downsamples (64, W) -> (4, W/8, D=384)\n+ Dynamic 2D Sinusoidal Pos Enc + LayerNorm", fc="#3b0764", ec=PINK, tfs=9, sfs=7.5)
    rbox(ax, 10, 34, 80, 17, "6-Layer 1-Bit Transformer Decoder", "D=384, L=6, heads=6 (all 1-bit linear)\nCausal Self-Attn -> 2D Visual Cross-Attn -> FFN\nPrecomputed Cross-KV + Self-KV Cache", fc="#1e1b4b", ec=PURPLE, tfs=9, sfs=7.4)
    rbox(ax, 10, 12, 80, 14, "INT8 LM Head (V=512) + Beam=3", "Length-norm score logp / (L+1)^0.65\n1/2/3-gram repetition-loop guard", fc="#0c4a6e", ec=CYAN, tfs=9, sfs=7.5)
    arr(ax, 50, 75.5, 50, 71.5, FG); arr(ax, 50, 56.5, 50, 51.5, PINK); arr(ax, 50, 33.5, 50, 26.5, PURPLE)
    plt.tight_layout(pad=1.0); plt.savefig(f"{OUT}/fig06_rec_vs_math.png", dpi=180, facecolor=BG); plt.close()


def fig07_quantization_ste():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(BG)

    ax = axes[0]; ax.set_facecolor(PANEL); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(50, 93, "1-Bit W1A8 STE Training & C++20 AVX2 Inference", ha="center", color=CYAN, fontsize=11, fontweight="bold")
    rbox(ax, 4, 65, 42, 20, "Forward Pass (PyTorch)", "w_b = alpha * sign(w)\n8x smaller weights (1 bit/wt)\nActivations quant -> uint8", fc="#064e3b", ec=GREEN, tfs=9.2, sfs=7.8)
    rbox(ax, 54, 65, 42, 20, "Backward Pass (STE)", "d(sign)/dw = 0 almost everywhere\nSTE passes gradient straight through\nLatent w clamped to [-1, +1]", fc="#3b0764", ec=PINK, tfs=9.2, sfs=7.8)
    rbox(ax, 4, 36, 92, 21, "Export to Flat .binn Format (CRC32 Verified)", "Pack 8 binary weights/byte (DTYPE_BIT1)  |  Fold alpha + BatchNorm into (scale, bias)\nSensitive Stem / Embedding / Head stored as per-channel INT8", fc="#172554", ec=CYAN, tfs=9.2, sfs=7.8)
    rbox(ax, 4, 8, 92, 21, "Pure C++20 AVX2 Kernel (w1a8)", "Zero FP32 multiplies in inner loop: signed byte panels + uint8 activations\ny_o = scale_o * (x_step * sum(w_b * x_q) + x_min * sum(w_b)) + bias_o", fc="#422006", ec=AMBER, tfs=9.2, sfs=7.8)
    arr(ax, 46.5, 75, 53.5, 75, FG); arr(ax, 50, 64.5, 50, 57.5, CYAN); arr(ax, 50, 35.5, 50, 29.5, AMBER)

    ax = axes[1]; ax.set_facecolor(PANEL)
    labels = ["BiMathNet v7\n(2.17 MB)", "Rec-RetNet v19\n(1.49 MB)", "Indic letters\n(0.66 MB)", "TableNet\n(0.47 MB)", "PageNet v4\n(0.19 MB)"]
    sizes = [2.17, 1.49, 0.66, 0.47, 0.19]
    cols = [PINK, GREEN, AMBER, CYAN, PURPLE]
    y = np.arange(len(labels))
    bars = ax.barh(y, sizes, color=cols, edgecolor=BG, height=0.55)
    for b, v in zip(bars, sizes):
        ax.text(v + 0.06, b.get_y() + b.get_height() / 2, f"{v:.2f} MB", va="center", color=FG, fontsize=9.2, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(labels, color=FG, fontsize=9)
    ax.set_xlim(0, 2.75); ax.set_xlabel("Packed .binn Size (MB)", color=MUTED, fontsize=9)
    ax.set_title("Total Model Stack: 4.98 MB\n(vs 30 MB OCRia / 150 MB Tesseract)", color=FG, fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle=":", color="#475569", alpha=0.5); ax.tick_params(colors=MUTED)
    plt.tight_layout(pad=1.0); plt.savefig(f"{OUT}/fig07_quantization_ste.png", dpi=180, facecolor=BG); plt.close()


def fig08_losses_grpo():
    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=180)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")
    ax.text(50, 49.0, "GRPO (Group Relative Policy Optimization) + 0.15x SFT Anchor Loop",
            ha="center", color=FG, fontsize=12.8, fontweight="bold")
    rbox(ax, 2, 26, 16, 15, "Input Image x", "Unimer / Vintage /\nMath / 13-Lang", fc="#172554", ec=FG, tfs=9.2, sfs=7.8)
    rbox(ax, 22, 26, 20, 15, "Group Rollout (G=4..8)", "1 Greedy + (G-1) Sampled\nParallel decode on GPU\nGenerates {y_1..y_G}", fc="#1e1b4b", ec=PURPLE, tfs=9.2, sfs=7.6)
    rbox(ax, 46, 26, 24, 15, "Verifiable Discrete Reward", "R_i = -0.5*CER - 0.5*cCER\n+ 0.45*cEM + 0.15*EM\n- 0.30*RepLoop", fc="#064e3b", ec=GREEN, tfs=9.2, sfs=7.5)
    rbox(ax, 74, 26, 24, 15, "Group Advantage", "A_i = (R_i - mean) / (std + eps)\nZero value-critic network!\nFits in 4 GB VRAM", fc="#422006", ec=AMBER, tfs=9.2, sfs=7.6)
    rbox(ax, 12, 4, 76, 15, "Combined Policy Update (Frozen BN Stats)",
         "L_total  =  - mean( A_i * log p_theta(y_i | x) )   +   0.15 * KL( p_theta || p_ref )   +   0.15 * CE_clean_SFT\nEliminates exposure bias & repetition loops while preventing clean-domain drift",
         fc="#3b0764", ec=PINK, tfs=9.6, sfs=8.2)
    arr(ax, 18.4, 33.5, 21.6, 33.5, CYAN)
    arr(ax, 42.4, 33.5, 45.6, 33.5, PURPLE)
    arr(ax, 70.4, 33.5, 73.6, 33.5, GREEN)
    arr(ax, 86, 25.5, 86, 19.5, AMBER)
    arr(ax, 12, 11.5, 10, 25.5, PINK, rad=-0.2)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig08_losses_grpo.png", dpi=180, facecolor=BG); plt.close()


def fig09_ctc_beam():
    fig, ax = plt.subplots(figsize=(12.2, 4.5), dpi=180)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    ax.text(50, 43.2, "C++20 K=8 CTC Prefix Beam Search + English Prefix Trie & Char 3-Gram LM",
            ha="center", color=FG, fontsize=12.5, fontweight="bold")
    rbox(ax, 2, 23, 20, 15, "CTC Frame Logits", "T frames × 932 chars\nTop-6 chars per frame\nScript-masked", fc="#172554", ec=CYAN, tfs=9.2, sfs=7.8)
    rbox(ax, 26, 23, 24, 15, "K=8 Prefix Beam", "Tracks (p_blank, p_nonblank)\nMerges equivalent paths:\n'F-o-u-r-t-h' == 'Fouurth'", fc="#064e3b", ec=GREEN, tfs=9.2, sfs=7.6)
    rbox(ax, 54, 23, 21, 15, "Prefix Trie + 3-Gram", "en_lexicon.txt (332 KB)\n+0.04 in-trie char step\n+0.12 char 3-gram prob\n+1.45 whole-word bonus", fc="#422006", ec=AMBER, tfs=9.2, sfs=7.4)
    rbox(ax, 79, 23, 19, 15, "Clean Output", "Fixes multi-char drops:\n'Fouth' -> 'Fourth'\n'Aveme' -> 'Avenue'\n'tomns' -> 'towns'", fc="#0c4a6e", ec=CYAN, tfs=9.2, sfs=7.6)
    rbox(ax, 8, 4, 84, 12, "Selective Prose Guard (Zero Damage to Code, Numbers, Math & Indic)",
         "Prefix Beam + Trie/3-Gram runs ONLY on non-math English prose (is_prose_en)  •  Indic & math keep exact CTC / BiMathNet decoding",
         fc=PANEL, ec=PURPLE, tfs=9.0, sfs=8.0)
    arr(ax, 22.4, 30.5, 25.6, 30.5, CYAN); arr(ax, 50.4, 30.5, 53.6, 30.5, GREEN); arr(ax, 75.4, 30.5, 78.6, 30.5, AMBER)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig09_ctc_beam.png", dpi=180, facecolor=BG); plt.close()


def fig10_samples_text():
    fig, axes = plt.subplots(5, 2, figsize=(12.2, 5.2), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Real Training Data Samples — Rec-RetNet v10 (Multilingual, Scans, Tables & Real Cursive)",
                 color=FG, fontsize=12, fontweight="bold", y=0.98)
    splits = [
        ("train13_v2", "13-Lang Printed/Scan", [10, 450]),
        ("mozhi_train", "Mozhi Real Indic Books", [5, 220]),
        ("old_scans_train", "Historical Old Scans", [12, 85]),
        ("fin_tables_train", "Financial/Sci Tables", [7, 140]),
        ("cursive_train", "Real Cursive (IAM/Bentham/Z003)", [20, 6500]),
    ]
    for r, (sp, label, idxs) in enumerate(splits):
        z = np.load(f"research/data/{sp}.npz", allow_pickle=True)
        H = int(z["H"]) if "H" in z else 32
        off = z["off"]
        tx = z["text"]
        px = np.memmap(f"research/data/{sp}.bin", np.uint8, "r").reshape(-1, H).T
        for c, idx in enumerate(idxs):
            ax = axes[r, c]
            idx = min(idx, len(tx) - 1)
            crop = px[:, off[idx]:off[idx + 1]]
            ax.imshow(crop, cmap="gray", vmin=0, vmax=255, aspect="auto")
            gt = str(tx[idx]).replace("\n", " ")
            if len(gt) > 46:
                gt = gt[:43] + "..."
            # Keep ASCII-safe title for DejaVu Sans fallback
            safe_gt = gt if all(ord(ch) < 128 for ch in gt) else f"[{sp} sample #{idx}, len={len(gt)} chars]"
            ax.set_title(f"{label}:  {safe_gt}", color=CYAN if c == 0 else GREEN, fontsize=7.6, loc="left", pad=2)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#475569")
    plt.tight_layout(rect=[0, 0, 1, 0.94]); plt.savefig(f"{OUT}/fig10_samples_text.png", dpi=180, facecolor=BG); plt.close()


def fig11_samples_math_deg():
    fig, axes = plt.subplots(4, 2, figsize=(12.2, 5.2), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Real BiMathNet v3 Data Samples — Wide UniMER (W<=576), Vintage LaTeX & GPU Scan Degradation",
                 color=FG, fontsize=11.8, fontweight="bold", y=0.98)

    # Row 0-1: UniMER wide + medium
    zu = np.load("research/data/unimer_val.npz", allow_pickle=True)
    H = int(zu["H"]); offu = zu["off"]; txu = zu["text"]
    pxu = np.memmap("research/data/unimer_val.bin", np.uint8, "r").reshape(-1, H).T
    wide_ids = [i for i in range(len(txu)) if (offu[i + 1] - offu[i]) > 390][:2]
    med_ids = [i for i in range(len(txu)) if 220 <= (offu[i + 1] - offu[i]) <= 360][:2]

    # Row 2-3: Vintage clean vs simulated old_scans_math degradation
    zv = np.load("research/data/vintage_val.npz", allow_pickle=True)
    offv = zv["off"]; txv = zv["text"]
    pxv = np.memmap("research/data/vintage_val.bin", np.uint8, "r").reshape(-1, H).T

    rng = np.random.default_rng(7)
    def degrade_np(arr):
        a = 1.0 - arr.astype(np.float32) / 255.0
        # Slight blur + faded ink + uneven shade + speckle
        from PIL import Image
        im = Image.fromarray((a * 255).astype(np.uint8))
        nh, nw = max(16, int(a.shape[0] * 0.65)), max(24, int(a.shape[1] * 0.65))
        a = np.asarray(im.resize((nw, nh), Image.BILINEAR).resize((a.shape[1], a.shape[0]), Image.BILINEAR), np.float32) / 255.0
        ramp = np.linspace(0.0, 0.14, a.shape[1])[None, :]
        a = np.clip(a * 0.78 + ramp + rng.normal(0, 0.04, a.shape), 0, 1)
        speck = (rng.random(a.shape) < 0.006) * 0.45
        a = np.clip(a + speck, 0, 1)
        return ((1.0 - a) * 255).astype(np.uint8)

    rows_data = [
        [(pxu[:, offu[i]:offu[i+1]], f"UniMER Wide (W={offu[i+1]-offu[i]}): {str(txu[i])[:42]}") for i in wide_ids],
        [(pxu[:, offu[i]:offu[i+1]], f"UniMER Real (W={offu[i+1]-offu[i]}): {str(txu[i])[:42]}") for i in med_ids],
        [(pxv[:, offv[0]:offv[1]], f"Vintage Clean (pdflatex): {str(txv[0])[:42]}"),
         (degrade_np(pxv[:, offv[0]:offv[1]]), "Vintage Degraded (old_scans_math GPU Aug)")],
        [(pxv[:, offv[3]:offv[4]], f"Vintage Clean (pdflatex): {str(txv[3])[:42]}"),
         (degrade_np(pxv[:, offv[3]:offv[4]]), "Vintage Degraded (blur + shade + speckle)")],
    ]
    for r in range(4):
        for c in range(2):
            ax = axes[r, c]
            im, title = rows_data[r][c]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255, aspect="auto")
            ax.set_title(title, color=CYAN if r < 2 else (GREEN if c == 0 else AMBER), fontsize=7.5, loc="left", pad=2)
            ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.94]); plt.savefig(f"{OUT}/fig11_samples_math_deg.png", dpi=180, facecolor=BG); plt.close()


def fig12_training_curves():
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), dpi=180)
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(PANEL); ax.tick_params(colors=MUTED, labelsize=8.2)
        ax.grid(True, linestyle=":", color="#475569", alpha=0.5)

    # Panel 1: BiMathNet v3 CER progression across stages
    ax = axes[0]
    stages = ["v2\nBase", "S1\n600", "S1\n1200", "S1\n1800", "S1\n2400", "S1b\n1200", "GRPO\n200"]
    x = np.arange(len(stages))
    ax.plot(x, [183.3, 64.3, 42.8, 33.9, 27.9, 25.4, 24.5], "o-", color=CYAN, lw=2.0, label="UniMER (W<=576)")
    ax.plot(x, [65.9, 7.7, 1.4, 0.35, 0.0, 0.21, 0.13], "s-", color=AMBER, lw=2.0, label="Vintage Integrals")
    ax.plot(x, [26.5, 29.0, 20.3, 14.5, 14.7, 10.4, 10.15], "^-", color=GREEN, lw=2.0, label="Scan Math (m_scan)")
    ax.set_xticks(x); ax.set_xticklabels(stages, fontsize=7.2)
    ax.set_ylim(-5, 195); ax.set_ylabel("CER (%) — Lower is Better", color=FG, fontsize=8.5)
    ax.set_title("BiMathNet v3 CER Progression", color=FG, fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=7.2)

    # Panel 2: Component before/after highlights
    ax = axes[1]
    lbls = ["Cursive Val\nCER ↓", "Mozhi 4L\nAcc ↑", "DocLayNet\nIoU ↑", "ArXiv Math\nDev ↑"]
    bef = [66.0, 94.2, 31.2, 42.5]
    aft = [31.95, 95.25, 44.3, 50.0]
    x = np.arange(len(lbls)); w = 0.35
    ax.bar(x - w / 2, bef, w, color="#64748b", label="Before (v9/v3/v2)")
    b2 = ax.bar(x + w / 2, aft, w, color=GREEN, label="After (v10/v4/v3)")
    for b, v in zip(b2, aft):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", color=FG, fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.8)
    ax.set_ylim(0, 112); ax.set_title("Before vs After Upgrades", color=FG, fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=7.2)

    # Panel 3: PageNet v4 DocLayNet Training Curve
    ax = axes[2]
    steps = [0, 400, 800, 1600, 2400, 2800, 4000]
    dl3 = [31.2, 30.9, 36.6, 41.8, 44.7, 42.6, 44.3]
    tbl = [34.8, 43.1, 49.4, 52.2, 49.8, 54.7, 57.4]
    ax.plot(steps, dl3, "o-", color=PURPLE, lw=2.0, label="DocLayNet 3-Class mIoU")
    ax.plot(steps, tbl, "s-", color=CYAN, lw=2.0, label="DocLayNet Table IoU")
    ax.set_xlabel("Training Steps (bs=4)", color=MUTED, fontsize=8)
    ax.set_ylabel("IoU (%)", color=FG, fontsize=8.5); ax.set_ylim(25, 65)
    ax.set_title("PageNet-Multi v4 on Real DocLayNet", color=FG, fontsize=9.8, fontweight="bold")
    ax.legend(loc="lower right", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=7.2)

    plt.tight_layout(pad=1.2); plt.savefig(f"{OUT}/fig12_training_curves.png", dpi=180, facecolor=BG); plt.close()


if __name__ == "__main__":
    for fn in [fig01_pipeline, fig02_tokenization, fig03_preprocessing, fig04_pagenet_unet,
               fig05_doclaynet_real, fig06_rec_vs_math, fig07_quantization_ste, fig08_losses_grpo,
               fig09_ctc_beam, fig10_samples_text, fig11_samples_math_deg, fig12_training_curves]:
        fn()
        print("Generated", fn.__name__, flush=True)
