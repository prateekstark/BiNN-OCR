"""Generate publication-grade, scientifically honest benchmark & architecture visuals for BiNN-OCR."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.makedirs("docs", exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9


# ---------------------------------------------------------------------------
# 1. Size vs. Accuracy Reference Plot (Explicitly Disclosing Sample Size)
# ---------------------------------------------------------------------------
def make_pareto():
    fig, ax = plt.subplots(figsize=(9.8, 5.5), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    models = [
        ("BiNN-OCR (1-bit C++20 CPU)\n140-PDF slice (blind: 39.6)", 2.83, 46.8, "#38bdf8", 280, (0, 42), True),
        ("OCRia-nano-1 (full suite)", 30.0, 52.7, "#a78bfa", 150, (12, -16), False),
        ("GOT-OCR 2.0 (580M, full)", 1400.0, 48.3, "#f87171", 150, (-135, -18), False),
        ("Marker v1.6.2 (full)", 1500.0, 59.4, "#fbbf24", 150, (-105, 14), False),
        ("MinerU v1.3.10 (full)", 2000.0, 61.5, "#34d399", 150, (12, -14), False),
        ("olmOCR 2 (7B RLVR, full)", 15000.0, 82.4, "#e2e8f0", 180, (-150, -18), False),
    ]

    px = [2.83, 30.0, 1500.0, 2000.0, 15000.0]
    py = [46.8, 52.7, 59.4, 61.5, 82.4]
    ax.plot(px, py, linestyle="--", color="#38bdf8", alpha=0.50, linewidth=1.6, zorder=2,
            label="Size-Accuracy Trend (BiNN-OCR: 140-PDF 7-cat slice; others: full 1,403-PDF suite)")

    for name, sz, sc, col, msz, (dx, dy), is_ours in models:
        edge = "#ffffff" if is_ours else "#0f172a"
        lw = 2.2 if is_ours else 1.2
        ax.scatter(sz, sc, s=msz, color=col, edgecolors=edge, linewidths=lw, zorder=4)
        label = f"{name}\n({sz:.2f} MB | {sc:.1f})" if sz < 10 else f"{name}\n({int(sz):,} MB | {sc:.1f})"
        ax.annotate(
            label, (sz, sc), xytext=(dx, dy), textcoords="offset points",
            color="#f8fafc" if is_ours else "#cbd5e1",
            fontsize=8.8 if is_ours else 8.2,
            fontweight="bold" if is_ours else "normal",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor=col, alpha=0.88, lw=1.1)
        )

    ax.set_xscale("log")
    ax.set_xlim(1.2, 40000)
    ax.set_ylim(38, 90)
    ax.grid(True, which="major", linestyle=":", color="#475569", alpha=0.55)
    ax.set_xlabel("Total Model Footprint (MB, log scale)", color="#e2e8f0", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("allenai/olmOCR-bench Overall (%)", color="#e2e8f0", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("BiNN-OCR vs Published Document Parsers — Size vs. Accuracy",
                 color="#f8fafc", fontsize=12.5, fontweight="bold", pad=14)
    ax.tick_params(colors="#cbd5e1", labelsize=9.5)
    ax.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.3)
    plt.tight_layout()
    plt.savefig("docs/size_vs_accuracy.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close()


# ---------------------------------------------------------------------------
# 2. Multi-Panel Benchmark Comparison (Dev vs Blind Unseen + ParseBench-2 + Mozhi)
# ---------------------------------------------------------------------------
def make_benchmarks():
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(axis="y", linestyle=":", color="#475569", alpha=0.5)

    # Panel 1: olmOCR-bench Dev (PDFs 1-10) vs Blind Unseen (PDFs 11-20)
    cats = ["Headers\nFooters", "Long Tiny\nText", "Multi\nColumn", "Tables", "ArXiv\nMath", "Old\nScans", "Old Scans\nMath"]
    v_dev = [95.8, 68.5, 75.0, 73.4, 42.5, 20.7, 2.6]
    v_unseen = [65.1, 84.0, 39.5, 50.9, 12.5, 18.4, 6.8]
    xo = np.arange(len(cats))
    wo = 0.36
    axes[0].bar(xo - wo/2, v_dev, width=wo, color="#38bdf8", edgecolor="#0f172a", label="Dev Slice (PDFs 1–10: 54.1)")
    b_uns = axes[0].bar(xo + wo/2, v_unseen, width=wo, color="#fbbf24", edgecolor="#0f172a", label="Blind Unseen (PDFs 11–20: 39.6)")
    for b, v in zip(b_uns, v_unseen):
        axes[0].text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}", ha="center", va="bottom",
                     color="#fde68a", fontsize=7.5, fontweight="bold")
    axes[0].axhline(46.8, color="#34d399", linestyle="--", lw=1.4, label="140-PDF Combined Mean: 46.8")
    axes[0].set_xticks(xo)
    axes[0].set_xticklabels(cats, fontsize=7.8)
    axes[0].set_ylim(0, 114)
    axes[0].set_title("allenai/olmOCR-bench (Dev vs. Blind Unseen)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    axes[0].set_ylabel("Pass Rate (%)", color="#e2e8f0", fontsize=9.5)
    axes[0].legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.4)

    # Panel 2: ParseBench-2 (4-Subset Bag-of-Words Token F1 — self-contained metric)
    pb_cats = ["Financial\nTables", "Text", "Tables", "Dense\nTables", "4-Subset\nMean"]
    pb_binn = [77.4, 72.5, 64.4, 59.8, 68.5]
    x = np.arange(len(pb_cats))
    b1 = axes[1].bar(x, pb_binn, color="#38bdf8", edgecolor="#0f172a", width=0.55, label="BiNN-OCR (2.83 MB, Token F1)")
    for b, v in zip(b1, pb_binn):
        axes[1].text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}", ha="center", va="bottom",
                     color="#f8fafc", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pb_cats)
    axes[1].set_ylim(0, 95)
    axes[1].set_title("llamaindex/ParseBench-2 (32 PDFs, Token F1)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    axes[1].set_ylabel("Bag-of-Words Token F1 (%)", color="#e2e8f0", fontsize=9.5)
    axes[1].legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Panel 3: Mozhi Real Indic Books (BiNN-OCR 598 KB vs Tesseract ~150 MB — 100% clean train/test split)
    m_langs = ["Telugu", "Kannada", "Bengali", "Hindi", "4-Lang\nMean", "Tamil\n(0-shot)", "Malayalam\n(0-shot)"]
    m_binn = [97.0, 95.1, 94.7, 94.2, 95.25, 82.7, 82.3]
    m_tess = [95.4, 88.7, 91.3, 95.0, 92.60, 91.6, 97.3]
    xm = np.arange(len(m_langs))
    w = 0.36
    r1 = axes[2].bar(xm - w/2, m_binn, width=w, color="#34d399", edgecolor="#0f172a", label="BiNN-OCR (598 KB)")
    axes[2].bar(xm + w/2, m_tess, width=w, color="#64748b", edgecolor="#0f172a", label="Tesseract 5 (~150 MB)")
    for b, v in zip(r1, m_binn):
        axes[2].text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                     color="#f8fafc", fontsize=7.5, fontweight="bold")
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels(m_langs, fontsize=7.8)
    axes[2].set_ylim(60, 106)
    axes[2].set_title("Mozhi Real Indic Books (Char Accuracy %)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    axes[2].set_ylabel("Character Accuracy (%)", color="#e2e8f0", fontsize=9.5)
    axes[2].legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    plt.tight_layout(pad=1.5)
    plt.savefig("docs/benchmark_comparison.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close()


# ---------------------------------------------------------------------------
# 3. Clean System Architecture Diagram (2.82 MB 3-Model 1-Bit C++20 Stack)
# ---------------------------------------------------------------------------
def make_architecture():
    fig, ax = plt.subplots(figsize=(13.0, 5.8), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#1e293b", ec="#38bdf8", tc="#f8fafc"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                           facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(p)
        ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", color=tc, fontsize=10, fontweight="bold")
        ax.text(x + w/2, y + h*0.28, sub, ha="center", va="center", color="#cbd5e1", fontsize=8.0)

    def arrow(x0, y0, x1, y1, col="#94a3b8", rad=0.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55",
                                    connectionstyle=f"arc3,rad={rad}", color=col, lw=1.7))

    ax.text(50, 49.2, "BiNN-OCR — Pure C++20 / AVX2 1-Bit Document & Math Parser (2.83 MB Total Stack)",
            ha="center", va="center", color="#f8fafc", fontsize=13, fontweight="bold")

    box(2, 20, 15, 12, "Input Document", "PDF (born-digital\nor scanned) / Photo", fc="#1e293b", ec="#e2e8f0")
    box(23, 33, 22, 11, "Born-Digital Fast Path", "pdftotext -bbox-layout\nUnicode->LaTeX + Sub/Sup\nPUA CMap auto-fallback", fc="#172554", ec="#60a5fa")
    box(23, 8, 22, 17, "PageNet-Multi v3 (181.9 KB)", "1-Bit Shared-Backbone U-Net\n8 Dense Layout Heads (88.3% IoU):\nTables (98%) | H/F | Headings\nMath | Core | Lines | Table Grid", fc="#1e1b4b", ec="#a78bfa")
    box(52, 25, 22, 15, "Rec-RetNet (597.8 KB)", "1-Bit W1A8 CNN + RetNet CTC\n13 Scripts + Real Cursive\nK=8 Prefix Beam + Trie/3-Gram LM\nKL-Anchored SFT + GRPO", fc="#064e3b", ec="#34d399")
    box(52, 6, 22, 15, "BiMathNet v2 (2.07 MB)", "1-Bit 2D CNN + 6L Transformer\nD=384, V=512 LaTeX Tokens\nPaper-Norm + Beam Decode\nGRPO + SFT Anchor Post-Trained", fc="#3b0764", ec="#e879f9")
    box(80, 13, 18, 25, "Structure & Emitters", "Multi-Col Gutter Order\nTable Grid & Header Merge\nSoft De-Hyphenation\n\nMarkdown (KaTeX)\nLaTeX (.tex) | JSON", fc="#1e293b", ec="#38bdf8")

    arrow(17.5, 29, 22.5, 37.5, "#60a5fa")
    arrow(17.5, 23, 22.5, 16.5, "#a78bfa")
    arrow(45.5, 42.0, 82.0, 38.8, "#60a5fa", rad=-0.16)
    arrow(45.5, 34.5, 51.5, 16.5, "#e879f9")
    arrow(45.5, 19.5, 51.5, 31.5, "#34d399")
    arrow(45.5, 12.5, 51.5, 12.5, "#e879f9")
    arrow(74.5, 32.5, 79.5, 28.5, "#34d399")
    arrow(74.5, 13.5, 79.5, 20.5, "#e879f9")

    ax.text(50, 2.2, "Zero Python Runtime  •  Zero GPU Required  •  AVX2 1-Bit Popcount / Int8 GEMM  •  Live KaTeX Web UI (:8080)",
            ha="center", va="center", color="#94a3b8", fontsize=9.2)

    plt.tight_layout()
    plt.savefig("docs/architecture.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close()


if __name__ == "__main__":
    make_pareto()
    make_benchmarks()
    make_architecture()
    print("Generated honest docs/size_vs_accuracy.png, docs/benchmark_comparison.png, docs/architecture.png")
