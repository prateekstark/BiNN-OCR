"""Generate publication-grade, scientifically honest benchmark & architecture visuals for BiNN-OCR."""
import os
import json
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

    # Published full-suite numbers (official scorer) for the other parsers.
    models = [
        ("GOT-OCR 2.0 (580M, published)", 1400.0, 48.3, "#f87171", 150, (-150, -22), False),
        ("Marker v1.6.2 (published)", 1500.0, 59.4, "#fbbf24", 150, (-120, 14), False),
        ("MinerU v1.3.10 (published)", 2000.0, 61.5, "#34d399", 150, (12, -14), False),
        ("olmOCR 2 (7B RLVR, published)", 15000.0, 82.4, "#e2e8f0", 180, (-170, -18), False),
    ]

    px = [1500.0, 2000.0, 15000.0]
    py = [59.4, 61.5, 82.4]
    ax.plot(px, py, linestyle="--", color="#94a3b8", alpha=0.45, linewidth=1.4, zorder=2,
            label="Published full-suite results (official scorer)")

    # Same-harness head-to-head on all 1,403 PDFs / 8,413 tests (eval/official/score.py).
    ax.plot([2.83, 30.0], [61.3, 59.0], linestyle=":", color="#38bdf8", alpha=0.8, linewidth=1.6, zorder=2,
            label="Local head-to-head, all 1,403 PDFs (reimplemented official rules)")
    ax.scatter(30.0, 59.0, s=150, facecolors="none", edgecolors="#a78bfa", linewidths=2.0, zorder=4)
    ax.annotate("OCRia-nano-1, local run\n(30 MB | 59.0, same scorer)", (30.0, 59.0), xytext=(14, -6),
                textcoords="offset points", color="#cbd5e1", fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#a78bfa", alpha=0.88, lw=1.1))
    ax.scatter(2.83, 61.3, s=280, color="#38bdf8", edgecolors="#ffffff", linewidths=2.2, zorder=5)
    ax.annotate("BiNN-OCR (1-bit C++20 CPU)\nall 1,403 PDFs, same scorer\n(2.83 MB | 61.3)", (2.83, 61.3),
                xytext=(-30, -58), textcoords="offset points", color="#f8fafc", fontsize=8.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.88, lw=1.1))

    for name, sz, sc, col, msz, (dx, dy), is_ours in models:
        ax.scatter(sz, sc, s=msz, color=col, edgecolors="#0f172a", linewidths=1.2, zorder=4)
        label = f"{name}\n({int(sz):,} MB | {sc:.1f})"
        ax.annotate(
            label, (sz, sc), xytext=(dx, dy), textcoords="offset points",
            color="#cbd5e1", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor=col, alpha=0.88, lw=1.1)
        )

    ax.set_xscale("log")
    ax.set_xlim(1.2, 40000)
    ax.set_ylim(10, 90)
    ax.grid(True, which="major", linestyle=":", color="#475569", alpha=0.55)
    ax.set_xlabel("Total Model Footprint (MB, log scale)", color="#e2e8f0", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("allenai/olmOCR-bench Overall (%)", color="#e2e8f0", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("BiNN-OCR vs Published Document Parsers — Size vs. Accuracy",
                 color="#f8fafc", fontsize=12.5, fontweight="bold", pad=14)
    ax.tick_params(colors="#cbd5e1", labelsize=9.5)
    ax.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.3)
    ax.text(0.99, 0.02, "Local scorer reimplements the official rules; published scores are vendor-reported.",
            transform=ax.transAxes, ha="right", va="bottom", color="#94a3b8", fontsize=7.8)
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

    # Panel 1: olmOCR-bench full suite (1,403 PDFs / 8,413 tests), BiNN vs OCRia-nano-1, eval/official/score.py
    cats = ["Headers\nFooters", "Long Tiny\nText", "Multi\nColumn", "Tables", "ArXiv\nMath", "Old\nScans", "Old Scans\nMath", "Base-\nline"]
    v_binn = [92.0, 65.6, 68.2, 62.7, 76.7, 14.3, 11.8, 99.3]
    v_ocria = [88.8, 65.4, 69.8, 70.8, 53.6, 24.3, 0.0, 98.9]
    xo = np.arange(len(cats))
    wo = 0.36
    b_binn = axes[0].bar(xo - wo/2, v_binn, width=wo, color="#38bdf8", edgecolor="#0f172a", label="BiNN-OCR 2.83 MB (overall 61.3)")
    b_oc = axes[0].bar(xo + wo/2, v_ocria, width=wo, color="#a78bfa", edgecolor="#0f172a", label="OCRia-nano-1 30 MB (overall 59.0)")
    for bars, vals, col in ((b_binn, v_binn, "#bae6fd"), (b_oc, v_ocria, "#ddd6fe")):
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}", ha="center", va="bottom",
                         color=col, fontsize=6.8, fontweight="bold")
    axes[0].axhline(61.3, color="#38bdf8", linestyle="--", lw=1.2, alpha=0.7)
    axes[0].axhline(59.0, color="#a78bfa", linestyle="--", lw=1.2, alpha=0.7)
    axes[0].set_xticks(xo)
    axes[0].set_xticklabels(cats, fontsize=7.8)
    axes[0].set_ylim(0, 122)
    axes[0].set_title("olmOCR-bench full suite (1,403 PDFs, official rules)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    axes[0].set_ylabel("Pass Rate (%)", color="#e2e8f0", fontsize=9.5)
    axes[0].legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.4)

    # Panel 2: ParseBench-2 full suite, official parse-bench scorer (eval/parsebench2_official.json)
    pb = json.load(open("eval/parsebench2_official.json"))
    keys = ["text", "formatting", "tables", "charts", "layout", "forms"]
    pub = pb["published"]["LiteParse + OCRia-nano-1"]
    pb_cats = [k.capitalize() for k in keys] + ["Overall"]
    pb_binn = [pb["dimensions"][k] for k in keys] + [pb["overall"]]
    pb_oc = [pub[k] for k in keys] + [pub["overall"]]
    x = np.arange(len(pb_cats))
    for off, vals, face, ink, lab in ((-0.18, pb_binn, "#38bdf8", "#bae6fd", "BiNN-OCR 2.83 MB (our run)"),
                                      (0.18, pb_oc, "#a78bfa", "#ddd6fe", "OCRia-nano-1 30 MB (published)")):
        for b, v in zip(axes[1].bar(x + off, vals, color=face, edgecolor="#0f172a", width=0.36, label=lab), vals):
            axes[1].text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}", ha="center", va="bottom",
                         color=ink, fontsize=6.8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pb_cats)
    axes[1].set_ylim(0, 105)
    axes[1].set_title("ParseBench-2 full suite (official scorer)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    axes[1].set_ylabel("Score", color="#e2e8f0", fontsize=9.5)
    axes[1].legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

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
    box(23, 33, 22, 11, "Born-Digital Fast Path", "pdftotext -bbox-layout\nUnicode->LaTeX + Sub/Sup\nTiny-Font Word Gaps", fc="#172554", ec="#60a5fa")
    box(23, 8, 22, 17, "PageNet-Multi v4 (181.9 KB)", "1-Bit Shared-Backbone U-Net\n8 Dense Layout Heads\nFine-Tuned on Real DocLayNet\nTables | H/F | Headings | Math\nCore | Lines | Table Grid", fc="#1e1b4b", ec="#a78bfa")
    box(52, 25, 22, 15, "Rec-RetNet (597.8 KB)", "1-Bit W1A8 CNN + RetNet CTC\n13 Scripts + Real Cursive\nK=8 Prefix Beam + Trie/3-Gram LM\nLexicon Scan Correction", fc="#064e3b", ec="#34d399")
    box(52, 6, 22, 15, "BiMathNet v3 (2.07 MB)", "1-Bit 2D CNN + 6L Transformer\nD=384, V=512, W_max=576\nUniMER + Vintage Real Data\nMulti-Domain GRPO + SFT Anchor", fc="#3b0764", ec="#e879f9")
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
