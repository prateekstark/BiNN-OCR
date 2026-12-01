"""Generate 10,000 financial, scientific & dense table lines (clean + scanned/shaded/ruled)
for BiNN-OCR 13-language recognizer training.

Covers:
  - Financial statements: currency ($1,245.80, (450.25), €4,090, ₹12,45,678), percentages (-3.8%, 12.4%),
    fiscal periods (FY2024, Q4 2025, 2023-24), wide-spaced multi-column rows
  - Dense scientific/engineering table cells: model codes (FDA125-316, SECS-P/07, DQ453577),
    mean±std (9.6 ± 0.4), counts (11 (7)), ranges (P35-42, 4-12 wk)
  - Subtle gray row shading, horizontal table rules touching top/bottom edges, light scan blur/noise

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/prepare_fin_tables.py --n 10000
"""
import argparse, glob, os, random, time, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)
LANGS = ["en", "hi", "mr", "sa", "bn", "as", "gu", "pa", "or", "ta", "te", "kn", "ml"]

FIN_ITEMS = [
    "Total Operating Revenue", "Cost of Goods Sold", "Gross Profit",
    "Research and Development", "Sales and Marketing", "General and Administrative",
    "Operating Income (Loss)", "Interest Expense, net", "Income Before Income Taxes",
    "Provision for Income Taxes", "Net Income Attributable", "Diluted Earnings Per Share",
    "Cash and Cash Equivalents", "Accounts Receivable, net", "Total Current Assets",
    "Property, Plant and Equipment", "Goodwill and Intangibles", "Total Assets",
    "Accounts Payable", "Accrued Liabilities", "Long-Term Debt", "Total Liabilities",
    "Retained Earnings", "Total Shareholders Equity", "Operating Cash Flow",
    "Capital Expenditures", "Free Cash Flow", "Adjusted EBITDA Margin",
    "Working Capital", "Return on Equity (ROE)", "Debt-to-Equity Ratio",
]

SCI_ITEMS = [
    "Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa",
    "Complete Pre-design", "Complete Final Design", "Local council only",
    "Learning activity", "Baseline Model", "Proposed Method", "Ablation Study",
    "Precision / Recall", "Latency (ms/pg)", "Throughput (tok/s)", "Memory (MB)",
]


def find_fonts():
    cands = []
    for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
                 "/usr/share/fonts/truetype/freefont", "/usr/share/fonts/truetype/lato",
                 "/usr/share/fonts/truetype/firacode"):
        cands.extend(glob.glob(os.path.join(root, "*.ttf")))
    ok = [f for f in cands if "Emoji" not in f and "Color" not in f and "Math" not in f and "Mono" not in f or "LiberationMono" in f or "DejaVuSansMono" in f]
    return sorted(set(ok))


def rand_fin_num(rng):
    r = rng.random()
    if r < 0.24:
        return f"${rng.randint(1, 99999):,}.{rng.randint(0, 99):02d}"
    if r < 0.42:
        return f"${rng.randint(10, 99999):,}"
    if r < 0.58:
        return f"({rng.randint(1, 9999):,}.{rng.randint(0, 9)})"
    if r < 0.72:
        return f"{rng.uniform(-25.0, 99.9):.1f}%"
    if r < 0.84:
        return f"{rng.randint(1, 99999):,}"
    if r < 0.92:
        return f"{rng.uniform(0.01, 99.99):.2f}"
    return rng.choice(["-", "N/A", "0.0%", "$0.00", "(0.0)"])


def rand_table_line(rng):
    style = rng.random()
    if style < 0.42:
        # Financial statement row: label + 2-4 numeric columns
        lbl = rng.choice(FIN_ITEMS)
        n_cols = rng.randint(2, 4)
        vals = [rand_fin_num(rng) for _ in range(n_cols)]
        sep = rng.choice(["  ", "   ", "    "])
        return lbl + sep + sep.join(vals)
    elif style < 0.62:
        # Standalone numeric / financial cell (short high-precision numbers)
        n_cells = rng.randint(1, 3)
        return "  ".join(rand_fin_num(rng) for _ in range(n_cells))
    elif style < 0.80:
        # Scientific / engineering table row or code cell
        r = rng.random()
        if r < 0.35:
            code = f"{rng.choice(['FDA','ISO','DQ','SECS','IEC','ASTM','P'])}{rng.randint(10,999)}-{rng.randint(10,999)}"
            return f"{code}   {rng.uniform(0.5, 99.5):.1f}   {rng.randint(1, 500)} ({rng.randint(1, 99)})"
        elif r < 0.70:
            lbl = rng.choice(SCI_ITEMS)
            return f"{lbl}   {rng.uniform(10, 99):.2f}   {rng.uniform(0.1, 9.9):.2f}"
        else:
            return f"{rng.choice(['FY2025','FY2024','FY2023','Q1 2025','Q2 2025','Q3 2025','Q4 2025'])}   {rand_fin_num(rng)}   {rand_fin_num(rng)}"
    else:
        # Header / date / ratio row
        return rng.choice([
            f"Years Ended December 31, {rng.randint(2018, 2025)} and {rng.randint(2018, 2025)}",
            f"Three Months Ended March 31, {rng.randint(2020, 2026)} ($ in millions)",
            f"Table {rng.randint(1, 18)}: Consolidated Balance Sheet ({rng.randint(2020, 2026)})",
            f"As of June 30, {rng.randint(2020, 2026)}   Actual   Budget   Variance",
            f"March {rng.randint(1, 28)}, {rng.randint(2000, 2026)}   {rand_fin_num(rng)}   {rng.uniform(1, 99):.1f}%",
        ])


def render_table_line(text, font_path, rng, np_rng):
    sz = rng.randint(17, 25)
    try:
        font = ImageFont.truetype(font_path, sz)
    except Exception:
        font = ImageFont.load_default()

    # Subtle row shading (30% of lines) or clean white
    bg = rng.randint(228, 245) if rng.random() < 0.30 else rng.randint(246, 255)
    ink = rng.randint(5, 45)

    tmp = Image.new("L", (16, 16), bg)
    d = ImageDraw.Draw(tmp)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = max(8, bb[2] - bb[0]), max(8, bb[3] - bb[1])

    pad_x = rng.randint(4, 10)
    pad_y = rng.randint(2, 6)
    cw, ch = tw + 2 * pad_x, th + 2 * pad_y
    im = Image.new("L", (cw, ch), bg)
    draw = ImageDraw.Draw(im)
    draw.text((pad_x - bb[0], pad_y - bb[1]), text, fill=ink, font=font)

    # Optional horizontal table rule near top or bottom (25%)
    if rng.random() < 0.25:
        ry = 0 if rng.random() < 0.5 else ch - 1
        draw.line([(0, ry), (cw, ry)], fill=rng.randint(40, 150), width=1)

    # Resize to height=32 preserving aspect ratio (max width 512)
    nw = max(12, min(512, int(round(cw * 32.0 / max(ch, 1)))))
    im = im.resize((nw, 32), Image.BILINEAR)

    # Light scan/PDF-render augmentation on 45% of lines
    if rng.random() < 0.45:
        if rng.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.65)))
        arr = np.asarray(im, dtype=np.float32)
        arr += np_rng.normal(0.0, rng.uniform(1.5, 7.0), size=arr.shape).astype(np.float32)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr = np.asarray(im, dtype=np.uint8)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()

    fonts = find_fonts()
    print(f"Found {len(fonts)} fonts for fin_tables_train", flush=True)
    rng = random.Random(a.seed)
    np_rng = np.random.default_rng(a.seed)

    t0 = time.time()
    strips, texts = [], []
    for i in range(a.n):
        txt = unicodedata.normalize("NFC", rand_table_line(rng))
        fp = rng.choice(fonts)
        arr = render_table_line(txt, fp, rng, np_rng)
        strips.append(arr)
        texts.append(txt)
        if (i + 1) % 2500 == 0 or i + 1 == a.n:
            print(f"  [fin_tables_train] rendered {i+1}/{a.n} ({time.time()-t0:.1f}s)", flush=True)

    tot_w = sum(s.shape[1] for s in strips)
    bin_path = os.path.join(OUT_DIR, "fin_tables_train.bin")
    mm = np.memmap(bin_path, np.uint8, "w+", shape=(tot_w, 32))
    off = np.zeros(len(strips) + 1, dtype=np.int64)
    pos = 0
    for i, s in enumerate(strips):
        w = s.shape[1]
        mm[pos:pos + w, :] = s.T
        pos += w
        off[i + 1] = pos
    mm.flush()
    del mm

    npz_path = os.path.join(OUT_DIR, "fin_tables_train.npz")
    np.savez(npz_path, off=off, text=np.array(texts, dtype=object),
             lang=np.zeros(len(texts), dtype=np.int64), langs=np.array(LANGS, dtype=object))
    mb = os.path.getsize(bin_path) / (1024 * 1024)
    print(f"Saved fin_tables_train: N={len(texts)}, bin={mb:.1f} MB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
