"""Generate 40,000 diverse financial, scientific, ruled-scan, and isolated-cell table lines
for BiNN-OCR 13-language recognizer training (100% leak-free).

Covers:
  1. Multi-column financial & accounting rows ($1,245.80, (450.25), €4,090, £950, -3.8%, FY2025)
  2. Scientific / biomedical / engineering table rows (accession codes AB123456, p < 0.001, italic Latin binomials)
  3. Isolated single & double table cells (short numbers, IDs, percentages, headers — matches cropped cells!)
  4. Boxed & ruled scanned table crops (top/bottom rules + vertical column dividers + shaded zebra rows + scan noise)
  5. Timetables, schedules, and multi-column report headers

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/prepare_fin_tables.py --n 40000
"""
import argparse, glob, os, random, time, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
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
    "Sample Group A", "Sample Group B", "Control Cohort",
    "Phase I Evaluation", "Phase II Evaluation", "Regional Clinic",
    "Course Module", "Baseline Model", "Proposed Method", "Ablation Study",
    "Precision / Recall", "Latency (ms/pg)", "Throughput (tok/s)", "Memory (MB)",
    "Isolate Strain", "Gene Locus", "Similarity (%)", "Sequence Length (bp)",
]

GENUS_POOL = ["Bacillus", "Pseudomonas", "Klebsiella", "Enterobacter", "Streptococcus", "Lactobacillus", "Mycobacterium", "Acinetobacter"]
SPECIES_POOL = ["subtilis", "aeruginosa", "pneumoniae", "cloacae", "pyogenes", "acidophilus", "marinum", "baumannii"]


def find_fonts():
    reg, italic, bold = [], [], []
    roots = (
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/truetype/freefont",
        "/usr/share/fonts/truetype/lato",
        "/usr/share/fonts/truetype/firacode",
    )
    cands = []
    for root in roots:
        cands.extend(glob.glob(os.path.join(root, "*.ttf")))
    for p in glob.glob("/usr/share/fonts/opentype/urw-base35/*.otf") + glob.glob("/usr/share/fonts/opentype/ebgaramond/*.otf"):
        bn = os.path.basename(p)
        if not bn.startswith(("D050", "StandardSymbols", "Z003")):
            cands.append(p)
    for f in cands:
        bn = os.path.basename(f)
        if "Emoji" in bn or "Color" in bn or "Math" in bn:
            continue
        if "Italic" in bn or "Oblique" in bn or "BdIta" in bn:
            italic.append(f)
        elif "Bold" in bn or "Demi" in bn:
            bold.append(f)
        else:
            reg.append(f)
    if not italic:
        italic = reg
    if not bold:
        bold = reg
    return sorted(set(reg)), sorted(set(italic)), sorted(set(bold))


def rand_fin_num(rng):
    r = rng.random()
    if r < 0.22:
        return f"${rng.randint(1, 99999):,}.{rng.randint(0, 99):02d}"
    if r < 0.38:
        return f"{rng.choice(['$', '€', '£'])}{rng.randint(10, 99999):,}"
    if r < 0.54:
        return f"({rng.randint(1, 9999):,}.{rng.randint(0, 9)})"
    if r < 0.68:
        return f"{rng.uniform(-25.0, 99.9):.1f}%"
    if r < 0.80:
        return f"{rng.randint(1, 99999):,}"
    if r < 0.90:
        return f"{rng.uniform(0.01, 99.99):.2f}"
    return rng.choice(["-", "N/A", "0.0%", "$0.00", "(0.0)", "—"])


def rand_sci_code(rng):
    prefix = rng.choice(["AB", "CD", "EF", "GH", "ISO", "IEC", "ASTM", "KX", "MN", "PR", "LAIN.G.", "EAS.G."])
    if prefix.endswith("."):
        return f"{prefix}{rng.randint(1, 99)}"
    if len(prefix) <= 2:
        return f"{prefix}{rng.randint(100000, 999999)}"
    return f"{prefix}-{rng.randint(100, 9999)}"


def rand_table_line(rng):
    style = rng.random()
    if style < 0.32:
        # Financial statement row: label + 2-4 numeric columns
        lbl = rng.choice(FIN_ITEMS)
        n_cols = rng.randint(2, 4)
        vals = [rand_fin_num(rng) for _ in range(n_cols)]
        sep = rng.choice(["  ", "   ", "    "])
        return lbl + sep + sep.join(vals), "norm"
    elif style < 0.55:
        # Isolated short 1-cell / 2-cell crop (teaches per-cell table crop accuracy!)
        r = rng.random()
        if r < 0.25:
            return str(rng.randint(0, 999)), "norm"
        elif r < 0.50:
            return rand_fin_num(rng), "norm"
        elif r < 0.72:
            return rand_sci_code(rng), "norm"
        elif r < 0.86:
            return f"{rng.choice(GENUS_POOL)} {rng.choice(SPECIES_POOL)}", "italic"
        else:
            return f"{rng.randint(1, 99)}   {rand_sci_code(rng)}", "norm"
    elif style < 0.80:
        # Scientific / engineering / biomedical row
        r = rng.random()
        if r < 0.35:
            sp = f"{rng.choice(GENUS_POOL)} {rng.choice(SPECIES_POOL)}"
            return f"{rng.randint(1, 30)}   {sp}   {rand_sci_code(rng)}   {rng.randint(90, 100)}%", "italic"
        elif r < 0.65:
            return f"{rand_sci_code(rng)}   {rng.uniform(0.5, 99.5):.1f}   {rng.randint(1, 500)} ({rng.randint(1, 99)})", "norm"
        elif r < 0.85:
            lbl = rng.choice(SCI_ITEMS)
            return f"{lbl}   {rng.uniform(10, 99):.2f} ± {rng.uniform(0.1, 4.9):.2f}", "norm"
        else:
            return f"{rng.choice(['FY2025','FY2024','FY2023','Q1 2025','Q2 2025','Q3 2025','Q4 2025'])}   {rand_fin_num(rng)}   {rand_fin_num(rng)}", "bold"
    elif style < 0.90:
        # Timetable / contact directory / schedule row
        hh = rng.randint(6, 21)
        mm = rng.choice([0, 15, 30, 45])
        return f"{hh:02d}:{mm:02d}   {rng.randint(100, 9999)}   {rng.choice(['Room', 'Hall', 'Lab', 'Platform'])} {rng.randint(1, 25)}   {rng.uniform(1.0, 99.9):.1f}%", "norm"
    else:
        # Header / date / ratio row
        return rng.choice([
            f"Years Ended December 31, {rng.randint(2018, 2025)} and {rng.randint(2018, 2025)}",
            f"Three Months Ended March 31, {rng.randint(2020, 2026)} ($ in millions)",
            f"Table {rng.randint(1, 18)}: Consolidated Balance Sheet ({rng.randint(2020, 2026)})",
            f"As of June 30, {rng.randint(2020, 2026)}   Actual   Budget   Variance",
            f"March {rng.randint(1, 28)}, {rng.randint(2000, 2026)}   {rand_fin_num(rng)}   {rng.uniform(1, 99):.1f}%",
        ]), "bold"


def render_table_line(text, font_path, rng, np_rng):
    sz = rng.randint(16, 26)
    try:
        font = ImageFont.truetype(font_path, sz)
    except Exception:
        font = ImageFont.load_default()

    bg = rng.randint(220, 244) if rng.random() < 0.35 else rng.randint(245, 255)
    ink = rng.randint(5, 55)

    tmp = Image.new("L", (16, 16), bg)
    d = ImageDraw.Draw(tmp)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = max(8, bb[2] - bb[0]), max(8, bb[3] - bb[1])

    pad_x = rng.randint(5, 14)
    pad_y = rng.randint(3, 7)
    cw, ch = tw + 2 * pad_x, th + 2 * pad_y
    im = Image.new("L", (cw, ch), bg)
    draw = ImageDraw.Draw(im)
    draw.text((pad_x - bb[0], pad_y - bb[1]), text, fill=ink, font=font)

    # Scanned ruled table artifacts: horizontal top/bottom border AND vertical divider ticks (40%)
    if rng.random() < 0.40:
        rc = rng.randint(30, 145)
        if rng.random() < 0.75:
            ry = rng.choice([0, 1, ch - 2, ch - 1])
            draw.line([(0, ry), (cw, ry)], fill=rc, width=1)
        if rng.random() < 0.45:
            rx = rng.choice([1, 2, cw - 3, cw - 2])
            draw.line([(rx, 0), (rx, ch)], fill=rc, width=1)

    nw = max(12, min(512, int(round(cw * 32.0 / max(ch, 1)))))
    im = im.resize((nw, 32), Image.BILINEAR)

    # Scan/PDF-render augmentation on 55% of lines (low-DPI blur + Gaussian noise + slight speckle)
    if rng.random() < 0.55:
        if rng.random() < 0.45:
            sc = rng.uniform(0.55, 0.85)
            im = im.resize((max(8, int(nw * sc)), max(12, int(32 * sc))), Image.BILINEAR).resize((nw, 32), Image.BILINEAR)
        elif rng.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.70)))
        arr = np.asarray(im, dtype=np.float32)
        arr += np_rng.normal(0.0, rng.uniform(1.5, 8.5), size=arr.shape).astype(np.float32)
        if rng.random() < 0.25:
            sp = np_rng.random(arr.shape) < 0.004
            arr[sp] = np_rng.uniform(35.0, 125.0, size=int(sp.sum())).astype(np.float32)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr = np.asarray(im, dtype=np.uint8)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=888)
    a = ap.parse_args()

    reg, italic, bold = find_fonts()
    print(f"Found {len(reg)} reg + {len(italic)} italic + {len(bold)} bold fonts for fin_tables_train", flush=True)
    rng = random.Random(a.seed)
    np_rng = np.random.default_rng(a.seed)

    t0 = time.time()
    strips, texts = [], []
    for i in range(a.n):
        txt, style = rand_table_line(rng)
        txt = unicodedata.normalize("NFC", txt)
        fp = rng.choice(italic if style == "italic" else (bold if style == "bold" else reg))
        arr = render_table_line(txt, fp, rng, np_rng)
        strips.append(arr)
        texts.append(txt)
        if (i + 1) % 10000 == 0 or i + 1 == a.n:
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
