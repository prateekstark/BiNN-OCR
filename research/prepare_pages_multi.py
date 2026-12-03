"""Synthesize diverse multi-domain document pages with exact 8-channel pixel masks
for BiPageUNet-Multi (shared 1-bit page backbone):

  ch 0: line_core       (shrunk vertically so adjacent lines never merge)
  ch 1: line_full       (full text-line mask)
  ch 2: heading         (titles & section headings)
  ch 3: header_footer   (running headers, footers, page numbers)
  ch 4: table_region    (full table bounding box)
  ch 5: table_grid      (row & column separator bands inside ruled & borderless tables)
  ch 6: display_math    (real LaTeX equations pasted from math_train.bin / math_val.bin)
  ch 7: column_gutter   (vertical gutters separating 2-col and 3-col layouts)

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/prepare_pages_multi.py --n-train 400 --n-val 50
"""
import argparse, glob, math, os, random, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

W_IN, H_IN = 512, 704
W_M, H_M = W_IN // 2, H_IN // 2
N_CH = 8

WORDS = (
    "the of and to in a is that for it as was with be by on not he this are or from at "
    "which but we an have they one all their there been has more when who will can would "
    "theorem lemma proof corollary proposition definition remark example equation figure table "
    "section chapter abstract introduction conclusion references appendix matrix vector space "
    "function operator manifold integral derivative convergence distribution probability entropy "
    "variance expectation estimator algorithm complexity latency throughput accuracy precision "
    "economy inflation fiscal monetary policy growth capital market demand supply equilibrium "
    "model system method result analysis experiment evaluation dataset benchmark performance "
    "column layout document parser neural binary network quantization weight activation layer"
).split()

HEADINGS = [
    "1. Introduction", "2. Related Work", "3. Methodology", "4. Experimental Results",
    "5. Discussion and Analysis", "6. Conclusion", "Appendix A: Proofs",
    "Theorem 3.2 (Convergence)", "Table 1: Benchmark Comparison", "CHAPTER IV: MONETARY POLICY",
    "2.1 Architecture Overview", "3.4 Ablation Study", "4.2 Multi-Column Evaluation",
]


def find_fonts():
    cands = []
    for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
                 "/usr/share/fonts/truetype/freefont", "/usr/share/fonts/truetype/lato",
                 "/usr/share/fonts/truetype/firacode"):
        cands.extend(glob.glob(os.path.join(root, "*.ttf")))
    for p in glob.glob("/usr/share/fonts/opentype/urw-base35/*.otf") + glob.glob("/usr/share/fonts/opentype/ebgaramond/*.otf"):
        bn = os.path.basename(p)
        if not bn.startswith(("D050", "StandardSymbols", "Z003")):
            cands.append(p)
    reg = [f for f in cands if "Bold" not in f and "Italic" not in f and "Oblique" not in f and "BdIta" not in f]
    bold = [f for f in cands if ("Bold" in f or "Demi" in f) and "Italic" not in f and "BdIta" not in f]
    if not reg:
        reg = cands
    if not bold:
        bold = reg
    return sorted(set(reg)), sorted(set(bold))


def load_math_bank(split):
    z = np.load(os.path.join(OUT_DIR, f"math_{split}.npz"), allow_pickle=True)
    H = int(z["H"])
    px = np.memmap(os.path.join(OUT_DIR, f"math_{split}.bin"), np.uint8, "r").reshape(-1, H).T
    return px, z["off"], H


def rand_sentence(rng, n_words):
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def mark_box(masks, ch, x0, y0, x1, y1, scale=0.5):
    mx0 = max(0, int(round(x0 * scale)))
    my0 = max(0, int(round(y0 * scale)))
    mx1 = min(W_M, int(round(x1 * scale)))
    my1 = min(H_M, int(round(y1 * scale)))
    if mx1 > mx0 and my1 > my0:
        masks[ch, my0:my1, mx0:mx1] = 1


def draw_text_line(draw, masks, x, y, max_w, text, font, is_heading=False, is_hf=False):
    bbox = draw.textbbox((x, y), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if tw > max_w and len(text) > 8:
        # Trim to fit column width
        ratio = max_w / max(tw, 1)
        cut = max(4, int(len(text) * ratio) - 1)
        text = text[:cut].rstrip()
        bbox = draw.textbbox((x, y), text, font=font)
    draw.text((x, y), text, fill=rng_ink_val(), font=font)
    x0, y0, x1, y1 = bbox
    h = max(2, y1 - y0)
    mark_box(masks, 1, x0, y0, x1, y1)
    # Shrunk core vertically (25% inset top & bottom)
    pad = max(1, int(round(h * 0.25)))
    mark_box(masks, 0, x0, y0 + pad, x1, max(y0 + pad + 1, y1 - pad))
    if is_heading:
        mark_box(masks, 2, x0, y0, x1, y1)
    if is_hf:
        mark_box(masks, 3, x0, y0, x1, y1)
    return y1


_CUR_INK = 15


def rng_ink_val():
    return _CUR_INK


def paste_math_eq(img_arr, masks, math_px, math_off, math_H, rng, x0, y0, col_w):
    idx = int(rng.randrange(len(math_off) - 1))
    eq = np.asarray(math_px[:, math_off[idx]:math_off[idx + 1]], dtype=np.uint8)
    eh, ew = eq.shape
    # Scale equation to realistic page size (height 20..44 px, width <= col_w - 28)
    target_h = rng.randint(20, 42)
    sc = target_h / max(eh, 1)
    nw = max(24, int(round(ew * sc)))
    nh = target_h
    if nw > col_w - 24:
        sc = (col_w - 24) / max(ew, 1)
        nw = max(20, col_w - 24)
        nh = max(14, int(round(eh * sc)))
    eq_im = Image.fromarray(eq, mode="L").resize((nw, nh), Image.BILINEAR)
    eq_a = np.asarray(eq_im, dtype=np.uint8)
    # Center inside column
    px0 = int(x0 + max(0, (col_w - nw) // 2))
    py0 = int(y0)
    if py0 + nh >= H_IN - 24:
        return y0
    # Alpha-blend ink onto page (min preserves dark ink)
    roi = img_arr[py0:py0 + nh, px0:px0 + nw]
    img_arr[py0:py0 + nh, px0:px0 + nw] = np.minimum(roi, eq_a)
    mark_box(masks, 6, px0, py0, px0 + nw, py0 + nh)
    mark_box(masks, 1, px0, py0, px0 + nw, py0 + nh)
    pad = max(2, int(round(nh * 0.22)))
    mark_box(masks, 0, px0, py0 + pad, px0 + nw, max(py0 + pad + 1, py0 + nh - pad))
    return py0 + nh + rng.randint(6, 12)


FIN_LABELS = [
    "Total Revenue", "Product Sales", "Service Revenue", "Cost of Goods Sold",
    "Gross Profit", "Research and Development", "Sales and Marketing",
    "General and Administrative", "Operating Income (Loss)", "Interest Expense",
    "Income Before Taxes", "Provision for Income Taxes", "Net Income",
    "Diluted EPS ($)", "Cash and Equivalents", "Accounts Receivable",
    "Total Current Assets", "Property and Equipment", "Total Assets",
    "Accounts Payable", "Long-Term Debt", "Total Liabilities",
    "Retained Earnings", "Shareholders Equity", "Operating Cash Flow",
    "Capital Expenditures", "Free Cash Flow", "Gross Margin (%)",
]


def draw_table(draw, masks, rng, x0, y0, w, font, bold_font, dense_fin=False):
    is_fin = dense_fin or (rng.random() < 0.55)
    if is_fin:
        n_cols = rng.randint(4, 7) if w >= 320 else rng.randint(3, 5)
        n_rows = rng.randint(6, 16) if dense_fin else rng.randint(4, 10)
        row_h = rng.randint(13, 18)
    else:
        n_cols = rng.randint(3, 5)
        n_rows = rng.randint(3, 7)
        row_h = rng.randint(14, 20)
    tot_h = n_rows * row_h
    if y0 + tot_h >= H_IN - 35:
        n_rows = max(3, (H_IN - 38 - y0) // row_h)
        tot_h = n_rows * row_h
        if n_rows < 3:
            return y0

    # Wide label column (34-46%) for financial statements, uniform for scientific grids
    if is_fin and n_cols >= 3:
        lbl_w = int(w * rng.uniform(0.34, 0.46))
        rem_w = max(24, w - lbl_w)
        num_w = rem_w // (n_cols - 1)
        col_xs = [x0, x0 + lbl_w] + [x0 + lbl_w + (c - 1) * num_w for c in range(2, n_cols)] + [x0 + w]
    else:
        col_w = w // n_cols
        col_xs = [x0 + c * col_w for c in range(n_cols)] + [x0 + w]

    ruled = rng.random() < (0.25 if is_fin else 0.65)
    booktabs = (not ruled) and (rng.random() < 0.80)
    shaded = rng.random() < (0.45 if is_fin else 0.15)

    mark_box(masks, 4, x0, y0, x0 + w, y0 + tot_h)
    if shaded:
        sh_v = rng.randint(232, 244)
        for r in range(1, n_rows, 2):
            draw.rectangle([(x0, y0 + r * row_h), (x0 + w, y0 + (r + 1) * row_h)], fill=sh_v)
    # Horizontal rules / row separators
    for r in range(n_rows + 1):
        ry = y0 + r * row_h
        if ruled or (booktabs and r in (0, 1, n_rows - 1, n_rows)):
            draw.line([(x0, ry), (x0 + w, ry)], fill=_CUR_INK, width=1)
        if 0 < r < n_rows:
            mark_box(masks, 5, x0, ry - 2, x0 + w, ry + 2)
    # Vertical rules / column separators (always marked in ch 5 even for borderless financial tables!)
    for c in range(n_cols + 1):
        cx = col_xs[c]
        if ruled:
            draw.line([(cx, y0), (cx, y0 + tot_h)], fill=_CUR_INK, width=1)
        if 0 < c < n_cols:
            mark_box(masks, 5, cx - 2, y0, cx + 2, y0 + tot_h)

    fin_headers = ["Line Item", "FY2025", "FY2024", "FY2023", "FY2022", "YoY %", "Q4 25", "Q3 25"]
    sci_headers = ["Method", "Size", "CER", "F1", "Latency", "Score", "Params", "Acc"]
    headers = fin_headers if is_fin else sci_headers
    for r in range(n_rows):
        ry = y0 + r * row_h + 2
        f = bold_font if (r == 0 or (is_fin and r == n_rows - 1)) else font
        for c in range(n_cols):
            cx = col_xs[c] + 3
            cw = max(16, col_xs[c + 1] - col_xs[c] - 6)
            if r == 0:
                val = headers[c % len(headers)] if is_fin else headers[(c + rng.randint(0, 3)) % len(headers)]
            elif c == 0:
                val = rng.choice(FIN_LABELS) if is_fin else rng.choice(WORDS).capitalize()[:10]
            elif is_fin:
                fmt = rng.random()
                if fmt < 0.35:
                    val = f"${rng.randint(10, 9999):,}.{rng.randint(0, 9)}"
                elif fmt < 0.60:
                    val = f"{rng.randint(1, 9999):,}"
                elif fmt < 0.78:
                    val = f"({rng.randint(1, 999)}.{rng.randint(0, 9)})"
                elif fmt < 0.92:
                    val = f"{rng.uniform(-18.0, 65.0):.1f}%"
                else:
                    val = "—"
            else:
                val = f"{rng.uniform(0.1, 99.9):.1f}" + rng.choice(["", "%", " ms", " KB"])
            draw_text_line(draw, masks, cx, ry, cw, val, f, is_heading=(r == 0))
    return y0 + tot_h + rng.randint(8, 14)


def apply_scan_aug(img_arr: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    style = rng.random()
    if style < 0.25:
        return img_arr  # clean born-digital PDF
    arr = img_arr.astype(np.float32)
    H, W = arr.shape
    # Uneven lighting / paper tint
    if style >= 0.45:
        gx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
        gy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
        bg_drop = rng.uniform(5.0, 28.0)
        ramp = rng.uniform(-18.0, 18.0) * gx + rng.uniform(-15.0, 15.0) * gy
        arr = arr - bg_drop + ramp
    # Reverse-page show-through (phone / thin-paper book scan)
    if style >= 0.72:
        ghost = np.fliplr(img_arr).astype(np.float32)
        ghost = np.roll(ghost, rng.randint(-18, 18), axis=0)
        alpha = rng.uniform(0.08, 0.20)
        arr = arr * (1.0 - alpha) + ghost * alpha
    # Dark outer book/phone scan border on 1-2 edges
    if style >= 0.78:
        bw = rng.randint(4, 14)
        edge = rng.choice(["left", "right", "top", "bottom"])
        val = rng.uniform(20.0, 75.0)
        if edge == "left": arr[:, :bw] = val
        elif edge == "right": arr[:, -bw:] = val
        elif edge == "top": arr[:bw, :] = val
        else: arr[-bw:, :] = val
    # Mild blur + Gaussian sensor noise + historical speckle
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    arr = np.asarray(im, dtype=np.float32)
    arr += np_rng.normal(0.0, rng.uniform(2.0, 9.0), size=arr.shape).astype(np.float32)
    if 0.45 <= style < 0.72:  # old_scans speckle
        sp = np_rng.random(arr.shape) < 0.004
        arr[sp] = np_rng.uniform(30.0, 120.0, size=int(sp.sum())).astype(np.float32)
    return np.clip(arr, 0, 255).astype(np.uint8)


def make_page(rng, np_rng, reg_fonts, bold_fonts, math_px, math_off, math_H):
    global _CUR_INK
    _CUR_INK = rng.randint(5, 45)
    bg_val = rng.randint(245, 255)
    im = Image.new("L", (W_IN, H_IN), color=bg_val)
    draw = ImageDraw.Draw(im)
    masks = np.zeros((N_CH, H_M, W_M), dtype=np.uint8)

    f_reg_path = rng.choice(reg_fonts)
    f_bold_path = rng.choice(bold_fonts)
    body_sz = rng.choice([8, 9, 10, 11, 12, 13])  # includes tiny_text (8-9px) & textbook (12-13px)
    head_sz = body_sz + rng.randint(2, 5)
    hf_sz = max(7, body_sz - 2)
    try:
        f_body = ImageFont.truetype(f_reg_path, body_sz)
        f_bold = ImageFont.truetype(f_bold_path, body_sz)
        f_head = ImageFont.truetype(f_bold_path, head_sz)
        f_hf = ImageFont.truetype(f_reg_path, hf_sz)
    except Exception:
        f_body = f_bold = f_head = f_hf = ImageFont.load_default()

    margin_x = rng.randint(20, 48)
    margin_top = rng.randint(16, 36)
    margin_bot = rng.randint(20, 36)
    usable_w = W_IN - 2 * margin_x

    # Header (75% of pages)
    y_start = margin_top
    if rng.random() < 0.75:
        hdr = f"{rng.choice(['Journal of Machine Learning', 'ArXiv Preprint 2026', 'Chapter 4: Linear Systems', 'IEEE Transactions'])}    {rng.randint(1, 450)}"
        y_end = draw_text_line(draw, masks, margin_x, y_start, usable_w, hdr, f_hf, is_hf=True)
        if rng.random() < 0.5:
            draw.line([(margin_x, y_end + 3), (W_IN - margin_x, y_end + 3)], fill=_CUR_INK, width=1)
        y_start = y_end + rng.randint(10, 18)

    # Footer (75% of pages)
    y_limit = H_IN - margin_bot
    if rng.random() < 0.75:
        fy = H_IN - margin_bot - hf_sz - 2
        ftr = f"Page {rng.randint(1, 999)}   —   {rng.choice(['Preprint', 'Confidential', 'Proceedings 2026', 'Section 3'])}"
        draw_text_line(draw, masks, margin_x + rng.randint(0, 60), fy, usable_w, ftr, f_hf, is_hf=True)
        y_limit = fy - rng.randint(8, 14)

    # Optional full-width title at top
    if rng.random() < 0.55:
        title = rng.choice(HEADINGS) + ": " + rand_sentence(rng, rng.randint(2, 5)).title()
        y_start = draw_text_line(draw, masks, margin_x, y_start, usable_w, title, f_head, is_heading=True) + rng.randint(8, 14)

    line_step = int(round(body_sz * rng.uniform(1.28, 1.55)))

    # Choose archetype:
    #   28%: dedicated financial/scientific/ruled table report (1 or 2 tables + prose)
    #   22%: vintage scanned book / 1910s typewriter letter (zero math, authentic scan noise & dark border)
    #   50%: 1/2/3-column academic & scientific paper with display math, headings, headers/footers, tables
    arch = rng.random()
    if arch < 0.28:
        cy = y_start
        for _ in range(rng.randint(1, 2)):
            if cy >= y_limit - 90:
                break
            cy = draw_text_line(draw, masks, margin_x, cy, usable_w,
                                rng.choice(["Consolidated Statements of Operations", "Balance Sheet Summary ($ in millions)",
                                            "Table 1: Assay & Strain Characterization", "Table 2: Financial Highlights"]),
                                f_head, is_heading=True) + rng.randint(5, 9)
            cy = draw_table(draw, masks, rng, margin_x, cy, usable_w, f_body, f_bold, dense_fin=True)
            if cy < y_limit - 35 and rng.random() < 0.7:
                for _ in range(rng.randint(1, 3)):
                    if cy >= y_limit - line_step:
                        break
                    draw_text_line(draw, masks, margin_x, cy, usable_w, rand_sentence(rng, 10), f_body)
                    cy += line_step
                cy += rng.randint(6, 10)
        arr = apply_scan_aug(np.asarray(im, dtype=np.uint8), rng, np_rng)
        return arr, masks

    old_scan_page = (arch < 0.50)
    # Choose column count: 1 (40%), 2 (45%), 3 (15%)
    r_col = rng.random()
    n_cols = 1 if (r_col < 0.40 or (old_scan_page and r_col < 0.70)) else (2 if r_col < 0.85 else 3)
    gutter = rng.randint(14, 24) if n_cols > 1 else 0
    col_w = (usable_w - gutter * (n_cols - 1)) // n_cols

    # Mark exact vertical column gutters (ch 7)
    if n_cols > 1:
        for c in range(n_cols - 1):
            gx0 = margin_x + (c + 1) * col_w + c * gutter
            gx1 = gx0 + gutter
            mark_box(masks, 7, gx0, y_start, gx1, y_limit)

    img_arr = np.asarray(im, dtype=np.uint8).copy()
    line_step = int(round(body_sz * rng.uniform(1.28, 1.55)))

    for c in range(n_cols):
        cx = margin_x + c * (col_w + gutter)
        cy = y_start
        while cy < y_limit - line_step - 8:
            ev = rng.random()
            if ev < 0.14 and cy < y_limit - 55:
                cy = draw_text_line(draw, masks, cx, cy, col_w, rng.choice(HEADINGS), f_head, is_heading=True)
                cy += rng.randint(5, 10)
            elif (not old_scan_page) and ev < 0.34 and cy < y_limit - 55:
                img_arr = np.asarray(im, dtype=np.uint8).copy()
                cy = paste_math_eq(img_arr, masks, math_px, math_off, math_H, rng, cx, cy, col_w)
                im = Image.fromarray(img_arr, mode="L")
                draw = ImageDraw.Draw(im)
            elif ev < (0.30 if old_scan_page else 0.50) and n_cols <= 2 and cy < y_limit - 90:
                cy = draw_table(draw, masks, rng, cx, cy, col_w, f_body, f_bold)
            else:
                n_lines = rng.randint(3, 7)
                for li in range(n_lines):
                    if cy >= y_limit - line_step:
                        break
                    w_cnt = max(4, int(col_w / max(body_sz * 0.45, 3.0)))
                    if li == n_lines - 1:
                        w_cnt = max(2, int(w_cnt * rng.uniform(0.35, 0.85)))
                    txt = rand_sentence(rng, w_cnt)
                    draw_text_line(draw, masks, cx, cy, col_w, txt, f_body)
                    cy += line_step
                cy += rng.randint(4, 9)

    arr = np.asarray(im, dtype=np.uint8)
    # Force stronger scan/speckle/border artifacts on vintage scan archetype
    if old_scan_page:
        arr = apply_scan_aug(arr, rng, np_rng)
        if rng.random() < 0.7:
            arr = apply_scan_aug(arr, rng, np_rng)
    else:
        arr = apply_scan_aug(arr, rng, np_rng)
    return arr, masks


def build_split(name, count, seed, reg_fonts, bold_fonts, math_split, prefix="pages_multi"):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    math_px, math_off, math_H = load_math_bank(math_split)
    imgs = np.empty((count, H_IN, W_IN), dtype=np.uint8)
    msks = np.empty((count, N_CH, H_M, W_M), dtype=np.uint8)
    t0 = time.time()
    for i in range(count):
        imgs[i], msks[i] = make_page(rng, np_rng, reg_fonts, bold_fonts, math_px, math_off, math_H)
        if (i + 1) % 100 == 0 or i + 1 == count:
            print(f"  [{name}] {i+1}/{count} pages ({time.time()-t0:.1f}s)", flush=True)
    out_path = os.path.join(OUT_DIR, f"{prefix}_{name}.npz")
    np.savez_compressed(out_path, img=imgs, mask=msks)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Saved {out_path} ({mb:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-val", type=int, default=120)
    ap.add_argument("--prefix", default="pages_multi_v3")
    a = ap.parse_args()
    reg_fonts, bold_fonts = find_fonts()
    print(f"Found {len(reg_fonts)} regular and {len(bold_fonts)} bold fonts", flush=True)
    build_split("train", a.n_train, 1101, reg_fonts, bold_fonts, "train", prefix=a.prefix)
    build_split("val", a.n_val, 1202, reg_fonts, bold_fonts, "val", prefix=a.prefix)


if __name__ == "__main__":
    main()
