"""Generate 12,000 authentic historical/old-scan prose & scanned-table-row lines (H=32)
for fine-tuning BiNN-OCR on degraded 19th/20th-century books, faded letterpress,
speckled paper, and old ruled/borderless tables.

Saves compact research/data/old_scans_train.{bin,npz} (~95 MB).
"""
import argparse, glob, os, random, time, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

WORDS = (
    "the of and to in a is that for it as was with be by on not he this are or from at "
    "which but we an have they one all their there been has more when who will can would "
    "upon shall must may such those these wherein thereof hereby aforesaid government "
    "parliament council treaty republic empire province district county parish village "
    "century year month january february march april june july august september october "
    "november december chapter section volume edition london paris berlin calcutta bombay "
    "madras new york boston cambridge oxford university society journal proceedings report "
    "committee commission treasury revenue expenditure surplus deficit balance account "
    "interest principal capital stock shares bonds railway telegraph steamship cotton wheat "
    "population census census-return agriculture manufacture commerce export import tariff "
    "observation experiment apparatus temperature pressure velocity gravity electricity "
    "specimen genus species family order class natural history botanical museum library "
    "manuscript chronicle archive inscription monument architecture cathedral abbey"
).split()

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIV", "XV", "XVIII", "XIX", "XX"]
ITEMS = [
    "Total Revenue", "Net Surplus", "Customs Duties", "Excise Tax", "Railway Receipts",
    "Public Debt", "Interest Paid", "Exports (Cotton)", "Imports (Grain)", "Population",
    "Northern District", "Southern Province", "Eastern Division", "Western County",
    "Ordinary Shares", "Preference Stock", "Cash in Hand", "Reserve Fund", "Depreciation",
    "Operating Cost", "Gross Profit", "Net Income", "Capital Outlay", "Annual Rent",
]


TYPEWRITER_LINES = [
    "Dear Sir: The regional committee sends you warm greetings on the completion of the annual report.",
    "We request that all branch offices submit their quarterly ledger statements before Friday noon.",
    "It would be a great convenience if you could confirm your attendance at the autumn conference.",
    "All members of the faculty and alumni association are invited to the centennial lecture series.",
    "Please remember that in 1908 the board approved the construction of the northern railway depot.",
    "Of course, we understand that prior administrative duties must take precedence over this visit.",
    "Yours very truly, Secretary of the Historical Preservation Society, Boston, Massachusetts.",
    "Central Technical Institute, Founded 1842, Main Street, Springfield, May 14, 1919.",
    "First National Bank Building, Office of the Treasurer, Third Avenue, Chicago, October 8, 1923.",
    "Public infrastructure remains a vital question here; six hundred delegates attended the forum.",
    "Many citizens will welcome the new municipal library when construction concludes next spring.",
    "We submit this formal petition requesting an inspection of the western canal embankment.",
]


def find_serif_fonts():
    serifs, monos = [], []
    for root in ("/usr/share/fonts/truetype/freefont", "/usr/share/fonts/truetype/liberation",
                 "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/firacode"):
        serifs.extend(glob.glob(os.path.join(root, "*Serif*.ttf")))
        monos.extend(glob.glob(os.path.join(root, "*Mono*.ttf")))
        monos.extend(glob.glob(os.path.join(root, "*FiraCode*.ttf")))
    if not serifs:
        serifs = monos
    if not monos:
        monos = serifs
    return sorted(set(serifs)), sorted(set(monos))


def make_text(rng: random.Random):
    r = rng.random()
    if r < 0.45:
        # Historical prose / book line (with dates, Roman numerals, hyphenation, citations)
        n = rng.randint(5, 11)
        ws = [rng.choice(WORDS) for _ in range(n)]
        if rng.random() < 0.35:
            ws[0] = ws[0].capitalize()
        if rng.random() < 0.25:
            ws.insert(rng.randint(1, len(ws)), str(rng.randint(1780, 1965)))
        if rng.random() < 0.2:
            ws.insert(rng.randint(0, len(ws)), f"Vol. {rng.choice(ROMAN)},")
        if rng.random() < 0.2:
            ws[-1] = ws[-1] + rng.choice([".", ",", ";", ":", "-"])
        if rng.random() < 0.12:
            return " ".join(ws).upper()
        return " ".join(ws)
    elif r < 0.72:
        # Old financial / census / ledger table row
        item = rng.choice(ITEMS)
        c1 = f"{rng.randint(1, 999):,}.{rng.randint(0,99):02d}"
        c2 = f"{rng.randint(1, 999):,}" if rng.random() < 0.5 else f"({rng.randint(1, 99)}.{rng.randint(0,9)})"
        c3 = f"{rng.uniform(-15, 45):.1f}%"
        sep = rng.choice(["  ", "   ", "    "])
        if rng.random() < 0.3:
            return f"{rng.randint(1850, 1955)}{sep}{c1}{sep}{c2}{sep}{c3}"
        return f"{item}{sep}{c1}{sep}{c2}"
    elif r < 0.88:
        # Table of contents / index with dot leaders or page ranges
        ch = f"CHAPTER {rng.choice(ROMAN)}." if rng.random() < 0.5 else f"{rng.randint(1, 45)}."
        title = " ".join(rng.choice(WORDS).capitalize() for _ in range(rng.randint(2, 4)))
        dots = " . " * rng.randint(2, 4) if rng.random() < 0.4 else "   "
        return f"{ch} {title}{dots}{rng.randint(1, 580)}"
    else:
        # Historical footnote / citation / currency / date header
        return rng.choice([
            f"pp. {rng.randint(10,400)}-{rng.randint(401,550)}, {rng.choice(['London', 'Oxford', 'Boston', 'Paris'])}, {rng.randint(1820,1945)}.",
            f"Table {rng.choice(ROMAN)}: Annual Statement of Accounts ({rng.randint(1870,1935)}-{rng.randint(1936,1950)})",
            f"Total: ${rng.randint(10,999)},{rng.randint(100,999)}.{rng.randint(0,99):02d} ({rng.uniform(1,99):.2f}%)",
            f"No. {rng.randint(1,999)} — {rng.choice(WORDS).capitalize()} & {rng.choice(WORDS).capitalize()} Co., Ltd.",
        ])


def degrade_old_scan(arr: np.ndarray, rng: random.Random, np_rng: np.random.Generator, is_table: bool) -> np.ndarray:
    """Apply authentic 19th/20th-century book scan & old-table degradations."""
    h, w = arr.shape
    x = arr.astype(np.float32)

    # Optional faint horizontal/vertical table rule fragment (30% on table rows)
    if is_table and rng.random() < 0.35:
        rule_v = rng.uniform(40.0, 130.0)
        if rng.random() < 0.65:
            ry = rng.choice([0, 1, h - 2, h - 1])
            x[ry, :] = np.minimum(x[ry, :], rule_v)
        else:
            rx = rng.randint(4, max(5, w - 5))
            x[:, rx] = np.minimum(x[:, rx], rule_v)

    # Low-DPI downsample -> upsample blur (60%)
    if rng.random() < 0.60:
        im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "L")
        sc = rng.uniform(0.48, 0.80)
        im = im.resize((max(8, int(w * sc)), max(12, int(h * sc))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        x = np.asarray(im, dtype=np.float32)

    # Morphological ink erosion (broken thin serif stems) or dilation (heavy letterpress bleed)
    im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "L")
    m_r = rng.random()
    if m_r < 0.35:
        # Erode dark ink = MaxFilter on white-bg image (breaks thin strokes!)
        e = np.asarray(im.filter(ImageFilter.MaxFilter(3)), dtype=np.float32)
        a = rng.uniform(0.35, 0.70)
        x = (1.0 - a) * x + a * e
    elif m_r < 0.65:
        # Dilate dark ink = MinFilter (heavy ink bleed!)
        d = np.asarray(im.filter(ImageFilter.MinFilter(3)), dtype=np.float32)
        a = rng.uniform(0.25, 0.55)
        x = (1.0 - a) * x + a * d

    # Slight rotation/skew (±2.0 deg)
    if rng.random() < 0.50:
        im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "L")
        im = im.rotate(rng.uniform(-2.0, 2.0), resample=Image.BILINEAR, fillcolor=255)
        x = np.asarray(im, dtype=np.float32)

    # Aged/yellowed paper contrast drop + uneven lighting ramp
    bg = rng.uniform(155.0, 240.0)
    fg = rng.uniform(25.0, 95.0)
    x = fg + (x / 255.0) * (bg - fg)
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = x + rng.uniform(-22.0, 22.0) * gx + rng.uniform(-12.0, 12.0) * gy

    # Reverse-page show-through ghost (30%)
    if rng.random() < 0.30:
        ghost = np.fliplr(arr).astype(np.float32)
        ghost = np.roll(ghost, rng.randint(-6, 6), axis=0)
        alpha = rng.uniform(0.08, 0.22)
        x = x * (1.0 - alpha) + (bg - (255.0 - ghost) * 0.45) * alpha

    # Sensor noise + foxing / aged-paper speckle
    x += np_rng.normal(0.0, rng.uniform(3.0, 12.0), size=x.shape).astype(np.float32)
    if rng.random() < 0.55:
        sp = np_rng.random(x.shape) < rng.uniform(0.004, 0.015)
        x[sp] = np_rng.uniform(20.0, 110.0, size=int(sp.sum())).astype(np.float32)

    return np.clip(x, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--seed", type=int, default=303)
    a = ap.parse_args()

    serifs_p, monos_p = find_serif_fonts()
    print(f"Found {len(serifs_p)} serif + {len(monos_p)} typewriter/mono fonts", flush=True)
    loaded_serif = [ImageFont.truetype(p, sz) for p in serifs_p for sz in (18, 22, 26, 30)]
    loaded_mono = [ImageFont.truetype(p, sz) for p in monos_p for sz in (18, 22, 26, 30)]

    def gen_split(prefix, count, seed):
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        imgs, texts = [], []
        t0 = time.time()
        while len(imgs) < count:
            use_mono = rng.random() < 0.45
            if use_mono and rng.random() < 0.35:
                # Realistic 1910s typewritten correspondence / uppercase letterhead phrases
                base = rng.choice(TYPEWRITER_LINES)
                ws = base.split()
                if len(ws) > 6 and rng.random() < 0.6:
                    st = rng.randint(0, max(0, len(ws) - 6))
                    ws = ws[st:st + rng.randint(5, min(10, len(ws) - st))]
                txt = " ".join(ws)
                if rng.random() < 0.15:
                    txt = txt.upper()
            else:
                txt = make_text(rng)
            txt = unicodedata.normalize("NFC", txt)
            is_tbl = ("  " in txt) or ("$" in txt) or ("%" in txt)
            font = rng.choice(loaded_mono if use_mono else loaded_serif)
            im = Image.new("L", (1024, 72), 255)
            ImageDraw.Draw(im).text((8, 12), txt, fill=0, font=font)
            arr = np.asarray(im, dtype=np.uint8)
            ink = arr < 245
            if not ink.any():
                continue
            ys, xs = np.where(ink)
            crop = Image.fromarray(arr[max(0, int(ys.min()) - 2):int(ys.max()) + 3,
                                       max(0, int(xs.min()) - 3):int(xs.max()) + 4], "L")
            cw, ch = crop.size
            if cw < 8 or ch < 6:
                continue
            th = rng.randint(21, 27)
            nw = max(8, int(round(cw * (th / ch))))
            if nw > 472:
                continue
            W = ((nw + 8 + 3) // 4) * 4
            canvas = np.full((32, W), 255, dtype=np.uint8)
            y0 = (32 - th) // 2 + rng.randint(-1, 1)
            y0 = max(0, min(32 - th, y0))
            canvas[y0:y0 + th, 4:4 + nw] = np.asarray(crop.resize((nw, th), Image.BILINEAR), dtype=np.uint8)
            canvas = degrade_old_scan(canvas, rng, np_rng, is_tbl)
            imgs.append(canvas)
            texts.append(txt)
            if len(imgs) % 3000 == 0:
                print(f"  [{prefix}] rendered {len(imgs)}/{count} ({time.time()-t0:.1f}s)", flush=True)

        off = np.zeros(len(imgs) + 1, dtype=np.int64)
        for i, im in enumerate(imgs):
            off[i + 1] = off[i] + im.shape[1]
        bin_path = os.path.join(OUT_DIR, f"{prefix}.bin")
        mm = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=(int(off[-1]), 32))
        for i, im in enumerate(imgs):
            mm[off[i]:off[i + 1]] = im.T
        mm.flush()
        del mm

        npz_path = os.path.join(OUT_DIR, f"{prefix}.npz")
        np.savez_compressed(npz_path, off=off, text=np.asarray(texts, dtype=object),
                            lang=np.zeros(len(texts), dtype=np.int64),
                            langs=np.asarray(["en"], dtype=object))
        print(f"Saved {prefix}: N={len(imgs)}, bin={os.path.getsize(bin_path)/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)

    gen_split("old_scans_train", a.n, a.seed)
    gen_split("old_scans_val", a.n_val, a.seed + 999)


if __name__ == "__main__":
    main()
