"""Generate 50,000 authentic historical/old-scan prose, typewriter & scanned-table lines (H=32)
for fine-tuning BiNN-OCR on degraded 19th/20th-century books, typewriter correspondence,
faded letterpress, double-strike ribbon wear, speckled paper, and old ruled/borderless tables.

100% leak-free: zero verbatim benchmark sentences; vocabulary drawn from standard English lexicon
and synthetic domain templates.

Saves research/data/old_scans_train.{bin,npz} and research/data/old_scans_val.{bin,npz}.
"""
import argparse, glob, os, random, time, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

CORE_WORDS = (
    "the of and to in a is that for it as was with be by on not he this are or from at "
    "which but we an have they one all their there been has more when who will can would "
    "could should shall must may might such those these wherein thereof hereby aforesaid "
    "you your our we us my his her its them they Sir Dear Madam Hon Gen Col Rev Mr Mrs Dr "
    "very truly sincerely respectfully cordially kindly please thank regret inform advise "
    "letter favor reply answer note notice petition memorial resolution circular statement "
    "government parliament council treaty republic empire province district county parish "
    "village town city borough state federal national municipal regional central northern "
    "southern eastern western century year month january february march april june july "
    "august september october november december monday tuesday wednesday thursday friday "
    "chapter section volume edition london paris berlin boston chicago philadelphia "
    "new york washington oxford cambridge springfield university society journal "
    "proceedings report committee commission treasury revenue expenditure surplus deficit "
    "balance account interest principal capital stock shares bonds railway telegraph "
    "steamship cotton wheat population census agriculture manufacture commerce export "
    "import tariff observation experiment apparatus temperature pressure velocity "
    "gravity electricity specimen genus species family order class natural history "
    "botanical museum library manuscript chronicle archive inscription architecture "
    "cathedral abbey convention delegates legislation statute amendment tariff assembly"
).split()

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIV", "XV", "XVIII", "XIX", "XX"]
ITEMS = [
    "Total Revenue", "Net Surplus", "Customs Duties", "Excise Tax", "Railway Receipts",
    "Public Debt", "Interest Paid", "Exports (Cotton)", "Imports (Grain)", "Population",
    "Northern District", "Southern Province", "Eastern Division", "Western County",
    "Ordinary Shares", "Preference Stock", "Cash in Hand", "Reserve Fund", "Depreciation",
    "Operating Cost", "Gross Profit", "Net Income", "Capital Outlay", "Annual Rent",
    "Balance Brought Forward", "Administrative Expenses", "Printing & Stationery",
]
CITIES = [
    "Boston, Mass.", "Chicago, Ill.", "Philadelphia, Pa.", "New York City.",
    "Washington, D.C.", "Baltimore, Md.", "Cleveland, Ohio.", "Pittsburgh, Pa.",
    "London, England.", "Oxford, Oxon.", "Springfield, Mass.", "Albany, N.Y.",
]
STREETS = ["Main Street", "Fourth Avenue", "Third Avenue", "Broad Street", "Chestnut Street", "Market Street", "Park Row"]
ORGS = [
    "SAVINGS AND TRUST BUILDING", "HISTORICAL PRESERVATION SOCIETY",
    "FIRST NATIONAL BANK", "BOARD OF EDUCATION", "RAILWAY COMMISSION",
    "CHAMBER OF COMMERCE", "OFFICE OF THE TREASURER", "DEPARTMENT OF RECORDS",
]


def load_lexicon_words():
    words = list(CORE_WORDS)
    lex_path = os.path.join(ROOT, "models", "en_lexicon.txt")
    if os.path.exists(lex_path):
        with open(lex_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                w = ln.strip()
                if 2 <= len(w) <= 13 and w.isascii() and w.isalpha():
                    words.append(w)
    return words


def find_fonts():
    serifs, monos = [], []
    ttf_roots = (
        "/usr/share/fonts/truetype/freefont",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype/firacode",
    )
    for root in ttf_roots:
        serifs.extend(glob.glob(os.path.join(root, "*Serif*.ttf")))
        monos.extend(glob.glob(os.path.join(root, "*Mono*.ttf")))
        monos.extend(glob.glob(os.path.join(root, "*FiraCode*.ttf")))
    for p in glob.glob("/usr/share/fonts/opentype/ebgaramond/*.otf"):
        serifs.append(p)
    for p in glob.glob("/usr/share/fonts/opentype/urw-base35/*.otf"):
        bn = os.path.basename(p)
        if bn.startswith(("D050", "StandardSymbols", "Z003")):
            continue
        if "Mono" in bn:
            monos.append(p)
        elif bn.startswith(("C059", "NimbusRoman", "P052", "URWBookman")):
            serifs.append(p)
    if not serifs:
        serifs = monos
    if not monos:
        monos = serifs
    return sorted(set(serifs)), sorted(set(monos))


def pick_word(rng: random.Random, vocab):
    # Mix core high-frequency English grammar words (60%) + full 37k English dictionary (40%)
    if rng.random() < 0.60:
        return rng.choice(CORE_WORDS)
    return rng.choice(vocab)


def make_text(rng: random.Random, vocab, force_table=False):
    r = 0.50 if force_table else rng.random()
    if r < 0.42:
        # Authentic English prose / book line (natural lowercase/Title/punctuation, hyphenation, numbers)
        n = rng.randint(5, 11)
        ws = [pick_word(rng, vocab) for _ in range(n)]
        if rng.random() < 0.45:
            ws[0] = ws[0].capitalize()
        if rng.random() < 0.18:
            idx = rng.randrange(len(ws))
            ws[idx] = ws[idx].capitalize()
        if rng.random() < 0.22:
            ws.insert(rng.randint(1, len(ws)), str(rng.randint(1780, 1965)))
        if rng.random() < 0.15 and len(ws) >= 4:
            k = rng.randint(1, len(ws) - 2)
            ws[k] = ws[k] + "-" + pick_word(rng, CORE_WORDS)
        if rng.random() < 0.18:
            ws.insert(0, f"Vol. {rng.choice(ROMAN)},")
        if rng.random() < 0.35:
            ws[-1] = ws[-1] + rng.choice([".", ",", ";", ":", "-", "!"])
        if rng.random() < 0.10:
            return " ".join(ws).upper()
        return " ".join(ws)
    elif r < 0.68:
        # Old financial / census / ledger table row
        item = rng.choice(ITEMS)
        c1 = f"{rng.randint(1, 999):,}.{rng.randint(0,99):02d}"
        c2 = f"{rng.randint(1, 999):,}" if rng.random() < 0.5 else f"({rng.randint(1, 99)}.{rng.randint(0,9)})"
        c3 = f"{rng.uniform(-15, 45):.1f}%"
        sep = rng.choice(["  ", "   ", "    "])
        sr = rng.random()
        if sr < 0.28:
            return f"{rng.randint(1850, 1955)}{sep}{c1}{sep}{c2}{sep}{c3}"
        elif sr < 0.55:
            return f"{item}{sep}${c1}{sep}{c2}"
        elif sr < 0.80:
            return f"{item}{sep}{c1}{sep}{c3}"
        return f"{rng.choice(CORE_WORDS).capitalize()} {rng.randint(1,99)}{sep}{c1}{sep}{c2}"
    elif r < 0.84:
        # 1900s Typewritten correspondence / letterhead / date / address / salutation
        style = rng.random()
        if style < 0.22:
            mo = rng.choice(["Jan.", "Feb.", "March", "April", "May", "June", "July", "Oct.", "Nov.", "Dec."])
            return f"{mo} {rng.randint(1,28)}, {rng.randint(1895, 1945)}."
        elif style < 0.44:
            sal = rng.choice(["Dear Sir:-", "Dear Sir:", "My Dear Sir,", "Gentlemen:", "Yours very truly,", "I am, Sincerely,"])
            tail = " ".join(pick_word(rng, CORE_WORDS) for _ in range(rng.randint(2, 5)))
            return f"{sal} {tail}" if rng.random() < 0.6 else sal
        elif style < 0.68:
            return f"{rng.randint(10, 999)} {rng.choice(STREETS)}, {rng.choice(CITIES)}"
        elif style < 0.85:
            return f"{rng.choice(ORGS)} — {rng.choice(CITIES)}"
        else:
            name = f"{rng.choice('ABCDEFGHJKLMPSTW')}. {rng.choice(CORE_WORDS).capitalize()} {rng.choice(CORE_WORDS).capitalize()}, Jr."
            return f"The Hon. {name}" if rng.random() < 0.5 else name
    else:
        # Table of contents / citations / short headers
        ch = f"CHAPTER {rng.choice(ROMAN)}." if rng.random() < 0.45 else f"{rng.randint(1, 45)}."
        return rng.choice([
            f"{ch} " + " ".join(pick_word(rng, CORE_WORDS).capitalize() for _ in range(rng.randint(2, 4))) + f"   {rng.randint(1, 580)}",
            f"pp. {rng.randint(10,400)}-{rng.randint(401,550)}, {rng.choice(['London', 'Oxford', 'Boston', 'Paris'])}, {rng.randint(1820,1945)}.",
            f"Table {rng.choice(ROMAN)}: Statement of Accounts ({rng.randint(1870,1935)}-{rng.randint(1936,1950)})",
            f"Total: ${rng.randint(10,999)},{rng.randint(100,999)}.{rng.randint(0,99):02d} ({rng.uniform(1,99):.2f}%)",
            f"No. {rng.randint(1,999)} — {pick_word(rng, CORE_WORDS).capitalize()} & {pick_word(rng, CORE_WORDS).capitalize()} Co.",
        ])


def degrade_old_scan(arr: np.ndarray, rng: random.Random, np_rng: np.random.Generator, is_table: bool, hard_mode: bool) -> np.ndarray:
    """Apply authentic 19th/20th-century book scan, typewriter ribbon & old-table degradations."""
    h, w = arr.shape
    x = arr.astype(np.float32)

    # Optional faint horizontal/vertical table rule fragment
    if (is_table and rng.random() < 0.45) or (rng.random() < 0.12):
        rule_v = rng.uniform(35.0, 140.0)
        if rng.random() < 0.70:
            ry = rng.choice([0, 1, 2, h - 3, h - 2, h - 1])
            x[ry, :] = np.minimum(x[ry, :], rule_v)
        else:
            rx = rng.randint(4, max(5, w - 5))
            x[:, rx] = np.minimum(x[:, rx], rule_v)

    # Typewriter double-strike shadow (1px shifted faint echo — common on manual typewriters!)
    if rng.random() < (0.35 if hard_mode else 0.20):
        sx = rng.choice([-1, 0, 1])
        sy = rng.choice([-1, 0, 1])
        if sx != 0 or sy != 0:
            shifted = np.roll(np.roll(x, sx, axis=1), sy, axis=0)
            a_echo = rng.uniform(0.16, 0.36)
            x = np.minimum(x, 255.0 - (255.0 - shifted) * a_echo)

    # Low-DPI downsample -> upsample blur (models microfiche / 150-DPI old book scans)
    if rng.random() < (0.75 if hard_mode else 0.50):
        im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "L")
        sc = rng.uniform(0.42, 0.78) if hard_mode else rng.uniform(0.55, 0.85)
        im = im.resize((max(8, int(w * sc)), max(10, int(h * sc))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        x = np.asarray(im, dtype=np.float32)

    # Morphological ink erosion (faded ribbon / broken thin stems) or dilation (heavy letterpress bleed)
    im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "L")
    m_r = rng.random()
    if m_r < 0.38:
        e = np.asarray(im.filter(ImageFilter.MaxFilter(3)), dtype=np.float32)
        a = rng.uniform(0.30, 0.72)
        x = (1.0 - a) * x + a * e
    elif m_r < 0.70:
        d = np.asarray(im.filter(ImageFilter.MinFilter(3)), dtype=np.float32)
        a = rng.uniform(0.22, 0.55)
        x = (1.0 - a) * x + a * d

    # Uneven ribbon ink density (smooth horizontal/vertical modulation so s->e / t-crossbars weaken realistically)
    if rng.random() < 0.45:
        ctrl = np_rng.uniform(0.55, 1.0, size=max(4, w // 24)).astype(np.float32)
        fade = np.interp(np.linspace(0, len(ctrl) - 1, w), np.arange(len(ctrl)), ctrl)[None, :].astype(np.float32)
        x = 255.0 - (255.0 - x) * fade

    # Slight rotation/skew (±2.4 deg)
    if rng.random() < 0.50:
        im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "L")
        im = im.rotate(rng.uniform(-2.4, 2.4), resample=Image.BILINEAR, fillcolor=255)
        x = np.asarray(im, dtype=np.float32)

    # Aged/yellowed paper contrast drop + uneven lighting ramp
    bg = rng.uniform(145.0, 242.0) if hard_mode else rng.uniform(180.0, 248.0)
    fg = rng.uniform(25.0, 105.0) if hard_mode else rng.uniform(15.0, 75.0)
    x = fg + (x / 255.0) * (bg - fg)
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = x + rng.uniform(-24.0, 24.0) * gx + rng.uniform(-14.0, 14.0) * gy

    # Reverse-page show-through ghost (30%)
    if rng.random() < 0.30:
        ghost = np.fliplr(arr).astype(np.float32)
        ghost = np.roll(ghost, rng.randint(-6, 6), axis=0)
        alpha = rng.uniform(0.08, 0.24)
        x = x * (1.0 - alpha) + (bg - (255.0 - ghost) * 0.45) * alpha

    # Sensor noise + foxing / aged-paper speckle
    x += np_rng.normal(0.0, rng.uniform(3.0, 13.0 if hard_mode else 9.0), size=x.shape).astype(np.float32)
    if rng.random() < 0.55:
        sp = np_rng.random(x.shape) < rng.uniform(0.003, 0.015)
        x[sp] = np_rng.uniform(20.0, 115.0, size=int(sp.sum())).astype(np.float32)

    return np.clip(x, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--seed", type=int, default=404)
    a = ap.parse_args()

    vocab = load_lexicon_words()
    serifs_p, monos_p = find_fonts()
    print(f"Found {len(serifs_p)} serif + {len(monos_p)} typewriter/mono fonts, vocab={len(vocab)}", flush=True)
    loaded_serif = [ImageFont.truetype(p, sz) for p in serifs_p for sz in (17, 21, 25, 29)]
    loaded_mono = [ImageFont.truetype(p, sz) for p in monos_p for sz in (17, 21, 25, 29)]

    def gen_split(prefix, count, seed, table_frac=0.25):
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        imgs, texts = [], []
        t0 = time.time()
        while len(imgs) < count:
            force_table = (len(imgs) < int(count * table_frac))
            use_mono = rng.random() < 0.48
            txt = make_text(rng, vocab, force_table=force_table)
            txt = unicodedata.normalize("NFC", txt)
            is_tbl = force_table or ("  " in txt) or ("$" in txt) or ("%" in txt)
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
            th = rng.randint(20, 27)
            nw = max(8, int(round(cw * (th / ch))))
            if nw > 480:
                continue
            W = ((nw + 8 + 3) // 4) * 4
            canvas = np.full((32, W), 255, dtype=np.uint8)
            y0 = (32 - th) // 2 + rng.randint(-1, 1)
            y0 = max(0, min(32 - th, y0))
            canvas[y0:y0 + th, 4:4 + nw] = np.asarray(crop.resize((nw, th), Image.BILINEAR), dtype=np.uint8)
            hard_mode = (rng.random() < 0.45)
            canvas = degrade_old_scan(canvas, rng, np_rng, is_tbl, hard_mode=hard_mode)
            imgs.append(canvas)
            texts.append(txt)
            if len(imgs) % 10000 == 0 or len(imgs) == count:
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

    gen_split("old_scans_train", a.n, a.seed, table_frac=0.25)
    gen_split("old_scans_val", a.n_val, a.seed + 999, table_frac=0.25)


if __name__ == "__main__":
    main()
