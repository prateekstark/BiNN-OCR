"""English lines as scans show them: small print, typewriting, old books, numbers and codes. H=32, same files as the other sets.

Text comes from public-domain books (Project Gutenberg, --text: plain text files or parquet with a text column) and from
number, code, address and table generators. Characters stay inside the recognizer's alphabet (--chars: a checkpoint).
Damage is the scan model of train_math_v4.py; the crop and its margin follow crop_line() in src/vision/line_detect.cpp.

    python research/prepare_print_lines.py --text books.parquet --chars warm.pt --n 350000 --out data/print_train --jobs 8
"""
import argparse, glob, os, random, re, sys, unicodedata
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H, MAX_W = 32, 960
LANGS_13 = None
cv2.setNumThreads(1)


def fonts():
    keep = ("serif", "roman", "times", "garamond", "libertin", "century", "schola", "pagella", "bonum", "termes", "oldstandard", "gyre", "caslon", "baskerv", "bodoni",
            "sans", "arial", "helvet", "heros", "adventor", "dejavu", "liberation", "roboto", "carlito", "caladea", "georgia", "charter", "utopia", "cmu", "lmroman", "lmsans",
            "mono", "courier", "cursor", "typewriter", "elite", "lmmono", "cousine", "tinos", "arimo", "gelasio", "crimson", "playfair", "lora", "merri", "vollkorn")
    skip = ("symbol", "emoji", "math", "devanagari", "bengali", "tamil", "arabic", "cjk", "thai", "hebrew", "ornament", "dingbat", "condensedextra", "barcode", "ancient", "smcp", "caps-", "unslanted", "dunhill", "demi condensed")
    out = {"mono": [], "print": []}
    for f in glob.glob("/usr/share/fonts/**/*.[ot]tf", recursive=True) + glob.glob("/usr/share/texmf/fonts/**/*.otf", recursive=True) + glob.glob("/content/fonts/**/*.[ot]tf", recursive=True):
        n = f.lower()
        if any(s in n for s in skip) or not any(k in n for k in keep): continue
        try:
            ft = ImageFont.truetype(f, 24)
            a, b = np.asarray(ft.getmask("Q")), np.asarray(ft.getmask("g"))
            if a.shape == b.shape and (a == b).all(): continue  # shows the same box for every letter
        except Exception: continue
        out["mono" if any(s in n for s in ("mono", "courier", "cursor", "typewriter", "elite", "cousine")) else "print"].append(f)
    return out


def made_up(r):
    """Text that prose lacks: figures, codes, addresses, references, headings."""
    num = lambda: r.choice([f"{r.randint(0, 99999):,}", f"{r.randint(0, 9999)}.{r.randint(0, 99):02d}", str(r.randint(0, 9999)), f"${r.randint(1, 9999):,}.{r.randint(0, 99):02d}", f"({r.randint(1, 9999):,})",
                            f"{r.randint(0, 100)}%", f"{r.uniform(0, 100):.1f}%", f"-{r.uniform(0, 10):.2f}", f"{r.uniform(0, 1):.3f}", f"{r.randint(1, 12)}/{r.randint(1, 28)}/{r.randint(1890, 2025)}"])
    mon = "January February March April May June July August September October November December Jan. Feb. Mar. Apr. Aug. Sept. Oct. Nov. Dec.".split()
    code = lambda: "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789" + ("-/." if i else "")) for i in range(r.randint(3, 11)))
    k = r.randint(0, 9)
    if k <= 2: return " ".join(num() for _ in range(r.randint(1, 8)))
    if k == 3: return f"{r.choice(mon)} {r.randint(1, 31)}, {r.randint(1780, 2026)}"
    if k == 4: return " ".join(code() for _ in range(r.randint(1, 4)))
    if k == 5: return f"{r.choice(['No.', 'Vol.', 'p.', 'pp.', 'Fig.', 'Table', 'Sec.', 'Art.', 'Case No.', 'Ref.', 'Form'])} {code() if r.random() < .4 else r.randint(1, 999)}" + (f", {r.randint(1, 999)}-{r.randint(1, 999)}" if r.random() < .4 else "")
    if k == 6: return f"{r.randint(1, 9999)} {r.choice(['Main', 'Elm', 'Oak', 'Park', 'High', 'King', 'Water', 'Church'])} {r.choice(['Street', 'St.', 'Avenue', 'Ave.', 'Road', 'Rd.'])}, {r.choice(['Boston, MA', 'New York, N.Y.', 'Chicago, Ill.', 'London', 'Austin, TX'])} {r.randint(10000, 99999)}"
    if k == 7: return f"({r.randint(200, 999)}) {r.randint(200, 999)}-{r.randint(0, 9999):04d}" + (f"  ext. {r.randint(1, 999)}" if r.random() < .3 else "")
    if k == 8: return f"{''.join(r.choice('abcdefghijklmnoprstuvw') for _ in range(r.randint(3, 9)))}{r.choice(['@', '.'])}{''.join(r.choice('abcdefghijklmnoprstuvw') for _ in range(r.randint(3, 9)))}.{r.choice(['com', 'org', 'gov', 'edu', 'net'])}"
    return f"{r.choice('ABCDEFGHJKLMNPRSTW')}. {r.choice('ABCDEFGHJKLMNPRSTW')}. " + f"[{r.randint(1, 99)}]"


def damage(a, r):
    """Like damage() in train_math_v4.py; `a` is a gray line at its final pixel size."""
    if r.random() < 0.12: return a
    up = float(r.uniform(1.6, 2.6))
    b = cv2.resize(np.pad(a, 6, constant_values=255), None, fx=up * float(r.uniform(.93, 1.08)), fy=up, interpolation=cv2.INTER_CUBIC)
    h, w = b.shape
    if r.random() < 0.6:
        t = float(r.normal(0, 0.004))
        b = cv2.warpAffine(b, np.float32([[1, float(r.normal(0, 0.03)), 0], [t, 1, -t * w / 2]]), (w, h), borderValue=255)
    x = cv2.GaussianBlur(1.0 - b.astype(np.float32) / 255.0, (0, 0), float(r.uniform(0.4, 1.35)))
    field = lambda s, k: cv2.resize(r.normal(0, s, (max(2, h // k + 2), max(2, w // k + 2))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    ink = x[x > 0.15]
    pk = float(np.percentile(ink, 85)) if len(ink) else 1.0
    th = float(r.uniform(0.30, 0.64)) * pk
    x += field(float(r.uniform(0, 0.13)), int(r.integers(4, 14))) * (x > 0.12)
    x += field(float(r.uniform(0, 0.10)), 2)
    if r.random() < 0.45:
        x = (x > th).astype(np.float32)
        if r.random() < 0.3:
            n = r.random(x.shape)
            x[n < 0.0015], x[n > 0.9985] = 1, 0
    elif r.random() < 0.7: x = 1 / (1 + np.exp(-float(r.uniform(4, 14)) * (x - th)))
    f = 1 / up
    x = cv2.resize(x, (max(8, round(w * f)), max(6, round(h * f))), interpolation=cv2.INTER_AREA if r.random() < 0.75 else cv2.INTER_LINEAR)
    paper, black = (255.0, 0.0) if r.random() < 0.5 else (float(r.uniform(165, 252)), float(r.uniform(0, 100)))
    y = paper + (black - paper) * np.clip(x, 0, 1)
    if paper < 254: y += r.normal(0, float(r.uniform(0, 7)), y.shape) + np.linspace(-1, 1, y.shape[1])[None] * float(r.normal(0, 8))
    y = np.clip(y, 0, 255).astype(np.uint8)
    if r.random() < 0.3: y = cv2.imdecode(cv2.imencode(".jpg", y, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(35, 90))])[1], 0)
    return y


def draw(t, ft, bold, track=0.0):
    """`track`: extra space after every letter, in font sizes. Letter-spaced type otherwise reads as single letters."""
    if track:
        at, x = [], 0.0
        for a, b in zip(t, t[1:] + " "):
            at.append(x)
            x += ft.getlength(a + b) - ft.getlength(b) + track * ft.size  # keeps the kerning
        _, y0, _, y1 = ft.getbbox(t)
        im = Image.new("L", (int(x) + 40, y1 - y0 + 24), 255)
        d = ImageDraw.Draw(im)
        for a, u in zip(t, at): d.text((14 + u, 12 - y0), a, font=ft, fill=0, stroke_width=bold)
        return np.asarray(im)
    x0, y0, x1, y1 = ft.getbbox(t)
    im = Image.new("L", (x1 - x0 + 24, y1 - y0 + 24), 255)
    ImageDraw.Draw(im).text((12 - x0, 12 - y0), t, font=ft, fill=0, stroke_width=bold)
    return np.asarray(im)


TXT = FNT = OK = None


def init(txt, fnt, ok):
    global TXT, FNT, OK
    TXT, FNT, OK = txt, fnt, ok
    cv2.setNumThreads(1)


def sentence(pr):
    if pr.random() < 0.20: return made_up(pr)
    p = pr.choice(TXT).split()
    n = pr.choice([1, 2, 3, 5, 7, 9, 11, 13, 15])
    i = pr.randint(0, max(0, len(p) - n))
    t = " ".join(p[i:i + n])
    q = pr.random()
    return t.upper() if q < 0.09 else t.title() if q < 0.12 else t


def batch(job):
    seed, n = job
    pr, r, out = random.Random(seed), np.random.default_rng(seed), []
    while len(out) < n:
        t = " ".join(sentence(pr).split())
        if not t or not set(t) <= OK: continue
        kind = "mono" if pr.random() < 0.28 and FNT["mono"] else "print"
        px = pr.uniform(8.5, 16) if pr.random() < 0.55 else pr.uniform(16, 38)  # font size in page pixels: half of the lines are small
        try:
            ft = ImageFont.truetype(pr.choice(FNT[kind]), max(12, round(px * 2)))
            a = draw(t, ft, 1 if pr.random() < 0.06 else 0)
        except Exception: continue
        if kind == "mono" and pr.random() < 0.5:  # typewriter: uneven strikes
            k = max(2, round(px * 1.2))
            f = r.uniform(0.45, 1.0, a.shape[1] // k + 1).repeat(k)[:a.shape[1]]
            a = (255 - (255 - a.astype(np.float32)) * f[None]).astype(np.uint8)
        a = cv2.resize(a, (max(8, a.shape[1] // 2), max(8, a.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        a = damage(a, r)
        ys, xs = np.where(a < int(a.max()) * 0.62)
        if len(ys) < 8: continue
        m = r.integers(1, 6, 4)
        a = a[max(0, ys.min() - m[0]):ys.max() + 1 + m[1], max(0, xs.min() - m[2]):xs.max() + 1 + m[3]]
        if r.random() < 0.15:  # tails of the line above or below
            e = int(max(1, round(a.shape[0] * r.uniform(0.04, 0.14))))
            row, s = np.full((e, a.shape[1]), int(np.percentile(a, 90)), np.uint8), a[-e - 3:-3] if a.shape[0] > e + 4 else None
            if s is not None and s.shape[0] == e: row = np.roll(s, int(r.integers(5, 60)), 1)
            a = np.vstack([row, a]) if r.random() < 0.5 else np.vstack([a, row])
        w = max(8, round(a.shape[1] * H / a.shape[0]))
        if w > MAX_W or w // 4 < len(t) + sum(x == y for x, y in zip(t, t[1:])) + 1: continue
        out.append((cv2.resize(a, (w, H), interpolation=cv2.INTER_LINEAR).T.tobytes(), w, t))
    return out


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", required=True)
    ap.add_argument("--chars", required=True)
    ap.add_argument("--n", type=int, default=350000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    k = torch.load(a.chars, map_location="cpu", weights_only=False)
    langs, ok = [str(x) for x in k["langs"]], set(k["chars"])
    if a.text.endswith(".parquet"):
        import pyarrow.parquet as pq
        f = pq.ParquetFile(a.text)
        col = [c for c in f.schema_arrow.names if c.lower() == "text"][0]
        docs = []
        for b in f.iter_batches(batch_size=8, columns=[col]):
            docs += b.column(0).to_pylist()
            if len(docs) >= 600: break
    else: docs = [open(p, encoding="utf-8", errors="ignore").read() for p in glob.glob(a.text)]
    tr = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2014": "-", "\u2013": "-", "_": ""})
    if "\u2019" in ok: tr = str.maketrans({"_": ""})
    rng, para = random.Random(0), []
    for d in docs:
        ps = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", d[2000:-4000])]
        ps = [unicodedata.normalize("NFC", p).translate(tr) for p in ps if len(p) > 60 and "gutenberg" not in p.lower()]
        para += rng.sample(ps, min(len(ps), 500))
    fnt = fonts()
    print(len(docs), "books,", len(para), "paragraphs,", {q: len(v) for q, v in fnt.items()}, "fonts", flush=True)
    off, text = [0], []
    with Pool(a.jobs, init, (para, fnt, ok)) as pool, open(a.out + ".bin", "wb") as f:
        for res in pool.imap_unordered(batch, [(a.seed * 1000003 + i, 250) for i in range(a.n // 250)]):
            for px, w, t in res:
                f.write(px)
                off.append(off[-1] + w)
                text.append(t)
            if len(text) % 50000 == 0: print(len(text), flush=True)
    np.savez_compressed(a.out + ".npz", off=np.asarray(off, np.int64), text=np.asarray(text, object), lang=np.full(len(text), langs.index("en"), np.int64), langs=np.asarray(langs, object))
    print("done", len(text), "lines,", off[-1] * 32 >> 20, "MB")


if __name__ == "__main__":
    main()
