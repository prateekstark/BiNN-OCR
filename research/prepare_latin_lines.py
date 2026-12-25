"""Printed lines in 18 European languages in Latin script, and lines with signs that English text needs (section, degree, copyright,
fractions, check boxes), with scan damage.

Text: the first articles of each Wikipedia (dataset wikimedia/wikipedia, CC BY-SA); every 40th article is kept for validation only.
Half of the phrases are cut around a letter that plain English does not have. Damage and cropping are those of prepare_print_lines.py.

    python research/prepare_latin_lines.py --chars wide.pt --n 500000 --out data/latin_print --val data/latin_val --jobs 8
"""
import argparse, glob, os, random, re, sys, unicodedata
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_print_lines import H, MAX_W, damage, draw, fonts, made_up

LANGS = "de fr es it pt nl pl cs sk hu ro tr hr sl sv da no fi".split()
TRACK = 0.0  # share of letter-spaced lines
TXT = FNT = OK = None


def init(*a):
    global TXT, FNT, OK, TRACK
    TXT, FNT, OK, TRACK = a
    cv2.setNumThreads(1)


def articles(lang, want=700):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    out = []
    f = sorted(fs.glob(f"datasets/wikimedia/wikipedia/20231101.{lang}/train-*.parquet"))[0]
    with fs.open(f, block_size=8 << 20) as h:
        q = pq.ParquetFile(h)
        for i in range(q.num_row_groups):
            out += [t for t in q.read_row_group(i, columns=["text"]).column(0).to_pylist() if len(t) > 1500]
            if len(out) >= want: break
    return [unicodedata.normalize("NFC", t) for t in out[:want]]


def signs(r):
    n = r.randint(1, 999)
    word = lambda: r.choice(["Company", "Press", "Inc.", "Ltd.", "Institute", "Labs", "Group", "University", "Books", "Media"])
    return r.choice([
        lambda: f"§ {n}", lambda: f"§§ {n}-{n + r.randint(1, 20)}", lambda: f"{r.randint(1, 50)} U.S.C. § {n}({r.choice('abcdef')})({r.randint(1, 9)})", lambda: f"Code § {n}.{r.randint(1, 99)}", lambda: f"¶ {n}",
        lambda: f"{r.randint(-30, 400)} °C", lambda: f"{r.randint(-30, 400)}°F", lambda: f"{r.randint(0, 180)}° {r.randint(0, 59)}' {r.choice('NSEW')}", lambda: f"© {r.randint(1950, 2026)} {word()}", lambda: f"Copyright © {r.randint(1950, 2026)}",
        lambda: f"{word()}® {word()}", lambda: f"{word()}™", lambda: f"{r.randint(1, 20)}{r.choice('½¼¾')} {r.choice(['cups', 'in.', 'inches', 'miles', 'hours', 'tsp'])}", lambda: f"{n} {r.choice(['m²', 'km²', 'cm³', 'm³', 'ft²', 'µm', 'µg/L'])}",
        lambda: f"{r.choice('□☐☑☒')} {r.choice(['Yes', 'No', 'N/A', 'Male', 'Female', 'Other', 'Approved', 'Single', 'Married'])} {r.choice('□☐☑☒')} {r.choice(['No', 'Yes', 'Unknown', 'Pending'])}",
        lambda: f"{r.choice('■●○▪·')} {word()} {word()}", lambda: f"№ {n}", lambda: f"¥{n},{r.randint(100, 999)}", lambda: f"{r.randint(1, 99)}¢", lambda: f"{r.uniform(0, 9):.1f} ‰"])()


def phrase(pr):
    q = pr.random()
    if q < 0.16:
        t = signs(pr)
        return t if pr.random() < 0.5 else f"{' '.join(pr.choice(TXT['en']).split()[:pr.randint(1, 6)])} {t}"
    if q < 0.20: return made_up(pr)
    p = pr.choice(TXT["books"] if "books" in TXT and pr.random() < 0.5 else TXT[pr.choice([l for l in TXT if l not in ("en", "books")])])
    n = pr.choice([1, 2, 3, 5, 7, 9, 11, 13])
    at = [i for i, w in enumerate(p) if not w.isascii()] if pr.random() < 0.5 else []
    i = max(0, pr.choice(at) - pr.randint(0, n - 1)) if at else pr.randint(0, max(0, len(p) - n))
    t = " ".join(p[i:i + n])
    c = pr.random()
    return t.upper() if c < 0.09 and "ß" not in t and "ı" not in t else t


def batch(job):
    seed, n = job
    pr, r, out = random.Random(seed), np.random.default_rng(seed), []
    while len(out) < n:
        t = unicodedata.normalize("NFC", " ".join(phrase(pr).split()))
        if not t or not set(t) <= OK: continue
        fit = None
        for _ in range(12):
            f, cm, mono = pr.choice(FNT)
            if {ord(c) for c in t} <= cm: fit = f; break
        if not fit: continue
        px = pr.uniform(8.5, 16) if pr.random() < 0.55 else pr.uniform(16, 38)
        track = pr.choice([pr.uniform(-0.03, 0.05), pr.uniform(0.05, 0.16), pr.uniform(0.1, 0.3)]) if pr.random() < TRACK else 0.0
        try: a = draw(t, ImageFont.truetype(fit, max(12, round(px * 2))), 1 if pr.random() < 0.06 else 0, track)
        except Exception: continue
        a = cv2.resize(a, (max(8, a.shape[1] // 2), max(8, a.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        a = damage(a, r)
        if TRACK and r.random() < 0.15:  # faint print
            lo, hi = float(r.uniform(0.35, 0.7)), float(np.percentile(a, 95))
            a = np.clip(hi - (hi - a.astype(np.float32)) * lo, 0, 255).astype(np.uint8)
        ys, xs = np.where(a < int(a.max()) * 0.62)
        if len(ys) < 8: continue
        m = r.integers(1, 6, 4)
        a = a[max(0, ys.min() - m[0]):ys.max() + 1 + m[1], max(0, xs.min() - m[2]):xs.max() + 1 + m[3]]
        w = max(8, round(a.shape[1] * H / a.shape[0]))
        if w > MAX_W or w // 4 < len(t) + sum(x == y for x, y in zip(t, t[1:])) + 1: continue
        out.append((cv2.resize(a, (w, H), interpolation=cv2.INTER_LINEAR).T.tobytes(), w, t))
    return out


def write(out, jobs, n, args, langs, seed):
    off, text = [0], []
    with Pool(jobs, init, args) as pool, open(out + ".bin", "wb") as f:
        for res in pool.imap_unordered(batch, [(seed * 1000003 + i, 250) for i in range(n // 250)]):
            for px, w, t in res:
                f.write(px)
                off.append(off[-1] + w)
                text.append(t)
            if len(text) % 50000 == 0: print(len(text), flush=True)
    np.savez_compressed(out + ".npz", off=np.asarray(off, np.int64), text=np.asarray(text, object), lang=np.full(len(text), langs.index("en"), np.int64), langs=np.asarray(langs, object))
    print("done", out, len(text), "lines,", off[-1] * 32 >> 20, "MB", flush=True)


def main():
    import torch
    from fontTools.ttLib import TTFont
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chars", required=True)
    ap.add_argument("--n", type=int, default=500000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--track", type=float, default=0.0, help="share of letter-spaced lines; also adds faint print")
    ap.add_argument("--more", default="", help="further Wikipedia languages, comma list")
    ap.add_argument("--books", default="", help="parquet file with English books for half of the lines")
    ap.add_argument("--articles", type=int, default=700)
    ap.add_argument("--n-val", type=int, default=3000)
    a = ap.parse_args()
    k = torch.load(a.chars, map_location="cpu", weights_only=False)
    langs, ok = [str(x) for x in k["langs"]], set(k["chars"])
    words = lambda docs: [p.split() for d in docs for p in re.split(r"\n+", d) if len(p) > 60]
    train, val = {}, {}
    for l in LANGS + [x for x in a.more.split(",") if x]:
        d = articles(l, a.articles)
        train[l], val[l] = words(x for i, x in enumerate(d) if i % 40), words(d[::40])
        print(l, len(d), "articles,", len(train[l]), "paragraphs", flush=True)
    en = ["see the terms of", "according to the rules in", "as defined under", "heat the oven to", "all rights reserved", "as set out in the provisions of", "a sample of about", "please check one"]
    train["en"] = val["en"] = en
    if a.books:
        import pyarrow.parquet as pq
        f = pq.ParquetFile(a.books)
        col = [c for c in f.schema_arrow.names if c.lower() == "text"][0]
        b = [t for x in f.iter_batches(batch_size=8, columns=[col]) for t in x.column(0).to_pylist()][-400:]  # not the books of print_train
        train["books"] = words(t[2000:-4000] for i, t in enumerate(b) if i % 20)
        val["books"] = words(t[2000:-4000] for t in b[::20])
    fnt = []
    for kind, fs in fonts().items():
        for f in fs:
            try: fnt.append((f, frozenset(TTFont(f, lazy=True, fontNumber=0).getBestCmap() or {}), kind == "mono"))
            except Exception: pass
    print(len(fnt), "fonts,", sum(0x159 in c for _, c, _ in fnt), "with Czech letters", flush=True)
    write(a.val, a.jobs, a.n_val, (val, fnt, ok, a.track), langs, 99)
    write(a.out, a.jobs, a.n, (train, fnt, ok, a.track), langs, a.seed)


if __name__ == "__main__":
    main()
