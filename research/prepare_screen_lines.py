"""Lines of small print as pictures on web pages show them: letters of 6 to 12 pixels, pale and soft. H=32, same files as the other sets.

Text comes from the cells of real tables (files of get_tables.py; papers of the benchmark are left out) and from printed-line
text generators. A line is drawn at its small size, damaged as pictures are (gray ink, few gray levels, JPEG), then prepared as
the parser does it: enlarged with a Lanczos filter, contrast stretched (enlarge_small_print() in tools/binnocr_server.cpp), cropped.

    python research/prepare_screen_lines.py --tables pubtab.jsonl.gz fintab.jsonl.gz --chars v16rl.pt --n 300000 --out data/screen_train --val data/screen_val
"""
import argparse, gzip, json, os, random, sys, unicodedata
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_print_lines import H, MAX_W, fonts, made_up

TXT = FNT = OK = None


def phrases(words):
    """Texts of the cells: words of one line with no more than a space between them."""
    out, line = [], []
    for w in sorted(words, key=lambda w: (round((w[1] + w[3]) / 2 / max(4, 0.5 * (w[3] - w[1]))), w[0])):
        if line and (abs(w[1] + w[3] - line[-1][1] - line[-1][3]) > 0.6 * (w[3] - w[1]) or not -2 < w[0] - line[-1][2] < 0.5 * (w[3] - w[1])):
            out.append(" ".join(x[4] for x in line)); line = []
        line.append(w)
    if line: out.append(" ".join(x[4] for x in line))
    return [" ".join(unicodedata.normalize("NFC", t.replace("\xa0", " ")).split()) for t in out]


def init(txt, fnt, ok):
    global TXT, FNT, OK
    TXT, FNT, OK = txt, fnt, ok
    cv2.setNumThreads(1)


def number(r):
    """The forms in which a lost point or bracket changes the value."""
    f = lambda d=None: f"{r.uniform(0, 10 ** r.randint(0, 3)):.{r.randint(1, 3) if d is None else d}f}"
    d = r.randint(1, 3)
    return r.choice([lambda: f(), lambda: f"{f(d)} ({f(d)})", lambda: f"{f(d)} ± {f(d)}", lambda: f"{f(d)} ({f(d)}–{f(d)})", lambda: f"{f(d)} ({f(d)}-{f(d)})", lambda: f"{r.randint(0, 999)} ({f(1)})", lambda: f"{r.randint(0, 999)} ({f(1)}%)",
                     lambda: f"{f(1)} [{f(1)}]", lambda: f"n = {r.randint(1, 9999)}", lambda: f"(n = {r.randint(1, 999)})", lambda: f"P < 0.{r.choice(['05', '01', '001', '0001'])}", lambda: f"0.{r.randint(0, 999):03d}", lambda: f"<0.{r.choice(['05', '01', '001'])}",
                     lambda: f"−{f(d)}", lambda: f"-{f(d)}", lambda: "n (%)", lambda: f"{r.randint(0, 100)}%", lambda: f"{r.randint(1, 99)},{r.randint(0, 999):03d}", lambda: f"{f(d)}{r.choice(['*', '**', '***', 'a', 'b'])}", lambda: f"{f(d)}/{f(d)}", lambda: f"{f(d)}-{f(d)}"])()


def pick(r):
    q = r.random()
    if q < 0.30: return number(r)
    if q < 0.36: return made_up(r)
    t = r.choice(TXT)
    if q < 0.46: t += " " + r.choice(TXT)
    return t


def small(t, r, g):
    """The line in black on white at its final small size, float 0 (paper) to 1 (ink)."""
    px = r.uniform(6.5, 9.5) if r.random() < 0.6 else r.uniform(9.5, 13)
    f = r.choice(FNT["mono"] if r.random() < 0.04 and FNT["mono"] else FNT["print"])
    if r.random() < 0.45:  # drawn at this size, as browsers do
        k = 1
        ft = ImageFont.truetype(f, max(7, round(px)))
    else:  # a larger picture made smaller
        k = r.choice([2, 3, 4])
        ft = ImageFont.truetype(f, round(px * k))
    x0, y0, x1, y1 = ft.getbbox(t)
    im = Image.new("L", (x1 - x0 + 16 * k, y1 - y0 + 12 * k), 0)
    ImageDraw.Draw(im).text((8 * k - x0 + r.random(), 6 * k - y0 + r.random()), t, font=ft, fill=255, stroke_width=1 if k > 1 and r.random() < 0.15 else 0)
    a = np.asarray(im, np.float32) / 255
    if k > 1: a = cv2.resize(a, (max(8, round(a.shape[1] / k)), max(8, round(a.shape[0] / k))), interpolation=r.choice([cv2.INTER_AREA, cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if r.random() < 0.25: a = cv2.GaussianBlur(a, (0, 0), r.uniform(0.25, 0.6))
    return np.clip(a * r.uniform(0.9, 1.3), 0, 1)


def picture(a, r, g):
    paper = 255.0 if r.random() < 0.7 else r.uniform(205, 252)
    ink = r.uniform(0, 60) if r.random() < 0.5 else r.uniform(60, 150)
    y = paper + (ink - paper) * a
    q = r.random()
    if q < 0.35: y = cv2.imdecode(cv2.imencode(".jpg", np.clip(y, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 92)])[1], 0).astype(np.float32)
    elif q < 0.6: n = r.choice([4, 6, 8, 16]); y = np.round(y / 255 * n) / n * 255  # few colours, as in GIF pictures
    if r.random() < 0.15: y = y + g.normal(0, r.uniform(1, 6), y.shape)
    return np.clip(y, 0, 255).astype(np.uint8)


def prepared(y, r):
    ys = np.where(y.min(1) < y.max() * 0.75)[0]
    h = max(5, ys.max() - ys.min() + 1) if len(ys) else y.shape[0]
    k = float(np.clip(26 / h, 1.5, 3)) * r.uniform(0.85, 1.15)
    way = r.random()
    b = cv2.resize(y, None, fx=k, fy=k, interpolation=cv2.INTER_LANCZOS4 if way < 0.7 else cv2.INTER_CUBIC if way < 0.85 else cv2.INTER_LINEAR if way < 0.95 else cv2.INTER_NEAREST).astype(np.float32)
    if r.random() < 0.8:
        lo, hi = np.percentile(b, r.uniform(1, 6)), np.percentile(b, 90)  # a line holds more ink than a page
        if hi - lo > 40: b = np.clip((b - lo) / (hi - lo), 0, 1) ** r.uniform(1.4, 2.2) * 255
    return np.clip(b, 0, 255).astype(np.uint8)


def batch(job):
    seed, n = job
    r, g, out = random.Random(seed), np.random.default_rng(seed), []
    while len(out) < n:
        t = " ".join(pick(r).split())
        if not t or len(t) > 110 or not set(t) <= OK: continue
        try: a = prepared(picture(small(t, r, g), r, g), r)
        except Exception: continue
        ys, xs = np.where(a < int(a.max()) * 0.62)
        if len(ys) < 8: continue
        m = g.integers(1, 6, 4)
        a = a[max(0, ys.min() - m[0]):ys.max() + 1 + m[1], max(0, xs.min() - m[2]):xs.max() + 1 + m[3]]
        if a.shape[0] < 8: continue
        w = max(8, round(a.shape[1] * H / a.shape[0]))
        if w > MAX_W or w // 4 < len(t) + sum(x == y for x, y in zip(t, t[1:])) + 1: continue
        out.append((cv2.resize(a, (w, H), interpolation=cv2.INTER_LINEAR).T.tobytes(), w, t))
    return out


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", nargs="*", default=[])
    ap.add_argument("--cells", default="", help="texts of an earlier call (--save-cells) instead of --tables")
    ap.add_argument("--save-cells", default="", help="only write a sample of the cell texts to this file")
    ap.add_argument("--chars", required=True)
    ap.add_argument("--n", type=int, default=300000)
    ap.add_argument("--out", default="")
    ap.add_argument("--val", default="")
    ap.add_argument("--n-val", type=int, default=2500)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-tables", type=int, default=60000)
    a = ap.parse_args()
    k = torch.load(a.chars, map_location="cpu", weights_only=False)
    langs, ok = [str(x) for x in k["langs"]], set(k["chars"])
    banned = set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "table_benchmark_papers.json"))))
    txt = {"train": [], "val": []}
    if a.cells: txt = json.load(gzip.open(a.cells, "rt"))
    for f in a.tables:
        for i, l in enumerate(gzip.open(f, "rt")):
            if i >= a.max_tables: break
            d = json.loads(l)
            source = d["id"].split("_")[0]
            if source in banned: continue
            txt["val" if sum(map(ord, source)) % 20 == 0 else "train"] += [t for t in phrases(d["words"]) if t and set(t) <= ok]
    if a.save_cells:
        pick_n = random.Random(0)
        json.dump({q: pick_n.sample(v, min(len(v), 600000 if q == "train" else 60000)) for q, v in txt.items()}, gzip.open(a.save_cells, "wt"))
        return
    fnt = fonts()
    print({q: len(v) for q, v in txt.items()}, "cell texts,", {q: len(v) for q, v in fnt.items()}, "fonts", flush=True)
    for part, name, n in (("val", a.val, a.n_val), ("train", a.out, a.n)):
        if not name: continue
        off, text = [0], []
        with Pool(a.jobs, init, (txt[part], fnt, ok)) as pool, open(name + ".bin", "wb") as f:
            for res in pool.imap_unordered(batch, [(a.seed * 1000003 + i + (10 ** 8 if part == "val" else 0), 250) for i in range(max(1, n // 250))]):
                for px, w, t in res: f.write(px); off.append(off[-1] + w); text.append(t)
                if len(text) % 50000 == 0: print(len(text), flush=True)
        np.savez_compressed(name + ".npz", off=np.asarray(off, np.int64), text=np.asarray(text, object), lang=np.full(len(text), langs.index("en"), np.int64), langs=np.asarray(langs, object))
        print("done", part, len(text), "lines,", off[-1] * 32 >> 20, "MB", flush=True)


if __name__ == "__main__":
    main()
