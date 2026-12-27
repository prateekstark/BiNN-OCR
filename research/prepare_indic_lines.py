"""Printed lines in the 12 Indic languages, in every installed Unicode font that covers the script, with scan damage.

Text: phrases of the training set train13_v2 and words of mozhi_full (the Mozhi `train` split), never validation or test text.
Pillow must be built with Raqm, or conjuncts are drawn wrongly. Damage and cropping are those of prepare_print_lines.py.

    python research/prepare_indic_lines.py --chars warm.pt --n 400000 --out data/indic_print --jobs 8
    python research/prepare_indic_lines.py --chars warm.pt --n 150000 --out data/indic_joined --langs or:4,sa:4,kn:3,te:3,hi:2,bn:2,ml:1,gu:1 --joined 0.6
"""
import argparse, glob, json, os, random, re, sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import ImageFont, features

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_print_lines import H, MAX_W, damage, draw

SCRIPT = dict(hi=0x900, mr=0x900, sa=0x900, bn=0x980, **{"as": 0x980}, pa=0xA00, gu=0xA80, ta=0xB80, te=0xC00, kn=0xC80, ml=0xD00)
SCRIPT["or"] = 0xB00
DANDA = {"hi", "mr", "sa", "bn", "as", "pa", "or"}
WORDS = LINES = FONTS = OK = None
LANGS, JOINED, GROUPS = sorted(SCRIPT), 0.0, {}


def groups(words):
    """Words by the joined letters in them (consonants held together by a virama): drawn evenly, the rare joins come up as often as the common ones."""
    out = {}
    for w in set(words):
        for m in re.finditer(r"(?:[\u0900-\u0D7F][\u094D\u09CD\u0A4D\u0ACD\u0B4D\u0BCD\u0C4D\u0CCD\u0D4D])+[\u0900-\u0D7F]", w): out.setdefault(m[0], []).append(w)
    return [v[:200] for v in out.values()]


def init(*a):
    global WORDS, LINES, FONTS, OK, LANGS, JOINED, GROUPS
    WORDS, LINES, FONTS, OK, LANGS, JOINED, GROUPS = a
    cv2.setNumThreads(1)


def find_fonts():
    from fontTools.ttLib import TTFont
    out = {b: [] for b in set(SCRIPT.values())}
    for f in sorted(glob.glob("/usr/share/fonts/**/*.[ot]tf", recursive=True) + glob.glob("/content/fonts/**/*.[ot]tf", recursive=True)):
        n = os.path.basename(f).lower()
        if any(s in n for s in ("thin", "extralight", "extracondensed", "emoji", "symbol", "chilanka", "karumbi")): continue
        try: cm = set(TTFont(f, lazy=True, fontNumber=0).getBestCmap() or {})
        except Exception: continue
        for b in out:
            if len(cm & set(range(b, b + 0x80))) >= 55 or (b == 0xB80 and len(cm & set(range(b, b + 0x80))) >= 45): out[b].append((f, frozenset(cm)))
    return out


def phrase(pr, l):
    if pr.random() < 0.4 * (1 - JOINED): return " ".join(pr.choice(LINES[l]).split())
    n, b, o = pr.choice([1, 2, 3, 4, 5, 6, 8]), SCRIPT[l], []
    for _ in range(n):
        q = pr.random()
        if q < 0.05: w = "".join(chr((b + 0x66 if pr.random() < 0.5 else 0x30) + pr.randint(0, 9)) for _ in range(1)) if pr.random() < 0.3 else str(pr.randint(1, 9999))
        elif q < 0.08: w = "".join(chr(b + 0x66 + pr.randint(0, 9)) for _ in range(pr.randint(1, 4)))
        else: w = pr.choice(pr.choice(GROUPS[l])) if JOINED and GROUPS[l] and pr.random() < JOINED else pr.choice(WORDS[l])
        o.append(w + (pr.choice([",", ",", ".", ":", ";", "?", "!", "-"]) if pr.random() < 0.08 else ""))
    t = " ".join(o)
    if pr.random() < 0.12: t = pr.choice(["({})", '"{}"', "'{}'"]).format(t)
    if l in DANDA and pr.random() < 0.25: t += pr.choice(["।", " ।", "।"])
    return t


def batch(job):
    seed, n = job
    pr, r, out = random.Random(seed), np.random.default_rng(seed), []
    while len(out) < n:
        l = pr.choice(LANGS)
        t = phrase(pr, l)
        f, cm = pr.choice(FONTS[SCRIPT[l]])
        if not t or not set(t) <= OK or not {ord(c) for c in t if c not in "\u200c\u200d "} <= cm: continue
        px = pr.uniform(11, 20) if pr.random() < 0.5 else pr.uniform(20, 40)
        try: a = draw(t, ImageFont.truetype(f, max(16, round(px * 2)), layout_engine=ImageFont.Layout.RAQM), 1 if pr.random() < 0.06 else 0)
        except Exception: continue
        a = cv2.resize(a, (max(8, a.shape[1] // 2), max(8, a.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        a = damage(a, r)
        ys, xs = np.where(a < int(a.max()) * 0.62)
        if len(ys) < 8: continue
        m = r.integers(1, 6, 4)
        a = a[max(0, ys.min() - m[0]):ys.max() + 1 + m[1], max(0, xs.min() - m[2]):xs.max() + 1 + m[3]]
        w = max(8, round(a.shape[1] * H / a.shape[0]))
        if w > MAX_W or w // 4 < len(t) + sum(x == y for x, y in zip(t, t[1:])) + 1: continue
        out.append((cv2.resize(a, (w, H), interpolation=cv2.INTER_LINEAR).T.tobytes(), w, t, l))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chars", required=True)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--n", type=int, default=400000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--langs", default="", help="language:weight list; default all alike")
    ap.add_argument("--joined", type=float, default=0, help="share of words chosen by their joined letters")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    assert features.check("raqm"), "Pillow lacks Raqm: conjuncts would be wrong"
    if a.chars.endswith(".json"): k = json.load(open(a.chars, encoding="utf-8"))  # {"chars": ..., "langs": [...]}, for a Python without PyTorch
    else:
        import torch
        k = torch.load(a.chars, map_location="cpu", weights_only=False)
    langs, words, lines = [str(x) for x in k["langs"]], {}, {}
    for name, d in (("train13_v2", lines), ("mozhi_full", words)):
        z = np.load(f"{a.data}/{name}.npz", allow_pickle=True)
        zl = [str(x) for x in z["langs"]]
        for t, l in zip(z["text"], z["lang"]): d.setdefault(zl[l], []).append(str(t))
    for l in SCRIPT:
        if l not in words: words[l] = [w for t in lines[l] for w in t.split()]
    fnt = find_fonts()
    use = [l for q in a.langs.split(",") for l in [q.split(":")[0]] * int((q + ":1").split(":")[1])] if a.langs else sorted(SCRIPT)
    joined = {l: groups(words[l]) if a.joined else [] for l in set(use)}
    if a.joined: print({l: len(v) for l, v in joined.items()}, "joined letters", flush=True)
    print({hex(b): len(v) for b, v in fnt.items()}, "fonts per script", flush=True)
    off, text, lang = [0], [], []
    with Pool(a.jobs, init, (words, lines, fnt, set(k["chars"]), use, a.joined, joined)) as pool, open(a.out + ".bin", "wb") as f:
        for res in pool.imap_unordered(batch, [(a.seed * 1000003 + i, 250) for i in range(a.n // 250)]):
            for px, w, t, l in res:
                f.write(px)
                off.append(off[-1] + w)
                text.append(t)
                lang.append(langs.index(l))
            if len(text) % 50000 == 0: print(len(text), flush=True)
    np.savez_compressed(a.out + ".npz", off=np.asarray(off, np.int64), text=np.asarray(text, object), lang=np.asarray(lang, np.int64), langs=np.asarray(langs, object))
    print("done", len(text), "lines,", off[-1] * 32 >> 20, "MB")


if __name__ == "__main__":
    main()
