"""Render line crops for the recognizer search. FIXED: the search loop never edits this file.

  /usr/bin/python3 research/prepare.py            (system Python: Pango)

Writes research/data/{train,val}.npz. Text buckets by sentence hash: frozen test < 64 <= search val < 96 <= train.
Fonts: TEST_FONTS never appear; VAL_FONTS appear only in val, so val measures unseen text AND unseen fonts.
"""
import functools, os, random, sys, time, unicodedata
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/data/gen")
import hashlib
import numpy as np
import make_pages as mp
from fontlist import TEST_FONTS, font_chars
from make_pages import Pango, PangoCairo, cairo

LANGS = ["en", "hi", "bn", "ta"]           # M3 is Hindi + English; Bengali and Tamil add a conjunct and a non-conjunct script
VAL_FONTS = {"en": ["FreeSerif"], "hi": ["Lohit Devanagari"], "bn": ["Lohit Bengali"], "ta": ["Samyak Tamil"]}
TRAIN_FONTS = {
    "en": ["Noto Sans", "Noto Serif", "Liberation Sans", "DejaVu Serif", "Liberation Mono", "FreeSans", "Ubuntu"],
    "hi": ["Noto Sans Devanagari", "Samanata", "Nakula", "Sahadeva", "Samyak Devanagari", "FreeSans", "Chandas"],
    # Not Mitra, Akaash or Ani: they misplace marks or break conjuncts.
    "bn": ["Noto Sans Bengali", "FreeSans", "Jamrul", "FreeSerif", "Lohit Assamese"],
    "ta": ["Noto Sans Tamil", "Lohit Tamil Classical", "FreeSans", "FreeSerif"]}
H, MAXW = 32, 512
N_TRAIN, N_VAL = 8000, 500                  # per language


def bucket(s): return hashlib.sha256(unicodedata.normalize("NFC", s).encode()).digest()[0]


def pool(lang, lo, hi):
    keep = mp.in_test_bucket
    mp.in_test_bucket = lambda s: lo <= bucket(s) < hi
    try: return mp.sentences(lang)
    finally: mp.in_test_bucket = keep


surf = cairo.ImageSurface(cairo.FORMAT_RGB24, 1400, 120); cr = cairo.Context(surf); lay = PangoCairo.create_layout(cr)


@functools.lru_cache(None)
def any_face_chars(f):
    """Characters in any face; render() drops lines the chosen face cannot draw."""
    import subprocess
    out = set()
    for x in subprocess.run(["fc-list", f":family={f}", "--format", "%{charset}\n"], capture_output=True, text=True).stdout.splitlines():
        for q in x.split():
            lo, _, hi = q.partition("-"); out |= set(map(chr, range(int(lo, 16), int(hi or lo, 16) + 1)))
    return out


def render(rng, text, family):
    cr.set_source_rgb(1, 1, 1); cr.paint(); cr.set_source_rgb(0, 0, 0)
    d = Pango.FontDescription(); d.set_family(family)
    d.set_absolute_size(rng.uniform(22, 40) * Pango.SCALE)
    if rng.random() < 0.2: d.set_weight(Pango.Weight.BOLD)
    lay.set_font_description(d); lay.set_attributes(Pango.AttrList.from_string("0 -1 fallback false"))
    lay.set_text(text, -1)
    if lay.get_unknown_glyphs_count(): return None
    ink, _ = lay.get_pixel_extents()
    if ink.width < 8 or ink.width > 1380 or ink.height < 6 or ink.height > 100: return None
    cr.set_source_rgb(0, 0, 0); cr.move_to(8 - ink.x, 8 - ink.y); PangoCairo.show_layout(cr, lay); surf.flush()
    a = np.ndarray((120, 1400, 4), np.uint8, surf.get_data(), strides=(120 and surf.get_stride(), 4, 1))[:, :, 1]
    p = [rng.randint(0, 5) for _ in range(4)]
    a = a[8 - p[0]:8 + ink.height + p[1], 8 - p[2]:8 + ink.width + p[3]]
    from PIL import Image
    w = max(8, round(a.shape[1] * H / a.shape[0] * rng.uniform(0.92, 1.08)))
    if w > MAXW: return None
    return np.asarray(Image.fromarray(a.copy()).resize((w, H), Image.BILINEAR))


def build(split, lo, hi, n, fonts):
    imgs, texts, langs = [], [], []
    for lang in LANGS:
        rng = random.Random(f"{split}/{lang}")
        S = pool(lang, lo, hi); fam = []
        for f in fonts[lang]:
            assert f not in TEST_FONTS[lang]
            c = any_face_chars(f)
            ok = [s for s in S if set(s) - {"‌", "‍"} <= c]
            if len(ok) >= 20: fam.append((f, ok))
            else: print("font covers too little, skipped:", lang, f, len(ok))
        assert fam, lang
        k = tries = 0
        while k < n:
            tries += 1; assert tries < 60 * n, lang
            f, ok = rng.choice(fam); w = rng.choice(ok).split()
            m = rng.randint(1, 8); i = rng.randint(0, max(0, len(w) - m)); t = " ".join(w[i:i + m])
            if not mp.well_formed(t): continue
            a = render(rng, t, f)
            # CTC needs enough frames: stride 4, and one blank between equal neighbours
            if a is None or a.shape[1] // 4 < len(t) + sum(x == y for x, y in zip(t, t[1:])) + 1: continue
            imgs.append(a); texts.append(t); langs.append(LANGS.index(lang)); k += 1
        print(split, lang, "sentences", len(S), "fonts", [f for f, _ in fam], "kept", f"{n / tries:.2f}", flush=True)
    off = np.cumsum([0] + [a.shape[1] for a in imgs])
    np.savez(f"{R}/research/data/{split}.npz", px=np.concatenate(imgs, 1), off=off, text=np.array(texts), lang=np.array(langs))


if __name__ == "__main__":
    os.makedirs(R + "/research/data", exist_ok=True); t = time.time()
    build("val", 64, 96, N_VAL, VAL_FONTS); build("train", 96, 256, N_TRAIN, TRAIN_FONTS)
    print(f"{time.time() - t:.0f} s")
