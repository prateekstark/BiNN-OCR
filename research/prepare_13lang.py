"""Render 13-language line crops for the full multilingual BiNN-OCR recognizer.

  /usr/bin/python3 research/prepare_13lang.py

Writes research/data/train13.{bin,npz} and research/data/val13.npz.
Strictly excludes TEST_FONTS and respects the frozen test text bucket (hash < 64).
"""
import os, random, sys, time
import numpy as np
from PIL import Image

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/research")
sys.path.insert(0, R + "/data/gen")
import prepare as P
from fontlist import TEST_FONTS

LANGS13 = ["en", "hi", "mr", "sa", "bn", "as", "gu", "pa", "or", "ta", "te", "kn", "ml"]

VAL_FONTS13 = {
    "en": ["FreeSerif"],
    "hi": ["Lohit Devanagari"], "mr": ["Lohit Devanagari"], "sa": ["Lohit Devanagari"],
    "bn": ["Lohit Bengali"], "as": ["Lohit Bengali"],
    "gu": ["Lohit Gujarati"],
    "pa": ["Lohit Gurmukhi"],
    "or": ["ori1Uni"],
    "ta": ["Samyak Tamil"],
    "te": ["Lohit Telugu"],
    "kn": ["Lohit Kannada"],
    "ml": ["Lohit Malayalam"],
}

TRAIN_FONTS13 = {
    "en": ["Noto Sans", "Noto Serif", "Liberation Sans", "DejaVu Serif", "Liberation Mono", "FreeSans", "Ubuntu"],
    "hi": ["Noto Sans Devanagari", "Samanata", "Nakula", "Sahadeva", "Samyak Devanagari", "FreeSans", "Chandas"],
    "mr": ["Noto Sans Devanagari", "Samanata", "Nakula", "Sahadeva", "Samyak Devanagari", "FreeSans"],
    "sa": ["Noto Sans Devanagari", "Samanata", "Nakula", "Sahadeva", "Chandas"],
    "bn": ["Noto Sans Bengali", "FreeSans", "Jamrul", "FreeSerif", "Lohit Assamese"],
    "as": ["Noto Sans Bengali", "FreeSans", "Jamrul", "FreeSerif", "Lohit Assamese"],
    "gu": ["Noto Sans Gujarati", "Kalapi", "Rekha", "Samyak Gujarati", "aakar", "padmaa"],
    "pa": ["FreeSans", "FreeSerif", "FreeMono"],
    "or": ["Noto Sans Oriya", "FreeSerif"],
    "ta": ["Noto Sans Tamil", "Lohit Tamil Classical", "FreeSans", "FreeSerif"],
    "te": ["Noto Sans Telugu", "Dhurjati", "Gidugu", "Gurajada", "LakkiReddy", "Mallanna", "NTR"],
    "kn": ["Noto Sans Kannada", "Navilu", "FreeSerif"],
    "ml": ["Noto Sans Malayalam", "AnjaliOldLipi", "Chilanka", "Meera", "Keraleeyam", "FreeSerif"],
}

N_TRAIN, N_VAL = 3000, 200  # per language -> 39,000 train lines, 2,600 val lines
D = R + "/research/data"


def build_split(name, n_per_lang, lo, hi, font_map, memmap=False):
    off, texts, langs = [0], [], []
    chunks = []
    bin_path = f"{D}/{name}.bin"
    fbin = open(bin_path + ".tmp", "wb") if memmap else None
    t0 = time.time()
    for li, lang in enumerate(LANGS13):
        rng = random.Random(f"13lang/{name}/{lang}")
        S = P.pool(lang, lo, hi)
        if len(S) < 20:
            # Fallback for small catalogs (sa/or): still strictly >= 64 (never frozen test!)
            S = P.pool(lang, 64, 256)
        fam = []
        for f in font_map[lang]:
            assert f not in TEST_FONTS[lang], f"leak: {f} in TEST_FONTS[{lang}]"
            c = P.any_face_chars(f)
            ok = [s for s in S if set(s) - {"\u200c", "\u200d"} <= c]
            if len(ok) >= 5:
                fam.append((f, ok))
        assert fam, f"no usable fonts for {lang} ({name})"
        got, tries = 0, 0
        while got < n_per_lang and tries < n_per_lang * 12:
            tries += 1
            f, ok = rng.choice(fam)
            s = rng.choice(ok)
            arr = P.render(rng, s, f)
            if arr is None:
                continue
            if memmap:
                fbin.write(arr.T.tobytes())
            else:
                chunks.append(arr)
            off.append(off[-1] + arr.shape[1])
            texts.append(s)
            langs.append(li)
            got += 1
        print(f"  [{name}] {lang}: {got} lines ({len(fam)} fonts) {time.time()-t0:.1f}s", flush=True)
    if memmap:
        fbin.close()
        os.replace(bin_path + ".tmp", bin_path)
        np.savez(f"{D}/{name}.npz", off=np.array(off, np.int64),
                 text=np.array(texts, dtype=object), lang=np.array(langs, np.int32),
                 langs=np.array(LANGS13, dtype=object))
    else:
        px = np.concatenate(chunks, axis=1)
        np.savez(f"{D}/{name}.npz", px=px, off=np.array(off, np.int64),
                 text=np.array(texts, dtype=object), lang=np.array(langs, np.int32),
                 langs=np.array(LANGS13, dtype=object))
    print(f"Saved {name}: {len(texts)} lines, {off[-1]} total cols, {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    build_split("val13", N_VAL, 64, 96, VAL_FONTS13, memmap=False)
    build_split("train13", N_TRAIN, 96, 256, TRAIN_FONTS13, memmap=True)
