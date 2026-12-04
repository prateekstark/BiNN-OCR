"""Build real + synthetic cursive handwriting splits for BiNN-OCR (`H=32`).

Combines:
  - Real cursive lines: Teklia/IAM-line (train/val), Bentham 19th-c. manuscripts,
    and jhofff/handwriting-lines-cleaned (strict page/split separation).
  - Synthetic 19th-c. calligraphic/correspondence lines using Z003 Chancery + italic serif
    fonts with shear, ink jitter, ruled-line artifacts, and aged parchment degradation.

Saves research/data/cursive_train.{bin,npz} and research/data/cursive_val.{bin,npz}.
"""
import argparse
import os
import random
import re
import sys
import time
import unicodedata

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, HERE)

from prepare_old_scans import CITIES, CORE_WORDS, ITEMS, STREETS, degrade_old_scan, load_lexicon_words

LETTERS_TEMPLATES = [
    "My dear Sir,",
    "Dear Sir and Friend,",
    "Yours very respectfully,",
    "I have the honor to remain,",
    "Fourth Avenue, New York,",
    "Mount Vernon, Virginia,",
    "Boston, Mass., April 14, 1864.",
    "Philadelphia, Pa., Oct. 23, 1879.",
    "Washington, D.C., Dec. 9, 1882.",
    "With sincere regard and esteem,",
]


def clean_text(txt: str, valid_chars: set[str], iam_punct_fix: bool = False) -> str:
    txt = unicodedata.normalize("NFKC", txt or "")
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("—", "-"), ("–", "-")):
        txt = txt.replace(a, b)
    if iam_punct_fix:
        txt = re.sub(r"\s+([,.;:?!\)])", r"\1", txt)
        txt = re.sub(r"\(\s+", "(", txt)
        txt = re.sub(r"\s+('s|'t|'d|'m|'ll|'ve|'re|n't)\b", r"\1", txt)
        txt = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return ""
    if any(ch not in valid_chars for ch in txt):
        txt = "".join(ch if ch in valid_chars else " " for ch in txt)
        txt = re.sub(r"\s+", " ", txt).strip()
    return txt if len(txt) >= 2 else ""


def crop_and_format_hw(pil_img: Image.Image, rng: random.Random, is_val: bool = False) -> np.ndarray | None:
    arr = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] < 12:
        return None
    # Flip polarity if white ink on dark paper
    if np.median(arr) < 120:
        arr = 255 - arr

    bg_est = float(np.percentile(arr, 85))
    thr = max(18.0, bg_est * 0.14)
    ink = arr < (bg_est - thr)
    if int(ink.sum()) < 16:
        return None

    ys, xs = np.where(ink)
    y0 = max(0, int(ys.min()) - 2)
    y1 = min(arr.shape[0], int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 4)
    x1 = min(arr.shape[1], int(xs.max()) + 5)
    sub = arr[y0:y1, x0:x1]
    ch, cw = sub.shape
    if ch < 6 or cw < 8:
        return None

    # Normalize half of train examples toward crisp white paper, keep rest realistic aged contrast
    if (not is_val) and (bg_est < 225.0) and (rng.random() < 0.45):
        lo = float(np.percentile(sub, 2))
        hi = max(lo + 20.0, float(np.percentile(sub, 90)))
        sub = np.clip((sub.astype(np.float32) - lo) * (250.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
        bg_fill = 250
    else:
        bg_fill = int(np.clip(bg_est, 160, 255))

    th = 26 if is_val else rng.randint(23, 29)
    nw = max(8, int(round(cw * (th / ch))))
    if nw > 640:
        return None
    if nw > 496:
        nw = 496

    W = ((nw + 8 + 3) // 4) * 4
    canvas = np.full((32, W), bg_fill, dtype=np.uint8)
    yo = (32 - th) // 2 + (0 if is_val else rng.randint(-1, 1))
    yo = max(0, min(32 - th, yo))
    resized = np.asarray(Image.fromarray(sub, "L").resize((nw, th), Image.BILINEAR), dtype=np.uint8)
    canvas[yo:yo + th, 4:4 + nw] = resized
    return canvas


def find_cursive_fonts():
    candidates = [
        "/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf",
        "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
        "/usr/share/fonts/texmf/opentype/public/lm/lmroman8-italic.otf",
        "/usr/share/fonts/opentype/urw-base35/C059-Italic.otf",
        "/usr/share/fonts/opentype/urw-base35/P052-Italic.otf",
        "/usr/share/fonts/opentype/ebgaramond/EBGaramond12-Italic.otf",
    ]
    found = [p for p in candidates if os.path.exists(p)]
    if not found:
        raise FileNotFoundError("No italic/cursive system fonts found")
    return found


def make_cursive_synth_text(rng: random.Random, vocab: list[str]) -> str:
    mode = rng.random()
    if mode < 0.18:
        t = rng.choice(LETTERS_TEMPLATES)
        if rng.random() < 0.5:
            t = f"{rng.choice(STREETS)}, {rng.choice(CITIES)}"
        return t
    if mode < 0.35:
        month = rng.choice(["January", "February", "March", "April", "May", "June", "July",
                            "August", "September", "October", "November", "December"])
        return f"{month} {rng.randint(1, 28)}, {rng.randint(1810, 1925)}."
    n_w = rng.randint(4, 9)
    ws = [rng.choice(CORE_WORDS) if rng.random() < 0.65 else rng.choice(vocab) for _ in range(n_w)]
    if rng.random() < 0.65:
        ws[0] = ws[0].capitalize()
    s = " ".join(ws)
    if rng.random() < 0.4:
        s += rng.choice([".", ",", ";", ":"])
    return s


def gen_synth_cursive(count: int, valid_chars: set[str], seed: int) -> tuple[list[np.ndarray], list[str]]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    vocab = load_lexicon_words()
    font_paths = find_cursive_fonts()
    # Weight Z003 Chancery highest since it captures cursive/calligraphic pen strokes best
    loaded = []
    for p in font_paths:
        rep = 4 if "Z003" in p else 1
        for _ in range(rep):
            for sz in (19, 23, 27, 30):
                loaded.append(ImageFont.truetype(p, sz))

    imgs, texts = [], []
    while len(imgs) < count:
        txt = clean_text(make_cursive_synth_text(rng, vocab), valid_chars, iam_punct_fix=False)
        if not txt:
            continue
        font = rng.choice(loaded)
        im = Image.new("L", (1100, 80), 255)
        ImageDraw.Draw(im).text((10, 14), txt, fill=0, font=font)
        # Apply horizontal slant/shear like natural right-leaning handwriting
        shear = rng.uniform(-0.22, 0.08)
        im = im.transform(im.size, Image.AFFINE, (1.0, shear, 0.0, 0.0, 1.0, 0.0), resample=Image.BILINEAR, fillcolor=255)
        arr = np.asarray(im, dtype=np.uint8)
        ink = arr < 245
        if not ink.any():
            continue
        ys, xs = np.where(ink)
        crop = Image.fromarray(arr[max(0, int(ys.min()) - 2):int(ys.max()) + 3,
                                   max(0, int(xs.min()) - 4):int(xs.max()) + 5], "L")
        cw, ch = crop.size
        if cw < 10 or ch < 8:
            continue
        th = rng.randint(22, 28)
        nw = max(8, int(round(cw * (th / ch))))
        if nw > 492:
            continue
        W = ((nw + 8 + 3) // 4) * 4
        canvas = np.full((32, W), 255, dtype=np.uint8)
        yo = (32 - th) // 2 + rng.randint(-1, 1)
        yo = max(0, min(32 - th, yo))
        canvas[yo:yo + th, 4:4 + nw] = np.asarray(crop.resize((nw, th), Image.BILINEAR), dtype=np.uint8)
        # Optional faint notebook horizontal baseline rule (25%)
        if rng.random() < 0.25:
            ry = min(31, yo + th - rng.randint(2, 5))
            canvas[ry:ry + 1, :] = np.minimum(canvas[ry:ry + 1, :], rng.randint(175, 225))
        canvas = degrade_old_scan(canvas, rng, np_rng, is_table=False, hard_mode=(rng.random() < 0.45))
        imgs.append(canvas)
        texts.append(txt)
    return imgs, texts


def save_split(prefix: str, imgs: list[np.ndarray], texts: list[str]):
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
    print(f"Saved {prefix}: N={len(imgs)}, bin={os.path.getsize(bin_path)/1e6:.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{HERE}/full/retnet_13lang_d256_v9_scans_tables_grpo/best_sb.pt")
    ap.add_argument("--n-synth", type=int, default=6500)
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    valid_chars = set(ck["chars"])
    print(f"Loaded {len(valid_chars)} model vocab chars", flush=True)

    rng = random.Random(args.seed)
    tr_imgs, tr_txts = [], []
    va_imgs, va_txts = [], []

    # 1. Teklia/IAM-line (real modern cursive handwriting)
    iam = load_dataset("Teklia/IAM-line")
    for ex in iam["train"]:
        txt = clean_text(ex["text"], valid_chars, iam_punct_fix=True)
        if not txt:
            continue
        im = crop_and_format_hw(ex["image"], rng, is_val=False)
        if im is not None:
            tr_imgs.append(im)
            tr_txts.append(txt)
    iam_tr_n = len(tr_imgs)
    for ex in iam["validation"]:
        txt = clean_text(ex["text"], valid_chars, iam_punct_fix=True)
        if not txt:
            continue
        im = crop_and_format_hw(ex["image"], rng, is_val=True)
        if im is not None:
            va_imgs.append(im)
            va_txts.append(txt)
    iam_va_n = len(va_imgs)
    print(f"IAM-line: train={iam_tr_n}, val={iam_va_n}", flush=True)

    # 2. Bentham (18th/19th-c. aged parchment cursive; split cleanly by page_id)
    ben = load_dataset("muhammad0-0hreden/bentham")["test"]
    pages = sorted(set(ben["page_id"]))
    rng.shuffle(pages)
    val_pages = set(pages[: max(1, len(pages) // 8)])
    ben_tr = ben_va = 0
    for ex in ben:
        txt = clean_text(ex["text"], valid_chars, iam_punct_fix=False)
        if not txt:
            continue
        is_v = ex["page_id"] in val_pages
        im = crop_and_format_hw(ex["image"], rng, is_val=is_v)
        if im is None:
            continue
        if is_v:
            va_imgs.append(im)
            va_txts.append(txt)
            ben_va += 1
        else:
            tr_imgs.append(im)
            tr_txts.append(txt)
            ben_tr += 1
    print(f"Bentham: train={ben_tr}, val={ben_va}", flush=True)

    # 3. jhofff/handwriting-lines-cleaned
    jh = load_dataset("jhofff/handwriting-lines-cleaned")
    jh_tr = jh_va = 0
    for ex in jh["train"]:
        txt = clean_text(ex["text"], valid_chars, iam_punct_fix=False)
        im = crop_and_format_hw(ex["image"], rng, is_val=False) if txt else None
        if im is not None:
            tr_imgs.append(im); tr_txts.append(txt); jh_tr += 1
    for ex in jh["val"]:
        txt = clean_text(ex["text"], valid_chars, iam_punct_fix=False)
        im = crop_and_format_hw(ex["image"], rng, is_val=True) if txt else None
        if im is not None:
            va_imgs.append(im); va_txts.append(txt); jh_va += 1
    print(f"Jhofff: train={jh_tr}, val={jh_va}", flush=True)

    # 4. Synthetic Z003 calligraphic cursive correspondence
    t0 = time.time()
    sy_imgs, sy_txts = gen_synth_cursive(args.n_synth, valid_chars, args.seed + 11)
    tr_imgs.extend(sy_imgs)
    tr_txts.extend(sy_txts)
    print(f"Synthetic calligraphic cursive: {len(sy_imgs)} lines in {time.time()-t0:.1f}s", flush=True)

    # Shuffle train cleanly
    perm = list(range(len(tr_imgs)))
    rng.shuffle(perm)
    tr_imgs = [tr_imgs[i] for i in perm]
    tr_txts = [tr_txts[i] for i in perm]

    save_split("cursive_train", tr_imgs, tr_txts)
    save_split("cursive_val", va_imgs, va_txts)


if __name__ == "__main__":
    main()
