"""Pack real scanned Indian-language training words from the official Mozhi `train` split
(`darknight054/indic-mozhi-ocr` on Hugging Face) into a compact H=32 uint8 memmap
(`research/data/mozhi_train.{bin,npz}`, ~110 MB) with ZERO test-set leakage.

Maps all 11 overlapping Mozhi languages to our exact 13-language IDs:
  en=0, hi=1, mr=2, sa=3, bn=4, as=5, gu=6, pa=7, or=8, ta=9, te=10, kn=11, ml=12

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/prepare_mozhi_train.py --per-lang 3500
"""
import argparse, io, os, subprocess, tempfile, time, unicodedata
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

HF_BASE = "https://huggingface.co/datasets/darknight054/indic-mozhi-ocr/resolve/main"

# Exact mapping to train13_v2 language indices
LANGS_13 = ["en", "hi", "mr", "sa", "bn", "as", "gu", "pa", "or", "ta", "te", "kn", "ml"]
MOZHI_TO_ID = {
    "hindi":     1,
    "marathi":   2,
    "bengali":   4,
    "assamese":  5,
    "gujarati":  6,
    "punjabi":   7,
    "oriya":     8,
    "tamil":     9,
    "telugu":    10,
    "kannada":   11,
    "malayalam": 12,
}


def resize_h32(raw_bytes: bytes, max_w=480):
    im = Image.open(io.BytesIO(raw_bytes))
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA")).convert("L")
    else:
        im = im.convert("L")
    arr = np.asarray(im, dtype=np.uint8)
    h, w = arr.shape
    if h < 4 or w < 4:
        return None
    # Resize to inner height 26 px centered in 32 px canvas (matches train13_v2 + rec_batch!)
    target_h = 26
    nw = max(8, int(round(w * (target_h / h))))
    if nw > max_w - 8:
        nw = max_w - 8
    resized = Image.fromarray(arr, mode="L").resize((nw, target_h), Image.BILINEAR)
    W = ((nw + 8 + 3) // 4) * 4
    bg = int(np.percentile(arr, 90))
    canvas = np.full((32, W), max(240, bg), dtype=np.uint8)
    y_off = (32 - target_h) // 2
    canvas[y_off:y_off + target_h, 4:4 + nw] = np.asarray(resized, dtype=np.uint8)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=3500)
    a = ap.parse_args()

    imgs, texts, lang_ids = [], [], []
    t0 = time.time()
    for mlang, lid in MOZHI_TO_ID.items():
        url = f"{HF_BASE}/{mlang}/train-00000-of-00001.parquet"
        kept = 0
        with tempfile.TemporaryDirectory() as td:
            pq_path = os.path.join(td, f"{mlang}_train.parquet")
            try:
                subprocess.check_call(["curl", "-fsSL", "--retry", "4", "-o", pq_path, url])
            except Exception as e:
                print(f"  [skip {mlang}: {e}]", flush=True)
                continue
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=512, columns=["image", "text"]):
                ims = batch.column("image").to_pylist()
                txs = batch.column("text").to_pylist()
                for im_d, tx in zip(ims, txs):
                    if not tx:
                        continue
                    t_norm = unicodedata.normalize("NFC", str(tx).strip())
                    if not t_norm or len(t_norm) > 64:
                        continue
                    raw = im_d["bytes"] if isinstance(im_d, dict) else im_d
                    if not raw:
                        continue
                    try:
                        arr = resize_h32(raw)
                    except Exception:
                        continue
                    if arr is None:
                        continue
                    imgs.append(arr)
                    texts.append(t_norm)
                    lang_ids.append(lid)
                    kept += 1
                    if kept >= a.per_lang:
                        break
                if kept >= a.per_lang:
                    break
        print(f"  [{mlang:<10s} -> {LANGS_13[lid]}] kept {kept} ({time.time()-t0:.1f}s)", flush=True)

    off = np.zeros(len(imgs) + 1, dtype=np.int64)
    for i, im in enumerate(imgs):
        off[i + 1] = off[i] + im.shape[1]
    bin_path = os.path.join(OUT_DIR, "mozhi_train.bin")
    mm = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=(int(off[-1]), 32))
    for i, im in enumerate(imgs):
        mm[off[i]:off[i + 1]] = im.T
    mm.flush()
    del mm

    npz_path = os.path.join(OUT_DIR, "mozhi_train.npz")
    np.savez_compressed(npz_path, off=off, text=np.asarray(texts, dtype=object),
                        lang=np.asarray(lang_ids, dtype=np.int64),
                        langs=np.asarray(LANGS_13, dtype=object))
    print(f"Saved mozhi_train: N={len(imgs)}, bin={os.path.getsize(bin_path)/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
