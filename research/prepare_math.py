"""Stream real rendered LaTeX equations from HuggingFace (`linxy/LaTeX_OCR`) into
compact uint8 memmaps (`research/data/math_{train,val}.{bin,npz}`) for 1-bit BiMath training.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/prepare_math.py --n-train 40000 --n-val 1500
"""
import argparse, collections, io, os, re, time
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

H_TARGET = 64
W_MAX = 384
MAX_TOKS = 140
LATEX_RE = re.compile(r"\\[a-zA-Z]+|\\[^a-zA-Z\s]|[^\s]")

SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]


def tokenize_latex(s: str):
    return LATEX_RE.findall(s or "")


def detokenize_latex(toks):
    """Join LaTeX tokens into valid compact LaTeX (inserting a space only when a
    control sequence like \\frac or \\alpha is immediately followed by a letter)."""
    out = []
    for t in toks:
        if out and out[-1].startswith("\\") and len(out[-1]) > 1 and out[-1][1].isalpha():
            if t and t[0].isalpha():
                out.append(" ")
        out.append(t)
    return "".join(out)


def preprocess_img(im: Image.Image):
    """Composite onto white, trim margins, resize to H=64 (W <= W_MAX) preserving aspect."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("L")
    else:
        im = im.convert("L")
    arr = np.asarray(im, dtype=np.uint8)
    # Trim excess white borders
    ink = arr < 245
    if not ink.any():
        return None
    ys, xs = np.where(ink)
    y0, y1 = max(0, int(ys.min()) - 4), min(arr.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(arr.shape[1], int(xs.max()) + 5)
    crop = Image.fromarray(arr[y0:y1, x0:x1], mode="L")
    cw, ch = crop.size
    if cw < 4 or ch < 4:
        return None
    # Target inner height ~56 px centered in 64 px canvas (leaves headroom for tall/shifted augs)
    scale = 56.0 / ch
    nw = max(8, int(round(cw * scale)))
    nh = 56
    if nw > W_MAX - 8:
        scale = (W_MAX - 8) / cw
        nw = W_MAX - 8
        nh = max(12, int(round(ch * scale)))
    resized = crop.resize((nw, nh), Image.BILINEAR)
    # Round width to multiple of 8 (at least 32)
    W = max(32, min(W_MAX, ((nw + 8 + 7) // 8) * 8))
    canvas = np.full((H_TARGET, W), 255, dtype=np.uint8)
    y_off = (H_TARGET - nh) // 2
    x_off = (W - nw) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = np.asarray(resized, dtype=np.uint8)
    return canvas


def collect_split(split_name: str, parquet_path: str, limit: int, vocab_map=None, min_freq_counter=None):
    pf = pq.ParquetFile(parquet_path)
    imgs, tok_lists, texts = [], [], []
    seen = 0
    t0 = time.time()
    for batch in pf.iter_batches(batch_size=512, columns=["image", "text"]):
        im_col = batch.column("image").to_pylist()
        tx_col = batch.column("text").to_pylist()
        for im_d, txt in zip(im_col, tx_col):
            seen += 1
            toks = tokenize_latex(txt or "")
            if not toks or len(toks) > MAX_TOKS:
                continue
            if vocab_map is not None:
                if any(t not in vocab_map for t in toks):
                    continue
            raw = im_d["bytes"] if isinstance(im_d, dict) else im_d
            if not raw:
                continue
            try:
                im = Image.open(io.BytesIO(raw))
                arr = preprocess_img(im)
            except Exception:
                continue
            if arr is None:
                continue
            imgs.append(arr)
            tok_lists.append(toks)
            texts.append(detokenize_latex(toks))
            if min_freq_counter is not None:
                min_freq_counter.update(toks)
            if len(imgs) % 5000 == 0:
                print(f"  [{split_name}] kept {len(imgs)}/{limit} (seen {seen}, {time.time()-t0:.1f}s)", flush=True)
            if len(imgs) >= limit:
                break
        if len(imgs) >= limit:
            break
    print(f"  [{split_name}] DONE: kept {len(imgs)} from {seen} in {time.time()-t0:.1f}s", flush=True)
    return imgs, tok_lists, texts


def save_split(prefix: str, imgs, tok_lists, texts, vocab):
    v2i = {t: i for i, t in enumerate(vocab)}
    off = np.zeros(len(imgs) + 1, dtype=np.int64)
    for i, im in enumerate(imgs):
        off[i + 1] = off[i] + im.shape[1]
    total_w = int(off[-1])
    bin_path = os.path.join(OUT_DIR, f"{prefix}.bin")
    mm = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=(total_w, H_TARGET))
    for i, im in enumerate(imgs):
        mm[off[i]:off[i + 1]] = im.T  # store column-major (W, H) for contiguous slicing
    mm.flush()
    del mm

    tok_off = np.zeros(len(tok_lists) + 1, dtype=np.int64)
    flat_toks = []
    for i, tl in enumerate(tok_lists):
        ids = [v2i[t] for t in tl]
        flat_toks.extend(ids)
        tok_off[i + 1] = tok_off[i] + len(ids)

    npz_path = os.path.join(OUT_DIR, f"{prefix}.npz")
    np.savez_compressed(
        npz_path,
        off=off,
        tok_off=tok_off,
        toks=np.asarray(flat_toks, dtype=np.int16),
        text=np.asarray(texts, dtype=object),
        vocab=np.asarray(vocab, dtype=object),
        H=np.int32(H_TARGET),
    )
    mb = os.path.getsize(bin_path) / (1024 * 1024)
    print(f"Saved {prefix}: N={len(imgs)}, total_W={total_w}, vocab={len(vocab)}, bin={mb:.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--val-parquet", required=True)
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--max-vocab", type=int, default=420)
    a = ap.parse_args()

    print(f"Preparing BiMath dataset: n_train={a.n_train}, n_val={a.n_val}, max_vocab={a.max_vocab}", flush=True)
    cnt = collections.Counter()
    tr_imgs, tr_toks, tr_txt = collect_split("train", a.train_parquet, a.n_train, vocab_map=None, min_freq_counter=cnt)

    top_toks = [t for t, c in cnt.most_common(a.max_vocab - len(SPECIAL)) if c >= 3]
    vocab = SPECIAL + sorted(top_toks)
    v2i = {t: i for i, t in enumerate(vocab)}
    print(f"Built vocab: {len(vocab)} tokens", flush=True)

    # Filter train to 100% in-vocab samples
    keep = [i for i, tl in enumerate(tr_toks) if all(t in v2i for t in tl)]
    tr_imgs = [tr_imgs[i] for i in keep]
    tr_toks = [tr_toks[i] for i in keep]
    tr_txt = [tr_txt[i] for i in keep]
    print(f"Train in-vocab: {len(tr_imgs)} kept", flush=True)

    va_imgs, va_toks, va_txt = collect_split("validation", a.val_parquet, a.n_val, vocab_map=v2i)

    save_split("math_train", tr_imgs, tr_toks, tr_txt, vocab)
    save_split("math_val", va_imgs, va_toks, va_txt, vocab)


if __name__ == "__main__":
    main()
