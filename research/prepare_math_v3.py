"""Prepare BiMathNet v3 training & validation data cleanly on local PC:
  1. Real UniMER-Train (`alephpi/UniMER-Train`, 1 shard ~450 MB, deleted right after packing)
     with wider W_max=576 and max_toks=130 using bimath_v2_grpo's exact 512-token vocab.
  2. Local pdflatex + dvipng vintage-style integrals, fractions, roots, sums, ODEs, and matrices
     using multiple classic math fonts (Computer Modern, mathptmx Times, mathpazo Palatino)
     at 180-270 DPI to close the old_scans_math domain gap without any test leakage.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/prepare_math_v3.py [--vintage-only]
"""
import argparse, io, os, re, subprocess, sys, tempfile, time
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

H_T = 64
W_MAX = 576
MAX_TOKS = 130
LATEX_RE = re.compile(r"\\[a-zA-Z]+|\\[^a-zA-Z\s]|[^\s]")
UNIMER_URL = "https://huggingface.co/datasets/alephpi/UniMER-Train/resolve/main/data/train-00000-of-00008.parquet"


def load_vocab():
    ck = torch.load(os.path.join(HERE, "full/bimath_v2_grpo/best.pt"), map_location="cpu", weights_only=False)
    vocab = [str(v) for v in ck["vocab"]]
    return vocab, {t: i for i, t in enumerate(vocab)}


def prep_eq_image(im: Image.Image):
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("L")
    else:
        im = im.convert("L")
    a = np.asarray(im, dtype=np.uint8)
    ink = a < 240
    if not ink.any():
        return None
    ys, xs = np.where(ink)
    y0, y1 = max(0, int(ys.min()) - 4), min(a.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(a.shape[1], int(xs.max()) + 5)
    crop = Image.fromarray(a[y0:y1, x0:x1], mode="L")
    cw, ch = crop.size
    if cw < 4 or ch < 4:
        return None
    sc = 56.0 / float(ch)
    nw = max(8, int(round(cw * sc)))
    nh = 56
    if nw > W_MAX - 8:
        sc = float(W_MAX - 8) / float(cw)
        nw = W_MAX - 8
        nh = max(12, int(round(ch * sc)))
    W = max(32, min(W_MAX, ((nw + 8 + 7) // 8) * 8))
    canvas = np.full((H_T, W), 255, dtype=np.uint8)
    rz = np.asarray(crop.resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    oy = (H_T - nh) // 2
    ox = (W - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rz
    return canvas


def save_split(prefix: str, imgs, tlists, raw_txts, vocab):
    off = np.zeros(len(imgs) + 1, dtype=np.int64)
    for i, im in enumerate(imgs):
        off[i + 1] = off[i] + im.shape[1]
    bin_path = os.path.join(OUT_DIR, f"{prefix}.bin")
    npz_path = os.path.join(OUT_DIR, f"{prefix}.npz")
    mm = np.memmap(bin_path, np.uint8, "w+", shape=(int(off[-1]), H_T))
    for i, im in enumerate(imgs):
        mm[off[i]:off[i + 1]] = im.T
    mm.flush()
    del mm
    toff = np.zeros(len(tlists) + 1, dtype=np.int64)
    flat = []
    for i, ids in enumerate(tlists):
        flat.extend(ids)
        toff[i + 1] = toff[i] + len(ids)
    np.savez_compressed(
        npz_path,
        off=off,
        tok_off=toff,
        toks=np.asarray(flat, dtype=np.int16),
        text=np.asarray(raw_txts, dtype=object),
        vocab=np.asarray(vocab, dtype=object),
        H=np.int32(H_T),
    )
    mb = (os.path.getsize(bin_path) + os.path.getsize(npz_path)) / 1e6
    print(f"Saved {prefix}: N={len(imgs)}, total_W={int(off[-1])}, size={mb:.1f} MB", flush=True)


def gen_vintage_formulas(rng: np.random.Generator, n: int):
    vars_ = ["x", "y", "z", "t", "u", "v", "s", "r", "n", "k", "m", "a", "b", "c", "p", "q",
             "\\alpha", "\\beta", "\\gamma", "\\theta", "\\phi", "\\psi", "\\omega", "\\lambda", "\\mu"]
    funcs = ["f", "g", "h", "F", "G", "\\Phi", "\\Psi", "\\sin", "\\cos", "\\tan", "\\log", "\\exp"]
    out = []
    for _ in range(n * 3):
        if len(out) >= n:
            break
        kind = int(rng.integers(0, 7))
        v1, v2 = rng.choice(vars_, 2, replace=False)
        fn = str(rng.choice(funcs))
        a, b = int(rng.integers(0, 5)), int(rng.integers(1, 9))
        p1, p2 = int(rng.integers(2, 5)), int(rng.integers(1, 4))
        lim_hi = str(rng.choice(["\\infty", "1", "\\pi", "\\pi/2", "b", "a", f"{b}"]))
        lim_lo = str(rng.choice(["0", "1", "-\\infty", "a", f"-{a}"]))
        if kind == 0:
            s = f"\\int_{{{lim_lo}}}^{{{lim_hi}}} \\frac{{{v1}^{{{p1}}} d{v1}}}{{({a}+{b}{v1}^{{{p2}}})^{{{p2}}}}}"
        elif kind == 1:
            s = f"\\int \\frac{{d{v1}}}{{\\sqrt{{{a}+{b}{v1}^2}}}} = \\frac{{1}}{{\\sqrt{{{b}}}}} \\log\\left({v1}+\\sqrt{{{v1}^2+\\frac{{{a}}}{{{b}}}}}\\right)"
        elif kind == 2:
            s = f"\\int_{{0}}^{{\\infty}} e^{{-{a}{v1}}} {fn}({b}{v1})\\,d{v1} = \\frac{{{b}}}{{{a}^2+{b}^2}}"
        elif kind == 3:
            s = f"\\sum_{{k=1}}^{{\\infty}} \\frac{{(-1)^{{k-1}} {v1}^{{{p1}k}}}}{{(2k)!}} = {fn}({v1})"
        elif kind == 4:
            s = f"\\frac{{d^{p2} {v2}}}{{d {v1}^{p2}}} + {a} \\frac{{d{v2}}}{{d{v1}}} + {b}{v2} = {fn}({v1})"
        elif kind == 5:
            s = f"\\lim_{{{v1}\\to 0}} \\frac{{\\sin({a}{v1}) - {a}{v1}}}{{{v1}^{{{p1}}}}} = -\\frac{{{a}^{{{p1}}}}}{{{b}}}"
        else:
            s = f"\\begin{{pmatrix}} {v1}_{{11}} & {v1}_{{12}} \\\\ {v2}_{{21}} & {v2}_{{22}} \\end{{pmatrix}} = \\frac{{1}}{{{a}{v1}+{b}{v2}}}"
        out.append(s)
    return out


def build_vintage(vocab, v2i, n_train=5600, n_val=400):
    rng = np.random.default_rng(77)
    raw = gen_vintage_formulas(rng, n_train + n_val + 400)
    preambles = [
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{amsmath,amssymb}\usepackage{mathptmx}",
        r"\usepackage{amsmath,amssymb}\usepackage{mathpazo}",
    ]
    imgs, tlists, kept_txts = [], [], []
    batch_sz = 250
    t0 = time.time()
    for b0 in range(0, len(raw), batch_sz):
        if len(imgs) >= n_train + n_val:
            break
        chunk = raw[b0:b0 + batch_sz]
        valid = []
        for tx in chunk:
            toks = LATEX_RE.findall(tx)
            if 4 <= len(toks) <= MAX_TOKS and all(t in v2i for t in toks):
                valid.append((tx, [v2i[t] for t in toks]))
        if not valid:
            continue
        prem = preambles[(b0 // batch_sz) % len(preambles)]
        dpi = int(rng.integers(185, 265))
        with tempfile.TemporaryDirectory() as td:
            body = "\n\\newpage\n".join(f"$\\displaystyle {tx}$" for tx, _ in valid)
            tex = f"\\documentclass[11pt]{{article}}\n{prem}\n\\pagestyle{{empty}}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"
            tex_p = os.path.join(td, "v.tex")
            open(tex_p, "w").write(tex)
            r1 = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-format=dvi", "-output-directory", td, tex_p],
                                capture_output=True)
            dvi_p = os.path.join(td, "v.dvi")
            if not os.path.exists(dvi_p):
                continue
            r2 = subprocess.run(["dvipng", "-D", str(dpi), "-T", "tight", "-bg", "rgb 1.0 1.0 1.0",
                                 "-o", os.path.join(td, "eq%d.png"), dvi_p], capture_output=True)
            if r2.returncode != 0:
                continue
            for idx, (tx, tids) in enumerate(valid, 1):
                png_p = os.path.join(td, f"eq{idx}.png")
                if not os.path.exists(png_p):
                    continue
                arr = prep_eq_image(Image.open(png_p))
                if arr is None:
                    continue
                imgs.append(arr)
                tlists.append(tids)
                kept_txts.append(tx)
                if len(imgs) >= n_train + n_val:
                    break
        print(f"  [vintage] rendered {len(imgs)}/{n_train + n_val} ({time.time()-t0:.1f}s)", flush=True)

    save_split("vintage_train", imgs[:n_train], tlists[:n_train], kept_txts[:n_train], vocab)
    save_split("vintage_val", imgs[n_train:n_train + n_val], tlists[n_train:n_train + n_val], kept_txts[n_train:n_train + n_val], vocab)


def build_unimer(vocab, v2i, n_train=24000, n_val=800):
    tmp_p = "/tmp/unimer_train0.parquet"
    if not os.path.exists(tmp_p):
        print(f"[unimer] Fetching shard 0 ({UNIMER_URL})...", flush=True)
        t0 = time.time()
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", tmp_p, UNIMER_URL], check=True)
        print(f"[unimer] Downloaded ({os.path.getsize(tmp_p)/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
    pf = pq.ParquetFile(tmp_p)
    imgs, tlists, kept_txts = [], [], []
    wide_cnt = 0
    t0 = time.time()
    for rg in range(pf.metadata.num_row_groups):
        if len(imgs) >= n_train + n_val:
            break
        tbl = pf.read_row_group(rg, columns=["image", "text"])
        for raw_im, tx in zip(tbl["image"].to_pylist(), tbl["text"].to_pylist()):
            if len(imgs) >= n_train + n_val:
                break
            tx = (tx or "").strip()
            if not (6 <= len(tx) <= 180):
                continue
            toks = LATEX_RE.findall(tx)
            if not (4 <= len(toks) <= MAX_TOKS) or not all(t in v2i for t in toks):
                continue
            raw_b = raw_im.get("bytes") if isinstance(raw_im, dict) else raw_im
            if not raw_b:
                continue
            arr = prep_eq_image(Image.open(io.BytesIO(raw_b)))
            if arr is None:
                continue
            if arr.shape[1] > 384:
                wide_cnt += 1
            imgs.append(arr)
            tlists.append([v2i[t] for t in toks])
            kept_txts.append(tx)
            if len(imgs) % 4000 == 0:
                print(f"  [unimer] packed {len(imgs)}/{n_train + n_val} (wide>384={wide_cnt}, {time.time()-t0:.1f}s)", flush=True)
    try:
        os.remove(tmp_p)
    except OSError:
        pass
    save_split("unimer_train", imgs[:n_train], tlists[:n_train], kept_txts[:n_train], vocab)
    save_split("unimer_val", imgs[n_train:n_train + n_val], tlists[n_train:n_train + n_val], kept_txts[n_train:n_train + n_val], vocab)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vintage-only", action="store_true")
    ap.add_argument("--unimer-only", action="store_true")
    args = ap.parse_args()
    vocab, v2i = load_vocab()
    print(f"Loaded exact 512-token vocab (V={len(vocab)})", flush=True)
    if not args.unimer_only and not os.path.exists(os.path.join(OUT_DIR, "vintage_val.npz")):
        build_vintage(vocab, v2i)
    if not args.vintage_only and not os.path.exists(os.path.join(OUT_DIR, "unimer_val.npz")):
        build_unimer(vocab, v2i)
