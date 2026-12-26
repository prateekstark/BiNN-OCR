"""Real scanned words of the Mozhi `train` split for all 11 of its languages, as one H=32 memmap.

    python research/prepare_mozhi_full.py [--per-lang 40000] [--val 300]

Writes data/mozhi_full.{bin,npz} and data/mozhi_val.{bin,npz} (from the `validation` split). The `test` split, which
eval/bench_mozhi.py reports on, is never opened. Parquet files are kept only while they are read, in $TMPDIR.
"""
import argparse, os, subprocess, tempfile, time, unicodedata
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from prepare_mozhi_train import HF_BASE, LANGS_13, MOZHI_TO_ID, OUT_DIR, resize_h32

SHARDS = dict(tamil=2, malayalam=2)


def one(job):
    raw, text = job
    t = unicodedata.normalize("NFC", str(text or "").strip())
    if not t or not raw or len(t) > 64:
        return None
    try:
        a = resize_h32(raw)
    except Exception:
        return None
    return None if a is None else (a.T.tobytes(), a.shape[1], t)


def read(pool, lang, split, n):
    shards = SHARDS.get(lang, 1) if split == "train" else 1
    out = []
    for s in range(shards):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.parquet")
            subprocess.check_call(["curl", "-fsSL", "--retry", "5", "--retry-delay", "5", "-o", p,
                                   f"{HF_BASE}/{lang}/{split}-{s:05d}-of-{shards:05d}.parquet"])
            f = pq.ParquetFile(p)
            # Spread the sample over the whole file: neighbouring rows come from the same book.
            step = max(1.0, f.metadata.num_rows / (n / shards))
            keep, row = {int(i * step) for i in range(int(f.metadata.num_rows / step))}, 0
            for b in f.iter_batches(batch_size=1024, columns=["image", "text"]):
                im, tx = b.column("image").to_pylist(), b.column("text").to_pylist()
                jobs = [(im[k]["bytes"] if isinstance(im[k], dict) else im[k], tx[k]) for k in range(len(tx)) if row + k in keep]
                row += len(tx)
                out += [r for r in pool.map(one, jobs, chunksize=64) if r]
    return out


def write(name, parts):
    off, text, lang = [0], [], []
    with open(os.path.join(OUT_DIR, name + ".bin"), "wb") as f:
        for lid, rows in parts:
            for px, w, t in rows:
                f.write(px)
                off.append(off[-1] + w)
                text.append(t)
                lang.append(lid)
    np.savez_compressed(os.path.join(OUT_DIR, name + ".npz"), off=np.asarray(off, np.int64), text=np.asarray(text, object),
                        lang=np.asarray(lang, np.int64), langs=np.asarray(LANGS_13, object))
    print(f"{name}: {len(text)} words, {off[-1] * 32 / 1e6:.0f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=40000)
    ap.add_argument("--val", type=int, default=300)
    a = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(4) as pool:
        write("mozhi_val", ((i, read(pool, l, "validation", a.val)) for l, i in MOZHI_TO_ID.items()))

        def parts():
            for l, i in MOZHI_TO_ID.items():
                r = read(pool, l, "train", a.per_lang)
                print(f"  {l} {len(r)} words ({time.time() - t0:.0f} s)", flush=True)
                yield i, r
        write("mozhi_full", parts())


if __name__ == "__main__":
    main()
