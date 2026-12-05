"""Download spaced DocLayNet-v1.2 Parquet shards sequentially (deleting each shard
immediately to keep disk usage < 600 MB) and pack 512x704 grayscale images +
bitpacked 8-channel layout masks into:
  - research/data/doclaynet_train.npz  (~4,500 real annotated pages across collections)
  - research/data/doclaynet_val.npz    (~600 held-out real pages)

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/prepare_doclaynet.py
"""
import io, os, subprocess, sys, time
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

W_IN, H_IN = 512, 704
W_M, H_M = W_IN // 2, H_IN // 2
BASE_URL = "https://huggingface.co/datasets/docling-project/DocLayNet-v1.2/resolve/main/data"

# Spaced across 72 train shards so we cover financial_reports, manuals, scientific_articles
# (Formula), laws_and_regulations, patents, and tenders instead of one collection.
TRAIN_SHARDS = [
    ("train-00008-of-00072.parquet", 750),
    ("train-00020-of-00072.parquet", 750),
    ("train-00032-of-00072.parquet", 850),
    ("train-00044-of-00072.parquet", 850),
    ("train-00056-of-00072.parquet", 750),
    ("train-00067-of-00072.parquet", 750),
]
VAL_SHARDS = [
    ("validation-00000-of-00007.parquet", 300),
    ("validation-00004-of-00007.parquet", 350),
]


def download_shard(name: str, tmp_path: str) -> bool:
    if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 50_000_000:
        return True
    url = f"{BASE_URL}/{name}"
    cmd = ["curl", "-fsSL", "--retry", "3", "-o", tmp_path, url]
    print(f"[dl] Fetching {name}...", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    if r.returncode != 0 or not os.path.exists(tmp_path):
        print(f"[dl] Failed {name} (rc={r.returncode})", flush=True)
        return False
    mb = os.path.getsize(tmp_path) / 1e6
    print(f"[dl] Downloaded {name} ({mb:.1f} MB in {time.time() - t0:.1f}s)", flush=True)
    return True


def process_parquet(path: str, max_rows: int, rng: np.random.Generator):
    pf = pq.ParquetFile(path)
    imgs, masks_pk, col_counts = [], [], {}
    total_avail = pf.metadata.num_rows
    keep_prob = min(1.0, (max_rows * 1.15) / max(1, total_avail))
    for rg in range(pf.metadata.num_row_groups):
        if len(imgs) >= max_rows:
            break
        tbl = pf.read_row_group(rg, columns=["image", "bboxes", "category_id", "metadata"])
        im_col = tbl["image"].to_pylist()
        bb_col = tbl["bboxes"].to_pylist()
        cid_col = tbl["category_id"].to_pylist()
        meta_col = tbl["metadata"].to_pylist()
        for im_d, bboxes, cids, meta in zip(im_col, bb_col, cid_col, meta_col):
            if len(imgs) >= max_rows:
                break
            if keep_prob < 1.0 and rng.random() > keep_prob:
                continue
            raw = im_d.get("bytes") if isinstance(im_d, dict) else None
            if not raw:
                continue
            im = Image.open(io.BytesIO(raw)).convert("L")
            ow, oh = im.size
            im_r = im.resize((W_IN, H_IN), Image.BILINEAR)
            m = np.zeros((8, H_M, W_M), dtype=np.uint8)
            sx, sy = W_M / max(1, ow), H_M / max(1, oh)
            for bb, cid in zip(bboxes or [], cids or []):
                x, y, bw, bh = bb
                x0 = max(0, int(x * sx))
                y0 = max(0, int(y * sy))
                x1 = min(W_M, int((x + bw) * sx))
                y1 = min(H_M, int((y + bh) * sy))
                if x1 <= x0 or y1 <= y0:
                    continue
                if cid in (1, 2, 4, 8, 10, 11):
                    m[1, y0:y1, x0:x1] = 1
                    pad = max(1, (y1 - y0) // 4)
                    m[0, y0 + pad:max(y0 + pad + 1, y1 - pad), x0:x1] = 1
                if cid in (8, 11):
                    m[2, y0:y1, x0:x1] = 1   # heading / title
                if cid in (5, 6):
                    m[3, y0:y1, x0:x1] = 1   # header / footer
                if cid == 9:
                    m[4, y0:y1, x0:x1] = 1   # table_region
                if cid == 3:
                    m[6, y0:y1, x0:x1] = 1   # display_math
                    m[1, y0:y1, x0:x1] = 1
            imgs.append(np.asarray(im_r, dtype=np.uint8))
            masks_pk.append(np.packbits(m, axis=-1))
            dc = (meta or {}).get("doc_category", "?")
            col_counts[dc] = col_counts.get(dc, 0) + 1
    return imgs, masks_pk, col_counts


def build_split(shards, out_path: str, existing_first=None):
    rng = np.random.default_rng(42)
    all_imgs, all_masks, total_cols = [], [], {}
    for idx, (sh, lim) in enumerate(shards):
        tmp_p = existing_first if (idx == 0 and existing_first and os.path.exists(existing_first)) else f"/tmp/dl_{sh}"
        if not download_shard(sh, tmp_p):
            continue
        imgs, mpk, cols = process_parquet(tmp_p, lim, rng)
        all_imgs.extend(imgs)
        all_masks.extend(mpk)
        for k, v in cols.items():
            total_cols[k] = total_cols.get(k, 0) + v
        print(f"  packed {sh}: +{len(imgs)} pages (total={len(all_imgs)}), cats={cols}", flush=True)
        try:
            os.remove(tmp_p)
        except OSError:
            pass
    np.savez_compressed(out_path, img=np.stack(all_imgs), mask_pk=np.stack(all_masks))
    mb = os.path.getsize(out_path) / 1e6
    print(f"Saved {out_path} ({len(all_imgs)} pages, {mb:.1f} MB), collections={total_cols}", flush=True)


if __name__ == "__main__":
    val_out = os.path.join(OUT_DIR, "doclaynet_val.npz")
    tr_out = os.path.join(OUT_DIR, "doclaynet_train.npz")
    if not os.path.exists(val_out):
        build_split(VAL_SHARDS, val_out, existing_first="/tmp/dl_val0.parquet")
    if not os.path.exists(tr_out):
        build_split(TRAIN_SHARDS, tr_out)
