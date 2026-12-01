"""Zero-shot / fine-tuned benchmark on the official public Mozhi Indian-language OCR dataset
(`darknight054/indic-mozhi-ocr` on Hugging Face) using our pure C++20 `./build/rec_batch`.

Streams/downloads one language test parquet (~20 MB) at a time into /tmp, evaluates N samples,
prints Character Accuracy (CA = 100*(1-CER)) & Word/Sequence Accuracy (SA), and deletes the
temp parquet immediately.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u eval/bench_mozhi.py \
      --model models/best.binn --langs hindi,bengali,tamil,kannada,telugu,malayalam --n 400
"""
import argparse, io, json, os, struct, subprocess, tempfile, time, unicodedata, urllib.request
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

HF_BASE = "https://huggingface.co/datasets/darknight054/indic-mozhi-ocr/resolve/main"

# Published Mozhi Character Accuracy (%) baselines from Mathew et al. (IIIT Hyderabad)
PUBLISHED = {
    "hindi":     {"tesseract": 95.0, "google": 97.3, "mozhi_crnn": 98.1},
    "bengali":   {"tesseract": 91.3, "google": 96.2, "mozhi_crnn": 99.1},
    "tamil":     {"tesseract": 91.6, "google": 98.3, "mozhi_crnn": 98.0},
    "kannada":   {"tesseract": 88.7, "google": 97.5, "mozhi_crnn": 97.1},
    "telugu":    {"tesseract": 95.4, "google": 98.9, "mozhi_crnn": 99.1},
    "malayalam": {"tesseract": 97.3, "google": 99.5, "mozhi_crnn": 99.5},
}


def edit_dist(a: str, b: str) -> int:
    r = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        d, r[0] = r[0], i
        for j, y in enumerate(b, 1):
            d, r[j] = r[j], min(d + (x != y), r[j] + 1, r[j - 1] + 1)
    return r[-1]


def prep_gray(raw_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(raw_bytes))
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA")).convert("L")
    else:
        im = im.convert("L")
    arr = np.asarray(im, dtype=np.uint8)
    # Add clean 4 px white padding around tight word crops (matching line crop margin)
    h, w = arr.shape
    bg = int(np.percentile(arr, 90))
    pad = 4
    out = np.full((h + 2 * pad, w + 2 * pad), max(240, bg), dtype=np.uint8)
    out[pad:pad + h, pad:pad + w] = arr
    return out


def eval_lang(lang: str, model_path: str, limit: int):
    url = f"{HF_BASE}/{lang}/test-00000-of-00001.parquet"
    with tempfile.TemporaryDirectory() as td:
        pq_path = os.path.join(td, f"{lang}_test.parquet")
        subprocess.check_call(["curl", "-fsSL", "--retry", "4", "-o", pq_path, url])

        pf = pq.ParquetFile(pq_path)
        img_col, txt_col = "image", "text"

        crops_path = os.path.join(td, "crops.bin")
        refs = {}
        kept = 0
        with open(crops_path, "wb") as f:
            for batch in pf.iter_batches(batch_size=256, columns=[img_col, txt_col]):
                ims = batch.column(img_col).to_pylist()
                txs = batch.column(txt_col).to_pylist()
                for im_d, tx in zip(ims, txs):
                    if not tx:
                        continue
                    raw = im_d["bytes"] if isinstance(im_d, dict) else im_d
                    if not raw:
                        continue
                    try:
                        arr = prep_gray(raw)
                    except Exception:
                        continue
                    lid = f"{lang}_{kept}"
                    refs[lid] = unicodedata.normalize("NFC", str(tx).strip())
                    id_b = lid.encode("utf-8")
                    f.write(struct.pack("<I", len(id_b)))
                    f.write(id_b)
                    f.write(struct.pack("<II", arr.shape[0], arr.shape[1]))
                    f.write(arr.tobytes())
                    kept += 1
                    if kept >= limit:
                        break
                if kept >= limit:
                    break

        t0 = time.time()
        out = subprocess.check_output(["./build/rec_batch", model_path, crops_path], text=True)
        dt = time.time() - t0

        ed_sum = ref_sum = exact = n_seen = 0
        samples = []
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            lid, hyp = parts[0], unicodedata.normalize("NFC", parts[1].strip())
            if lid not in refs:
                continue
            ref = refs[lid]
            d = edit_dist(hyp, ref)
            ed_sum += d
            ref_sum += max(len(ref), 1)
            if hyp == ref:
                exact += 1
            n_seen += 1
            if len(samples) < 3:
                samples.append((ref, hyp))

        cer = ed_sum / max(ref_sum, 1)
        ca = max(0.0, 100.0 * (1.0 - cer))
        sa = 100.0 * exact / max(n_seen, 1)
        ms_per = 1000.0 * dt / max(n_seen, 1)
        return dict(n=n_seen, ca=ca, cer=cer * 100.0, sa=sa, ms=ms_per, samples=samples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best.binn")
    ap.add_argument("--langs", default="hindi,bengali,tamil,kannada,telugu,malayalam")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="eval/mozhi_zeroshot.json")
    args = ap.parse_args()

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    results = {}
    print(f"=== OFFICIAL Mozhi Indic OCR Zero-Shot Benchmark ({args.model}, N={args.n}/lang) ===", flush=True)
    for lang in langs:
        r = eval_lang(lang, args.model, args.n)
        results[lang] = r
        pub = PUBLISHED.get(lang, {})
        tess = pub.get("tesseract", 0.0)
        goog = pub.get("google", 0.0)
        print(f"  {lang:<10s} (N={r['n']:3d}) | BiNN-OCR CA: {r['ca']:5.1f}% (SA: {r['sa']:4.1f}%, {r['ms']:4.1f} ms/w) | "
              f"Tesseract: {tess:4.1f}% | Google: {goog:4.1f}%", flush=True)
        for ref, hyp in r["samples"][:2]:
            print(f"    REF: {ref}   |   HYP: {hyp}", flush=True)

    mean_ca = sum(v["ca"] for v in results.values()) / max(len(results), 1)
    print(f"\nMean Zero-Shot Mozhi CA ({len(results)} langs): {mean_ca:.2f}%", flush=True)
    json.dump(dict(model=args.model, n=args.n, mean_ca=mean_ca, results=results),
              open(args.out, "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
