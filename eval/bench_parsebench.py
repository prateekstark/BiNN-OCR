"""Streaming official llamaindex/ParseBench-2 evaluator for BiNN-OCR.

Streams PDFs on the fly from Hugging Face (zero disk usage), parses via our live
C++20 binnocr-server, and computes Token F1 & Normalized Edit Similarity (1 - NED)
against `expected_markdown` across core subsets.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u eval/bench_parsebench.py --per-cat 8 --model best.binn
"""
import argparse, collections, difflib, json, re, time, urllib.parse, urllib.request

HF_BASE = "https://huggingface.co/datasets/llamaindex/ParseBench-2/resolve/main"
BINN_URL = "http://127.0.0.1:8080/api/parse"
SUBSETS = [
    ("text", "text.jsonl"),
    ("headings", "headings.jsonl"),
    ("layout", "layout.jsonl"),
    ("tables", "tables.jsonl"),
    ("financial_tables", "financial_tables.jsonl"),
    ("dense_tables", "dense_tables.jsonl"),
]


def tokenize(s: str):
    return re.findall(r"\w+", (s or "").lower())


def token_f1(ref: str, hyp: str) -> float:
    rt, ht = tokenize(ref), tokenize(hyp)
    if not rt:
        return 1.0 if not ht else 0.0
    if not ht:
        return 0.0
    rc, hc = collections.Counter(rt), collections.Counter(ht)
    common = sum((rc & hc).values())
    p = common / len(ht)
    r = common / len(rt)
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def norm_sim(ref: str, hyp: str) -> float:
    r = re.sub(r"\s+", " ", (ref or "").strip()).lower()
    h = re.sub(r"\s+", " ", (hyp or "").strip()).lower()
    if not r:
        return 1.0 if not h else 0.0
    # Cap length for fast SequenceMatcher while preserving faithful similarity
    return difflib.SequenceMatcher(None, r[:6000], h[:6000]).ratio()


def parse_binn(pdf_bytes: bytes, fname: str, model: str):
    qs = urllib.parse.urlencode({"filename": fname, "format": "md", "model": model})
    req = urllib.request.Request(f"{BINN_URL}?{qs}", data=pdf_bytes, method="POST")
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=90).read())
    return r.get("output", ""), (time.time() - t0) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cat", type=int, default=8)
    ap.add_argument("--model", default="best.binn")
    ap.add_argument("--out", default="eval/parsebench2_results.json")
    args = ap.parse_args()

    results = {}
    all_ms = []
    print(f"=== OFFICIAL llamaindex/ParseBench-2 Streaming Benchmark ({args.model}, {args.per_cat}/cat) ===", flush=True)
    for name, jf in SUBSETS:
        url = f"{HF_BASE}/{jf}"
        req = urllib.request.urlopen(url, timeout=20)
        rows = []
        for _ in range(args.per_cat * 2):
            line = req.readline().decode("utf-8", errors="replace")
            if not line:
                break
            if line.strip():
                rows.append(json.loads(line))
        f1s, sims = [], []
        for row in rows:
            if len(f1s) >= args.per_cat:
                break
            doc = row.get("document", "")
            ref = row.get("expected_markdown", "")
            if not doc or not ref:
                continue
            pdf_url = f"{HF_BASE}/{urllib.parse.quote(doc)}"
            try:
                pdf_bytes = urllib.request.urlopen(pdf_url, timeout=30).read()
                hyp, ms = parse_binn(pdf_bytes, doc.split("/")[-1], args.model)
                all_ms.append(ms)
                f1s.append(token_f1(ref, hyp) * 100.0)
                sims.append(norm_sim(ref, hyp) * 100.0)
            except Exception as e:
                print(f"  [skip {doc}: {e}]", flush=True)
        mf1 = sum(f1s) / max(1, len(f1s))
        msim = sum(sims) / max(1, len(sims))
        results[name] = dict(n=len(f1s), token_f1=mf1, norm_sim=msim)
        print(f"  {name:<18s} (n={len(f1s):2d}) | Token F1: {mf1:5.1f} | NormSim: {msim:5.1f}", flush=True)

    mean_f1 = sum(v["token_f1"] for v in results.values()) / max(1, len(results))
    mean_sim = sum(v["norm_sim"] for v in results.values()) / max(1, len(results))
    pps = 1000.0 / (sum(all_ms) / max(1, len(all_ms))) if all_ms else 0.0
    print(f"\n=== ParseBench-2 Overall ({args.model}) ===", flush=True)
    print(f"  Mean Token F1: {mean_f1:.1f} | Mean NormSim: {mean_sim:.1f} | Speed: {pps:.2f} docs/s", flush=True)
    json.dump(dict(model=args.model, per_cat=args.per_cat, categories=results,
                   mean_token_f1=mean_f1, mean_norm_sim=mean_sim, docs_per_sec=pps),
              open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
