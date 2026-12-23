"""Full-suite olmOCR-bench harness (all 1,403 PDFs / 7,019 tests by default).

PDFs, OCRia-nano-1 outputs and per-PDF BiNN markdown are cached under $BINN_BENCH_DIR
(default ~/.cache/binn-olmocr-bench). Downloads retry; --resume reuses saved BiNN outputs.
Usage: python eval/bench_olmocr_full.py [--offset 0 --n 100000] [--cats a,b] [--port 8080]
       [--tag full] [--ocria] [--resume] [--out eval/olmocr_bench_full.json]
Writes per-test pass/fail and per-category scores."""
import argparse, collections, json, os, subprocess, sys, time, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_olmocr as B

S = os.environ.get("BINN_BENCH_DIR", os.path.expanduser("~/.cache/binn-olmocr-bench"))
CACHE = os.path.join(S, "cache")
os.makedirs(CACHE, exist_ok=True)


def jsonl(jf):
    p = os.path.join(CACHE, jf)
    if not os.path.exists(p):
        open(p, "wb").write(urllib.request.urlopen(f"{B.HF_BASE}/{jf}", timeout=30).read())
    return [json.loads(l) for l in open(p) if l.strip()]


def pdf_path(rel):
    p = os.path.join(CACHE, "pdfs", rel)
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        for k in range(6):
            try:
                data = urllib.request.urlopen(f"{B.HF_BASE}/pdfs/{urllib.parse.quote(rel)}", timeout=60).read()
                break
            except Exception as e:
                print(f"  [download retry {k} {rel}: {e}]", flush=True); time.sleep(10 * (k + 1))
        else:
            raise RuntimeError(f"download failed {rel}")
        open(p + ".tmp", "wb").write(data); os.replace(p + ".tmp", p)
    return p


def ocria_md(rel):
    p = os.path.join(CACHE, "ocria_markdown", rel + ".md")
    if os.path.exists(p):
        return open(p, errors="replace").read()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    try:
        B.parse_with_ocria(pdf_path(rel), p)
        return open(p, errors="replace").read()
    except Exception as e:
        print(f"  [ocria fail {rel}: {e}]", flush=True)
        open(p, "w").write("")
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--cats", default="")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--ocria", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    B.BINN_URL = f"http://127.0.0.1:{a.port}/api/parse"
    want = {c for c in a.cats.split(",") if c}
    out = {"cats": {}, "tests": []}
    ms = []
    for cat, jf in B.CATS:
        if want and cat not in want:
            continue
        by = collections.defaultdict(list)
        for r in jsonl(jf):
            by[r["pdf"]].append(r)
        pdfs = sorted(by)[a.offset:a.offset + a.n]
        bp = op = tot = 0
        for rel in pdfs:
            op_ = os.path.join(S, "out", a.tag, rel.replace("/", "__") + ".md")
            if a.resume and os.path.exists(op_):
                md = open(op_).read()
            else:
                pb = open(pdf_path(rel), "rb").read()
                try:
                    md, t = B.parse_with_binnocr(pb, os.path.basename(rel), "best.binn"); ms.append(t)
                except Exception as e:
                    md = ""; print(f"  [binn fail {rel}: {e}]", flush=True)
                os.makedirs(os.path.dirname(op_), exist_ok=True)
                open(op_, "w").write(md)
            omd = ocria_md(rel) if a.ocria else None
            for t in by[rel]:
                tot += 1
                b = B.eval_test(t, md); bp += b
                o = B.eval_test(t, omd) if omd is not None else None
                op += bool(o)
                out["tests"].append(dict(cat=cat, pdf=rel, id=t.get("id"), type=t["type"], binn=b, ocria=o))
        out["cats"][cat] = dict(pdfs=len(pdfs), tests=tot, binn=100 * bp / max(1, tot),
                                ocria=(100 * op / max(1, tot)) if a.ocria else None)
        c = out["cats"][cat]
        print(f"  {cat:<16s} n={tot:3d} binn={c['binn']:5.1f}" + (f" ocria={c['ocria']:5.1f}" if a.ocria else ""), flush=True)
    cs = out["cats"].values()
    out["binn_overall"] = sum(c["binn"] for c in cs) / len(out["cats"])
    if a.ocria:
        out["ocria_overall"] = sum(c["ocria"] for c in cs) / len(out["cats"])
    out["pps"] = 1000 / (sum(ms) / max(1, len(ms))) if ms else 0
    print(f"OVERALL binn={out['binn_overall']:.2f}" + (f" ocria={out['ocria_overall']:.2f}" if a.ocria else "") + f" pps={out['pps']:.2f}")
    json.dump(out, open(a.out or os.path.join(S, a.tag + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
