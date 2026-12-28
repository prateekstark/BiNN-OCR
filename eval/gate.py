"""Release check: one command that decides whether a build may replace the last release.

    python eval/gate.py --tag NAME                          # olmOCR dev split, Mozhi, speed, size, ctest
    python eval/gate.py --tag NAME --split all --identical ~/.cache/binn-olmocr-bench/out/REF
    python eval/gate.py --tag NAME --split all --parsebench DIR --update   # accept: rewrite both release files

Compares with eval/release.json and eval/parsebench2_official.json, and exits 1 when a limit is broken. A release must also beat
OCRia overall on both benchmarks. ParseBench-2 takes hours, so the gate only reads a finished run of parsebench_provider.py, which
must come from the same programs and models. Parsed Markdown goes to
~/.cache/binn-olmocr-bench/out/NAME. The held-out split is scored only with --split all or heldout.
"""
import argparse, concurrent.futures as cf, json, os, shutil, socket, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(HERE, "official")]
import bench_mozhi  # noqa: E402
import bench_olmocr  # noqa: E402
import score  # noqa: E402

RELEASE = os.path.join(HERE, "release.json")
MODELS = ("best.binn", "math_1bit.binn", "pagenet_multi_1bit.binn", "indic_letters.bin", "table_1bit.bin")
LANGS = ("hindi", "bengali", "tamil", "kannada", "telugu", "malayalam")
# Largest accepted change against the release.
MAX_DROP_CATEGORY, MAX_DROP_MOZHI, MAX_SLOWDOWN, MAX_MODEL_MB = 0.5, 0.3, 1.25, 5.0
PARSEBENCH = os.path.join(HERE, "parsebench2_official.json")
OCRIA_PARSEBENCH = 59.2    # published overall score
MAX_DROP_PARSEBENCH = 0.5  # per part: text, formatting, tables, charts, layout, forms
# PDFs per speed group, all from the development split; parsed one at a time.
SPEED = dict(old_scans=10, old_scans_math=10, long_tiny_text=10, arxiv_math=20, tables=20)


class Server:
    """A private copy of the build, so that a rebuild during a run changes nothing."""

    def __init__(self, build):
        self.dir = tempfile.mkdtemp(prefix="binn_gate_")
        for b in ("binnocr-server", "binnocr-pdfglyphs"):
            if os.path.exists(os.path.join(build, b)):
                shutil.copy2(os.path.join(build, b), self.dir)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.log = open(os.path.join(self.dir, "log"), "w")
        self.p = subprocess.Popen([os.path.join(self.dir, "binnocr-server"), "--port", str(port), "--models-dir",
                                   os.environ.get("BINN_MODELS", os.path.join(ROOT, "models")), "--web-dir", os.path.join(ROOT, "web")],
                                  stdout=self.log, stderr=self.log)
        bench_olmocr.BINN_URL = f"http://127.0.0.1:{port}/api/parse"
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("server did not start")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.kill()
        self.p.wait()
        self.log.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def parse(rel):
    path = os.path.join(score.S, "cache", "pdfs", rel)
    return bench_olmocr.parse_with_binnocr(open(path, "rb").read(), os.path.basename(rel), "best.binn")


def parsebench(folder, build):
    """Scores of a finished ParseBench-2 run, and why it cannot be used, if so."""
    import hashlib
    out, err = {}, []
    try:
        made = json.load(open(os.path.join(folder, "build.json")))
        s = json.load(open(os.path.join(folder, "parsebench-2", "_score", "binnocr", "_next_score.json")))
    except OSError as e:
        return dict(errors=[f"ParseBench-2 result is missing: {e}"])
    for name, h in made["files"].items():
        f = os.path.join(build if name.startswith("binnocr") else os.path.join(ROOT, "models"), name)
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
            err.append(f"the ParseBench-2 result was made with another {name}")
    need = {x["subset"] for d in s["dimensions"].values() for x in d["slots"]}
    if "all" not in made["groups"] and need - set(made["groups"]):
        err.append(f"ParseBench-2 subsets not parsed with this build: {sorted(need - set(made['groups']))}")
    if s["missing_dimensions"]:
        err.append(f"ParseBench-2 parts without a score: {s['missing_dimensions']}")
    out["overall"] = 100 * (s["next_score"] or 0.0)
    out["dimensions"] = {k: 100 * d["score"] for k, d in s["dimensions"].items() if d["score"] is not None}
    out["subsets"] = {k: {x["subset"]: dict(metric=x["metric"], score=100 * x["score"], documents=x["documents"]) for x in d["slots"] if x["score"] is not None}
                      for k, d in s["dimensions"].items()}
    return dict(out, errors=err)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--build", default=os.path.join(ROOT, "build"))
    ap.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--identical", default="", help="also require byte-identical Markdown to this output directory")
    ap.add_argument("--only", default="", help="comma list out of tests,speed,olmocr,mozhi")
    ap.add_argument("--parsebench", default="", help="output folder of a finished eval/parsebench_provider.py run (all subsets) with this build")
    ap.add_argument("--allow-slower", action="store_true", help="report groups over the speed limit without failing; their old times stay the reference")
    ap.add_argument("--update", action="store_true", help="write the result to eval/release.json; needs --split all and --parsebench")
    a = ap.parse_args()
    if a.update and not (a.parsebench and a.split == "all" and not a.only):
        ap.error("--update needs the whole gate: --split all, --parsebench DIR and no --only")
    only = set(a.only.split(",")) if a.only else {"tests", "speed", "olmocr", "mozhi"}
    out_dir = os.path.join(score.S, "out", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    now, bad, slower = dict(tag=a.tag, split=a.split), [], []

    now["model_mb"] = sum(os.path.getsize(os.path.join(ROOT, "models", m)) for m in MODELS) / 1e6
    if now["model_mb"] > MAX_MODEL_MB:
        bad.append(f"models are {now['model_mb']:.2f} MB, limit {MAX_MODEL_MB}")

    if "tests" in only:
        r = subprocess.run(["ctest", "--output-on-failure"], cwd=a.build, capture_output=True, text=True)
        now["ctest"] = r.returncode == 0
        if r.returncode:
            bad.append("ctest failed:\n" + r.stdout[-1500:])

    tests = score.load_tests(list(score.CATS))
    held = score.heldout_pdfs(tests)
    every = [p for p in dict.fromkeys(t["pdf"] for t in tests)
             if os.path.exists(os.path.join(score.S, "cache", "pdfs", p))]
    if "speed" in only or "olmocr" in only:
        with Server(a.build):
            if "speed" in only:
                now["speed_ms"] = {}
                for cat, n in SPEED.items():
                    ps = sorted(p for p in every if p.startswith(cat + "/") and p not in held)
                    ps = ps[::max(1, len(ps) // n)][:n]
                    parse(ps[0])  # warm the file cache and lazy tables
                    now["speed_ms"][cat] = statistics.median(min(parse(p)[1] for _ in range(2)) for p in ps)
            if "olmocr" in only:
                todo = [p for p in every if a.split == "all" or (p in held) == (a.split == "heldout")]

                def one(p):
                    try:
                        md = parse(p)[0]
                    except Exception as e:  # scored as an empty page, never skipped
                        md = ""
                        print("FAILED", p, e, flush=True)
                    with open(os.path.join(out_dir, p.replace("/", "__") + ".md"), "w", encoding="utf-8") as f:
                        f.write(md)
                    return not md
                with cf.ThreadPoolExecutor(a.jobs) as ex:
                    now["empty_pages"] = sum(ex.map(one, todo))

    if "olmocr" in only:
        now["olmocr"] = {}
        for split in dict.fromkeys([a.split, "dev" if a.split == "all" else a.split]):
            res = os.path.join(out_dir, f"score_{split}.json")
            subprocess.run([sys.executable, os.path.join(HERE, "official", "score.py"), f"new={out_dir}",
                            "ocria=" + os.path.join(score.S, "cache", "ocria_markdown"), "--split", split, "--out", res], check=True)
            r = json.load(open(res))
            now["olmocr"][split] = {c: v["new"] for c, v in r["cats"].items()} | dict(overall=r["overall"]["new"])
            now.setdefault("ocria", {})[split] = r["overall"]["ocria"]
            if a.split == "all" and r["overall"]["new"] <= r["overall"]["ocria"]:
                bad.append(f"olmOCR {split} overall {r['overall']['new']:.2f} is not above OCRia ({r['overall']['ocria']:.2f})")
        if a.identical:
            diff = [p for p in todo if score.read_md(out_dir, p) != score.read_md(a.identical, p)]
            now["changed_pages"] = len(diff)
            print(f"identical Markdown: {len(todo) - len(diff)}/{len(todo)} pages")
            if diff:
                bad.append(f"{len(diff)} pages differ from {a.identical}, first: {diff[:5]}")

    if "mozhi" in only:
        rb = os.path.join(a.build, "rec_batch")
        r = {lang: bench_mozhi.eval_lang(lang, os.path.join(ROOT, "models", "best.binn"), 400, rb) for lang in LANGS}
        now["mozhi"] = {k: v["ca"] for k, v in r.items()} | dict(mean=sum(v["ca"] for v in r.values()) / len(r))
        now["mozhi_ms_per_word"] = sum(v["ms"] for v in r.values()) / len(r)

    ref = json.load(open(RELEASE)) if os.path.exists(RELEASE) else {}
    rows = []
    # Scores are comparable only on the same split; the release file keeps one set per split.
    old = ref.get("olmocr", {})
    groups = [(f"olmOCR {sp}", new, old.get(sp, {}), MAX_DROP_CATEGORY) for sp, new in now.get("olmocr", {}).items()]
    for name, new, prev, drop in groups + [("Mozhi", now.get("mozhi", {}), ref.get("mozhi", {}), MAX_DROP_MOZHI)]:
        for k, v in new.items():
            rows.append((f"{name} {k}", v, prev.get(k), "%.2f"))
            if k in prev and v < prev[k] - (0.1 if k == "overall" else drop):
                bad.append(f"{name} {k} fell from {prev[k]:.2f} to {v:.2f}")
    for k, v in now.get("speed_ms", {}).items():
        prev = ref.get("speed_ms", {}).get(k)
        rows.append((f"ms/page {k}", v, prev, "%.0f"))
        if prev and v > prev * MAX_SLOWDOWN:
            slower.append(k)
            if not a.allow_slower:
                bad.append(f"{k} slowed from {prev:.0f} to {v:.0f} ms per page")
    if a.parsebench:
        parse_new, official = parsebench(a.parsebench, a.build), json.load(open(PARSEBENCH))
        bad += parse_new.pop("errors")
        for k, v in dict(parse_new.get("dimensions", {}), overall=parse_new.get("overall", 0.0)).items():
            prev = official["dimensions"].get(k) if k != "overall" else official["overall"]
            rows.append((f"ParseBench-2 {k}", v, prev, "%.2f"))
            if k != "overall" and prev is not None and v < prev - MAX_DROP_PARSEBENCH:
                bad.append(f"ParseBench-2 {k} fell from {prev:.2f} to {v:.2f}")
        if parse_new.get("overall", 0.0) <= OCRIA_PARSEBENCH:
            bad.append(f"ParseBench-2 overall {parse_new.get('overall', 0.0):.2f} is not above OCRia ({OCRIA_PARSEBENCH})")
    print(f"\n{'':<30}{'release':>10}{'now':>10}")
    for k, v, prev, fmt in rows:
        print(f"{k:<30}{(fmt % prev) if prev is not None else '-':>10}{fmt % v:>10}")
    print(f"{'models MB':<30}{ref.get('model_mb', 0):>10.2f}{now['model_mb']:>10.2f}")

    json.dump(now, open(os.path.join(out_dir, "gate.json"), "w"), indent=1)
    if a.update and not bad:
        new = dict(ref, **{k: v for k, v in now.items() if k not in ("olmocr", "split", "changed_pages", "empty_pages")})
        new["speed_measured_ms"] = now["speed_ms"]
        new["speed_ms"] = {k: ref["speed_ms"][k] if k in slower else v for k, v in now["speed_ms"].items()}
        if "olmocr" in now:
            new["olmocr"] = dict(ref.get("olmocr", {}), **now["olmocr"])
        json.dump(new, open(RELEASE, "w"), indent=1)
        json.dump(dict(official, **parse_new), open(PARSEBENCH, "w"), indent=1)
        print("eval/release.json and eval/parsebench2_official.json updated")
    if slower:
        print("over the speed limit: " + ", ".join(slower))
    print("\nPASS" if not bad else "\nFAIL\n- " + "\n- ".join(bad))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
