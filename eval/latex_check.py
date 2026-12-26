"""Compiles the LaTeX output of every page and reports the share that compiles.

    python eval/latex_check.py [--build build] [--n 200] [--split dev]
"""
import argparse, collections, concurrent.futures as cf, json, os, re, subprocess, sys, tempfile, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "eval", "official")]
import gate, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=os.path.join(ROOT, "build"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--keep", default="", help="directory for the .tex files that fail")
    a = ap.parse_args()
    held = score.heldout_pdfs(score.load_tests(list(score.CATS)))
    pdfs = sorted({t["pdf"] for t in score.load_tests(list(score.CATS))} - set(held))
    pdfs = pdfs[:: max(1, len(pdfs) // a.n)][: a.n]
    if a.keep: os.makedirs(a.keep, exist_ok=True)
    errors, ok, done = collections.Counter(), 0, 0
    with gate.Server(a.build):
        import bench_olmocr

        def one(p):
            data = open(os.path.join(score.S, "cache", "pdfs", p), "rb").read()
            r = urllib.request.Request(bench_olmocr.BINN_URL + "?filename=a.pdf&format=latex", data=data)
            tex = json.load(urllib.request.urlopen(r, timeout=300))["output"]
            with tempfile.TemporaryDirectory() as td:
                open(td + "/a.tex", "w").write(tex)
                try: c = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "-no-pdf", "a.tex"], cwd=td, capture_output=True, timeout=120)
                except subprocess.TimeoutExpired: return p, tex, "timeout"
                m = re.search(rb"^! (.*)$(?:\n(?!l\.).*)*\n?(l\.\d+.*)?", c.stdout, re.M)
                return p, tex, "" if c.returncode == 0 else (m.group(1).decode(errors="replace")[:70] + " | " + (m.group(2) or b"").decode(errors="replace")[-90:] if m else "unknown")

        with cf.ThreadPoolExecutor(a.jobs) as ex:
            for p, tex, err in ex.map(one, pdfs):
                done += 1
                ok += not err
                if err:
                    errors[err.split(" | ")[0]] += 1
                    print(p, "->", err)
                    if a.keep: open(os.path.join(a.keep, p.replace("/", "__") + ".tex"), "w").write(tex)
    print(f"compiled {ok} of {done} ({100 * ok / done:.1f}%)", errors.most_common(8))


if __name__ == "__main__":
    main()
