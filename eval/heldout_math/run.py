"""Scanned-math hold-out: 30 pages from six public-domain books that are not in olmOCR-bench.

olmOCR-bench has only 36 scanned-math PDFs, and all of them were looked at during development. Use this set to confirm
a gain, not to tune. Pages were drawn with a fixed random seed; pages with little mathematics were skipped. The formulas in
tests.txt were transcribed by eye and are compared by rendering, as in the olmOCR-bench `math` tests.

    python eval/heldout_math/run.py [--systems binn,ocria] [--build build]

Page images are fetched from the Internet Archive on first use and kept outside the repository.
"""
import argparse, collections, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "official")]
import bench_olmocr  # noqa: E402
import gate  # noqa: E402
import score  # noqa: E402

BOOKS = dict(hardy="courseofpuremath00hardrich", granville="elementsofdiffer00granuoft", whittaker="courseofmodernan00whit",
             bromwich="introductiontoth00bromuoft", hobson="treatiseonplanet00hobsuoft", burnside="theoryofequation00burnuoft")
CACHE = os.path.join(score.S, "heldout_math")


def load():
    pages, cur = {}, None
    for line in open(os.path.join(HERE, "tests.txt"), encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("@"):
            cur = tuple(line[1:].split())
            pages[cur] = []
        elif line and not line.startswith("#"):
            pages[cur].append(line)
    return pages


def page_pdf(book, leaf):
    from PIL import Image
    pdf = os.path.join(CACHE, f"{book}_n{leaf}.pdf")
    if not os.path.exists(pdf):
        jpg = os.path.join(CACHE, "raw", f"{book}_n{leaf}.jpg")
        os.makedirs(os.path.dirname(jpg), exist_ok=True)
        if not os.path.exists(jpg):
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", jpg,
                            f"https://archive.org/download/{BOOKS[book]}/page/n{leaf}_w1500.jpg"], check=True)
        im = Image.open(jpg).convert("L")
        im.save(pdf, resolution=im.width / 5.5, quality=95)  # these books are about 5.5 inches wide
    return pdf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default="binn,ocria")
    ap.add_argument("--build", default=os.path.join(gate.ROOT, "build"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    pages, rd, res = load(), score.Render(), {}
    for name in a.systems.split(","):
        md = {}
        if name == "binn":
            with gate.Server(a.build):
                for p in pages:
                    md[p] = bench_olmocr.parse_with_binnocr(open(page_pdf(*p), "rb").read(), "p.pdf", "best.binn")[0]
        else:
            for p in pages:
                out = os.path.join(CACHE, "ocria_{}_{}.md".format(*p))
                md[p] = open(out).read() if os.path.exists(out) else bench_olmocr.parse_with_ocria(page_pdf(*p), out)[0]
        res[name] = {p: [bool(score.run_test(dict(type="math", math=m), md[p], rd)) for m in ms] for p, ms in pages.items()}
    rd.ensure([m for ms in pages.values() for m in ms])
    broken = [m for ms in pages.values() for m in ms if not rd.mem[m]]
    assert not broken, f"these reference formulas do not render: {broken}"
    n = sum(map(len, pages.values()))
    for name, r in res.items():
        by = collections.defaultdict(list)
        for (book, _), v in r.items():
            by[book] += v
        print(f"{name}: {sum(map(sum, r.values()))}/{n} = {100 * sum(map(sum, r.values())) / n:.1f}  "
              + "  ".join(f"{b} {100 * sum(v) / len(v):.0f}" for b, v in by.items()))
    if a.out:
        json.dump({k: {" ".join(p): v for p, v in r.items()} for k, r in res.items()}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
