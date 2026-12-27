"""One HTML page that compares a finished run with OCRia-nano-1: scores of all pages, and one page per category side by side.

The example pages are drawn at random with a fixed seed from the development split, never chosen, and every one shows how many of its
tests each system passes. The page holds pictures and text of benchmark documents: keep it local unless their licences are cleared.

    python eval/comparison_page.py --tag release-2026-12-26 --out comparison.html [--seed 1] [--per-category 1]
"""
import argparse, base64, collections, html, json, os, random, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "official"))
import score  # noqa: E402

LIMIT = 6000  # characters of one output

STYLE = """
:root{color-scheme:light dark;--bg:#fbfaf7;--ink:#1f2328;--soft:#5d6470;--line:#d9d6cd;--card:#fff;--a:#0b6e4f;--b:#a65a00}
@media(prefers-color-scheme:dark){:root{--bg:#16181c;--ink:#e6e4de;--soft:#a2a8b3;--line:#33373e;--card:#1e2126;--a:#4cc79b;--b:#e0a058}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1400px;margin:0 auto;padding:32px 20px 80px}h1{font-size:1.9rem;margin:0 0 .3em}h2{margin:2.2em 0 .5em;font-size:1.25rem}
p{max-width:75ch}.soft{color:var(--soft)}table{border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:6px 14px;border-bottom:1px solid var(--line);text-align:right}td:first-child,th:first-child{text-align:left}
.win{font-weight:700}.bar{display:block;height:6px;border-radius:3px;margin-top:3px}.a{background:var(--a)}.b{background:var(--b)}
.trio{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}@media(max-width:900px){.trio{grid-template-columns:1fr}}
.trio>div{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}
.trio img{width:100%;height:auto;display:block}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12.5px/1.45 ui-monospace,monospace;margin:.5em 0 0;max-height:640px;overflow:auto}
.scroll{overflow-x:auto}
"""


def picture(pdf):
    r = subprocess.run(["pdftoppm", "-jpeg", "-jpegopt", "quality=70", "-r", "80", "-singlefile", pdf], capture_output=True, check=True)
    return "data:image/jpeg;base64," + base64.b64encode(r.stdout).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-category", type=int, default=1)
    ap.add_argument("--name", default="BiNN-OCR")
    ap.add_argument("--note", default="", help="a sentence about the run, for example that only the development split was scored")
    a = ap.parse_args()
    ours, theirs = os.path.join(score.S, "out", a.tag), os.path.join(score.S, "cache", "ocria_markdown")
    r = json.load(open(os.path.join(ours, "score_all.json")))
    tests = score.load_tests(list(score.CATS))
    held = score.heldout_pdfs(tests)
    passed = collections.defaultdict(lambda: [0, 0, 0])
    for t in r["tests"]:
        q = passed[t["pdf"]]
        q[0] += t["new"]
        q[1] += t["ocria"]
        q[2] += 1
    rows = ""
    for c, v in list(r["cats"].items()) + [("Overall (mean of the categories)", dict(tests=len(r["tests"]), new=r["overall"]["new"], ocria=r["overall"]["ocria"]))]:
        n, o = v["new"], v["ocria"]
        rows += (f"<tr><td>{html.escape(c)}</td><td>{v['tests']:,}</td>"
                 f"<td class='{'win' if n > o else ''}'>{n:.1f}<span class='bar a' style='width:{n:.0f}px'></span></td>"
                 f"<td class='{'win' if o > n else ''}'>{o:.1f}<span class='bar b' style='width:{o:.0f}px'></span></td></tr>")
    rng, blocks = random.Random(a.seed), ""
    for c in score.CATS:
        pages = sorted({t["pdf"] for t in tests if t["cat"] == c and t["pdf"] not in held and t["pdf"] in passed})
        for pdf in rng.sample(pages, min(a.per_category, len(pages))):
            n, o, all_ = passed[pdf]
            cells = ""
            for name, folder, k in ((a.name, ours, n), ("OCRia-nano-1", theirs, o)):
                text = score.read_md(folder, pdf) or ""
                cut = f"\n[... {len(text) - LIMIT:,} more characters]" if len(text) > LIMIT else ""
                cells += f"<div><b>{html.escape(name)}</b> <span class='soft'>{k} of {all_} tests passed</span><pre>{html.escape(text[:LIMIT] + cut) or '(empty)'}</pre></div>"
            blocks += (f"<h2>{html.escape(c)}</h2><p class='soft'>{html.escape(pdf)}</p><div class='trio'>"
                       f"<div><b>Page</b><img alt='Page of the document {html.escape(pdf)}' src='{picture(os.path.join(score.S, 'cache', 'pdfs', pdf))}'></div>{cells}</div>")
    text = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(a.name)} and OCRia-nano-1</title><style>{STYLE}</style></head><body><main>
<h1>{html.escape(a.name)} and OCRia-nano-1 on the same pages</h1>
<p>olmOCR-bench, {r['pdfs']:,} documents, {len(r['tests']):,} tests, run <code>{html.escape(a.tag)}</code>. Numbers are per cent of tests passed, scored for both systems by the same program,
<code>eval/official/score.py</code>. The higher value of a row is bold. {html.escape(a.note)}</p>
<div class="scroll"><table><tr><th>Category</th><th>Tests</th><th>{html.escape(a.name)}</th><th>OCRia-nano-1</th></tr>{rows}</table></div>
<p class="soft">Below: pages drawn at random, {a.per_category} per category (seed {a.seed}), from those that were open during development. They are samples, not proof; the table counts.</p>
{blocks}</main></body></html>"""
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(a.out, f"{len(text) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
