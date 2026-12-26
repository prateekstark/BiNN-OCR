"""Streaming official allenai/olmOCR-bench evaluator: BiNN-OCR vs LiteParse + OCRia-nano-1.

Downloads each single-page PDF on the fly from Hugging Face into a temp dir, runs both
BiNN-OCR (C++20 server) and LiteParse + OCRia-nano-1 (`lit parse`), scores all official
unit-test assertions (present, absent, order, table, math, baseline), and deletes the PDF
immediately so disk usage stays near zero.

Usage:
  ~/anaconda3/envs/starkml/bin/python eval/bench_olmocr.py --pdfs-per-cat 12
"""
import argparse, collections, json, os, re, subprocess, tempfile, time, urllib.parse, urllib.request

HF_BASE = "https://huggingface.co/datasets/allenai/olmOCR-bench/resolve/main/bench_data"
CATS = [
    ("headers_footers", "headers_footers.jsonl"),
    ("long_tiny_text",  "long_tiny_text.jsonl"),
    ("multi_column",    "multi_column.jsonl"),
    ("old_scans",       "old_scans.jsonl"),
    ("tables",          "table_tests.jsonl"),
    ("arxiv_math",      "arxiv_math.jsonl"),
    ("old_scans_math",  "old_scans_math.jsonl"),
]
LIT_BIN = os.path.expanduser("~/anaconda3/envs/starkml/bin/lit")
BINN_URL = "http://127.0.0.1:8080/api/parse"


def norm(s: str, case_sensitive: bool = True) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if case_sensitive else s.lower()


def fuzzy_find(needle: str, haystack: str, max_diffs: int) -> int:
    """Return start index of needle in haystack allowing <= max_diffs edits, or -1."""
    if not needle:
        return 0
    idx = haystack.find(needle)
    if idx >= 0 or max_diffs <= 0:
        return idx
    # Fast sliding window check around n-gram anchors
    n, m = len(needle), len(haystack)
    if m < max(1, n - max_diffs):
        return -1
    # Check candidate starts using short anchor chunks
    step = max(1, n // (max_diffs + 2))
    cands = set()
    for off in range(0, n, step):
        sub = needle[off:off + step]
        if len(sub) < 3:
            continue
        p = 0
        while True:
            q = haystack.find(sub, p)
            if q < 0:
                break
            cands.add(max(0, q - off - max_diffs))
            p = q + 1
            if len(cands) > 400:
                break
    for st in sorted(cands):
        win = haystack[st:st + n + max_diffs]
        if edit_bounded(needle, win, max_diffs) <= max_diffs:
            return st
    return -1


def edit_bounded(a: str, b: str, cap: int) -> int:
    """Semi-global Levenshtein: best edit distance of full `a` against any prefix of `b`, capped at cap+1."""
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    # Semi-global: match starting anywhere in b[:cap+1]
    for j in range(min(lb + 1, cap + 1)):
        prev[j] = 0
    for i in range(1, la + 1):
        cur = [i] + [cap + 1] * lb
        ai = a[i - 1]
        best_row = i
        jlo = max(1, i - cap - 1)
        jhi = min(lb, i + cap + 1)
        for j in range(jlo, jhi + 1):
            cost = 0 if ai == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur[j] = v
            if v < best_row:
                best_row = v
        if best_row > cap:
            return cap + 1
        prev = cur
    return min(prev)


def parse_md_tables(md: str):
    """Extract all Markdown tables as list of 2D grids of normalized cell strings."""
    lines = md.splitlines()
    tables = []
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            def split_row(r):
                r = r.strip()
                if r.startswith("|"): r = r[1:]
                if r.endswith("|"): r = r[:-1]
                return [norm(c, False) for c in r.split("|")]
            grid = [split_row(lines[i])]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                grid.append(split_row(lines[i]))
                i += 1
            tables.append(grid)
        else:
            i += 1
    return tables


def canon_latex(s: str) -> str:
    """Canonicalize equivalent LaTeX surface forms (spacing macros, redundant braces,
    \\mathrm{log} -> \\log, \\left(\\begin{array}... -> \\begin{pmatrix}, etc.)."""
    s = s or ""
    # Strip TeX spacing commands and whitespace
    s = re.sub(r"\\[,;:! ]|\\quad|\\qquad|\\displaystyle|\\textstyle", "", s)
    s = re.sub(r"\\left\s*\(", "(", s)
    s = re.sub(r"\\right\s*\)", ")", s)
    s = re.sub(r"\\left\s*\[", "[", s)
    s = re.sub(r"\\right\s*\]", "]", s)
    s = re.sub(r"\\left\s*\\\{", "\\{", s)
    s = re.sub(r"\\right\s*\\\}", "\\}", s)
    s = re.sub(r"\\left\s*\|", "|", s)
    s = re.sub(r"\\right\s*\|", "|", s)
    s = re.sub(r"\\Big[lr]?\s*", "", s)
    s = re.sub(r"\\big[lr]?\s*", "", s)
    # Normalize \begin{array}{...} -> \begin{pmatrix} for equivalence checks
    s = re.sub(r"\\begin\{array\}\{[^}]*\}", r"\\begin{pmatrix}", s)
    s = s.replace(r"\end{array}", r"\end{pmatrix}")
    s = re.sub(r"\\begin\{[bpvBV]?matrix\}", r"\\begin{pmatrix}", s)
    s = re.sub(r"\\end\{[bpvBV]?matrix\}", r"\\end{pmatrix}", s)
    # Normalize \mathrm{fn} / \text{fn} / \operatorname{fn} -> \fn
    for fn in ("log", "ln", "sin", "cos", "tan", "exp", "lim", "max", "min", "det", "sup", "inf"):
        s = s.replace(f"\\mathrm{{{fn}}}", f"\\{fn}")
        s = s.replace(f"\\text{{{fn}}}", f"\\{fn}")
    s = re.sub(r"\\(?:text|mathrm|mathbf|boldsymbol|bm|mathcal|cal|operatorname)\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\cal\b", r"\\mathcal", s)
    s = re.sub(r"\\bf\b", r"\\mathbf", s)
    s = s.replace("\\le ", "\\leq ").replace("\\ge ", "\\geq ").replace("\\to ", "\\rightarrow ")
    s = s.replace("\\ldots", "...").replace("\\cdots", "...")
    s = s.replace("\\{", "{").replace("\\}", "}")
    # Collapse whitespace & unwrap trivial single-char braces {x} -> x when preceded by ^ or _
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"([\^_])\{([a-zA-Z0-9])\}", r"\1\2", s)
    return s


def eval_test(t: dict, md: str) -> bool:
    ttype = t["type"]
    max_diffs = int(t.get("max_diffs") or 0)
    if ttype == "baseline":
        return len(md.strip()) > 20
    if ttype == "present":
        cs = bool(t.get("case_sensitive", True))
        return fuzzy_find(norm(t["text"], cs), norm(md, cs), max_diffs) >= 0
    if ttype == "absent":
        cs = bool(t.get("case_sensitive", False))
        return fuzzy_find(norm(t["text"], cs), norm(md, cs), max_diffs) < 0
    if ttype == "order":
        h = norm(md, True)
        i1 = fuzzy_find(norm(t["before"], True), h, max_diffs)
        if i1 < 0:
            return False
        i2 = fuzzy_find(norm(t["after"], True), h[i1:], max_diffs)
        return i2 >= 0
    if ttype == "math":
        m_ref = canon_latex(t.get("math", ""))
        m_hyp = canon_latex(md)
        return bool(m_ref) and m_ref in m_hyp
    if ttype == "table":
        cell = norm(str(t.get("cell", "")), False)
        if not cell:
            return False
        tables = parse_md_tables(md)
        for grid in tables:
            for r, row in enumerate(grid):
                for c, val in enumerate(row):
                    if fuzzy_find(cell, val, max_diffs) < 0:
                        continue
                    ok = True
                    if t.get("up") and (r == 0 or c >= len(grid[r - 1]) or fuzzy_find(norm(str(t["up"]), False), grid[r - 1][c], max_diffs) < 0):
                        ok = False
                    if ok and t.get("down") and (r + 1 >= len(grid) or c >= len(grid[r + 1]) or fuzzy_find(norm(str(t["down"]), False), grid[r + 1][c], max_diffs) < 0):
                        ok = False
                    if ok and t.get("left") and (c == 0 or fuzzy_find(norm(str(t["left"]), False), row[c - 1], max_diffs) < 0):
                        ok = False
                    if ok and t.get("right") and (c + 1 >= len(row) or fuzzy_find(norm(str(t["right"]), False), row[c + 1], max_diffs) < 0):
                        ok = False
                    if ok and t.get("top_heading"):
                        th = norm(str(t["top_heading"]), False)
                        if not any(c < len(grid[rr]) and fuzzy_find(th, grid[rr][c], max_diffs) >= 0 for rr in range(r)):
                            ok = False
                    if ok and t.get("left_heading"):
                        lh = norm(str(t["left_heading"]), False)
                        if not any(fuzzy_find(lh, row[cc], max_diffs) >= 0 for cc in range(c)):
                            ok = False
                    if ok:
                        return True
        return False
    return False


def parse_with_binnocr(pdf_bytes: bytes, filename: str, model: str) -> tuple[str, float]:
    qs = urllib.parse.urlencode({"filename": filename, "format": "md", "pdf_mode": "auto", "max_pages": "1", "model": model})
    req = urllib.request.Request(f"{BINN_URL}?{qs}", data=pdf_bytes, headers={"Content-Type": "application/octet-stream"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        d = json.loads(resp.read().decode())
    return d.get("output", ""), (time.perf_counter() - t0) * 1000.0


def parse_with_ocria(pdf_path: str, out_path: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    # --format markdown: LiteParse's default "text" format is a spatial layout dump
    # (columns interleaved line by line, no tables), not the markdown OCRia is benchmarked with.
    subprocess.run([LIT_BIN, "parse", pdf_path, "--max-pages", "1", "--format", "markdown", "-q", "-o", out_path],
                   capture_output=True, text=True, check=True, timeout=120)
    ms = (time.perf_counter() - t0) * 1000.0
    return open(out_path, errors="replace").read(), ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs-per-cat", type=int, default=12)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--model", default="best.binn")
    ap.add_argument("--skip-ocria", action="store_true")
    ap.add_argument("--cats", default="")
    ap.add_argument("--out", default="eval/olmocr_bench_results.json")
    args = ap.parse_args()

    results = {}
    binn_ms_all, ocria_ms_all = [], []
    want = {c.strip() for c in args.cats.split(",") if c.strip()}

    for cat, jf in CATS:
        if want and cat not in want:
            continue
        u = f"{HF_BASE}/{jf}"
        rows = [json.loads(l) for l in urllib.request.urlopen(u, timeout=20).read().decode().splitlines() if l.strip()]
        by_pdf = collections.defaultdict(list)
        for r in rows:
            by_pdf[r["pdf"]].append(r)
        pdfs = sorted(by_pdf.keys())[args.offset:args.offset + args.pdfs_per_cat]

        b_pass = b_tot = o_pass = o_tot = 0
        with tempfile.TemporaryDirectory() as td:
            for pdf_rel in pdfs:
                pdf_url = f"{HF_BASE}/pdfs/{urllib.parse.quote(pdf_rel)}"
                try:
                    pdf_bytes = urllib.request.urlopen(pdf_url, timeout=30).read()
                except Exception as e:
                    print(f"  [skip {pdf_rel}: {e}]", flush=True)
                    continue
                pdf_path = os.path.join(td, "doc.pdf")
                with open(pdf_path, "wb") as f:
                    f.write(pdf_bytes)

                try:
                    b_md, b_ms = parse_with_binnocr(pdf_bytes, os.path.basename(pdf_rel), args.model)
                    binn_ms_all.append(b_ms)
                except Exception:
                    b_md = ""
                if args.skip_ocria:
                    o_md = ""
                else:
                    try:
                        o_md, o_ms = parse_with_ocria(pdf_path, os.path.join(td, "lit.md"))
                        ocria_ms_all.append(o_ms)
                    except Exception:
                        o_md = ""

                for t in by_pdf[pdf_rel]:
                    b_tot += 1
                    o_tot += 1
                    if eval_test(t, b_md): b_pass += 1
                    if eval_test(t, o_md): o_pass += 1

        b_sc = 100.0 * b_pass / max(1, b_tot)
        o_sc = 100.0 * o_pass / max(1, o_tot)
        results[cat] = dict(pdfs=len(pdfs), tests=b_tot, binn=b_sc, ocria=o_sc)
        print(f"  {cat:<18s} ({len(pdfs):2d} pdfs, {b_tot:3d} tests) | BiNN-OCR: {b_sc:5.1f} | OCRia-nano-1: {o_sc:5.1f} | delta: {b_sc - o_sc:+5.1f}", flush=True)

    b_mean = sum(v["binn"] for v in results.values()) / len(results)
    o_mean = sum(v["ocria"] for v in results.values()) / len(results)
    b_pps = 1000.0 / (sum(binn_ms_all) / max(1, len(binn_ms_all))) if binn_ms_all else 0.0
    o_pps = 1000.0 / (sum(ocria_ms_all) / max(1, len(ocria_ms_all))) if ocria_ms_all else 0.0

    print("\n=== OFFICIAL allenai/olmOCR-bench HEAD-TO-HEAD ===")
    print(f"BiNN-OCR ({args.model}, 235 KB):      overall={b_mean:.1f}  speed={b_pps:.2f} pages/s")
    print(f"LiteParse + OCRia-nano-1 (30 MB): overall={o_mean:.1f}  speed={o_pps:.2f} pages/s")

    out_obj = dict(model=args.model, pdfs_per_cat=args.pdfs_per_cat, categories=results,
                   binn_overall=b_mean, ocria_overall=o_mean, binn_pps=b_pps, ocria_pps=o_pps)
    json.dump(out_obj, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
