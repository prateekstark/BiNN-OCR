"""Scorer that follows the official olmOCR-bench rules (allenai/olmocr, olmocr/bench, Apache-2.0).

Differences from eval/bench_olmocr.py, which this replaces for reported numbers:
  - text is normalized (quotes, dashes, markdown emphasis, NFC) before matching;
  - present/absent use partial_ratio, order uses fuzzy matches, tables use markdown AND HTML with spans;
  - math is rendered with KaTeX in headless Chrome and compared by MathML / glyph neighbours;
  - the `baseline` category is included, one test per PDF that has none.
Not the official code: rapidfuzz, fuzzysearch and Playwright are replaced by fuzz.cpp and katex_render.mjs.

Usage: python eval/official/score.py NAME=OUT_DIR [NAME2=DIR2 ...] [--cats a,b] [--out result.json]
  OUT_DIR holds <rel pdf path with / as __>.md or <rel pdf path>.md. Missing files are reported and
  the PDF is excluded for every system, so that partial runs compare like with like.
"""
import argparse, collections, ctypes, functools, hashlib, json, os, re, sqlite3, subprocess, sys, tempfile, unicodedata
import numpy as np
from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.environ.get("BINN_BENCH_DIR", os.path.expanduser("~/.cache/binn-olmocr-bench"))
CATS = dict(arxiv_math="arxiv_math.jsonl", headers_footers="headers_footers.jsonl", long_tiny_text="long_tiny_text.jsonl",
            multi_column="multi_column.jsonl", old_scans="old_scans.jsonl", old_scans_math="old_scans_math.jsonl",
            tables="table_tests.jsonl")
sys.setrecursionlimit(100000)

# ------------------------------------------------------------------ fuzzy matching
_so = os.path.join(S, "libfuzz.so")
_src = os.path.join(HERE, "fuzz.cpp")
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(_src):
    os.makedirs(S, exist_ok=True)
    subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", _src, "-o", _so], check=True)
_L = ctypes.CDLL(_so)
_L.fz_ratio.restype = _L.fz_partial_ratio.restype = ctypes.c_double


@functools.lru_cache(20000)
def _u(s):
    return np.frombuffer(s.encode("utf-32-le", "surrogatepass"), np.uint32)


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def ratio(a, b):
    x, y = _u(a), _u(b)
    return _L.fz_ratio(_p(x), len(x), _p(y), len(y))


def partial_ratio(a, b):
    x, y = _u(a), _u(b)
    return _L.fz_partial_ratio(_p(x), len(x), _p(y), len(y))


def near(a, b, k):
    x, y = _u(a), _u(b)
    buf = (ctypes.c_int * 4096)()
    n = _L.fz_near_matches(_p(x), len(x), _p(y), len(y), int(k), buf, 4096)
    return list(buf[:n])


_MAP = {"‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"', "＿": "_", "–": "-", "—": "-", "‑": "-", "‒": "-",
        "−": "-", "\u00b5": "\u03bc"}


@functools.lru_cache(50000)
def norm(s):
    if s is None:
        return None
    s = re.sub(r"<br/?>", " ", s)
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"__(.*?)__", r"\1", s)
    s = re.sub(r"</?b>", "", s)
    s = re.sub(r"</?i>", "", s)
    s = re.sub(r"(\*\*|__)(.*?)\1", r"\2", s)
    s = re.sub(r"(\*|_)(.*?)\1", r"\2", s)
    s = re.sub(r"\s+", " ", s)
    s = unicodedata.normalize("NFC", s)
    for a, b in _MAP.items():
        s = s.replace(a, b)
    return s


# ------------------------------------------------------------------ tables
class Table:
    def __init__(self, rows):
        """rows: list of lists of (text, rowspan, colspan, is_heading)."""
        self.text, self.head, meta, occ, active = {}, set(), {}, [], []
        for r, cells in enumerate(rows):
            ent, c, i = [], 0, 0
            while i < len(cells) or c < len(active):
                if c < len(active) and active[c] is not None:
                    cid, rem = active[c]
                    ent.append(cid)
                    active[c] = (cid, rem - 1) if rem > 1 else None
                    c += 1
                    continue
                if i >= len(cells):
                    ent.append(None)
                    c += 1
                    continue
                text, rs, cs, h = cells[i]
                i += 1
                cid = (r, c)
                self.text[cid] = text
                if h:
                    self.head.add(cid)
                meta[cid] = (rs, cs)
                active.extend([None] * (c + cs - len(active)))
                for k in range(c, c + cs):
                    ent.append(cid)
                    active[k] = (cid, rs - 1) if rs > 1 else None
                c += cs
            occ.append(ent)
        while any(a is not None for a in active):
            ent = []
            for c, a in enumerate(active):
                ent.append(a[0] if a else None)
                if a:
                    active[c] = (a[0], a[1] - 1) if a[1] > 1 else None
            occ.append(ent)
        W = max((i for row in occ for i, v in enumerate(row) if v is not None), default=-1) + 1
        occ = [(row + [None] * W)[:W] for row in occ]
        H = len(occ)
        self.rel = {k: {c: set() for c in self.text} for k in ("up", "down", "left", "right")}

        def first(cells, cid, key):
            for v in cells:
                if v is not None and v != cid:
                    self.rel[key][cid].add(v)
                    return
        for cid, (rs, cs) in meta.items():
            r0, c0 = cid
            r1, c1 = r0 + rs - 1, c0 + cs - 1
            for r in range(r0, r1 + 1):
                first((occ[r][c] for c in range(c1 + 1, W)), cid, "right")
                first((occ[r][c] for c in range(c0 - 1, -1, -1)), cid, "left")
            for c in range(c0, c1 + 1):
                first((occ[r][c] for r in range(r1 + 1, H)), cid, "down")
                first((occ[r][c] for r in range(r0 - 1, -1, -1)), cid, "up")

    def heading(self, start, key):
        rel, heads, ends, seen, todo = self.rel[key], set(), set(), set(), {start}
        while todo:
            c = todo.pop()
            seen.add(c)
            if c in self.head:
                heads.add(c)
            if not rel.get(c):
                ends.add(c)
            else:
                todo |= rel[c] - seen
        heads.discard(start)
        ends.discard(start)
        return heads or ends


def _md_rows(lines):
    sep = next((i for i, l in enumerate(lines) if (c := l.replace("|", "").strip()) and all(x in "- :" for x in c)), None)
    out = []
    for i, l in enumerate(lines):
        if i == sep or (l.strip() and all(c in "- :|" for c in l)):
            continue
        cells = [c.strip() for c in l.split("|")]
        if cells and cells[0] == "":
            cells = cells[1:]
        if cells and cells[-1] == "":
            cells = cells[:-1]
        if cells:
            out.append(cells)
    return [[(c, 1, 1, r == 0 or k == 0) for k, c in enumerate(row)] for r, row in enumerate(out)]


def _span(v):
    try:
        return max(1, int(v)) if v not in (None, "", 0) else 1
    except (TypeError, ValueError):
        return 1


@functools.lru_cache(64)
def tables(md):
    out, cur = [], []
    for l in md.strip().split("\n") + [""]:
        if "|" in l:
            cur.append(l)
            continue
        if len(cur) >= 2:
            rows = _md_rows(cur)
            if rows:
                out.append(Table(rows))
        cur = []
    if "<table" in md.lower():
        for t in BeautifulSoup(md, "html.parser").find_all("table"):
            trs = t.find_all("tr")
            rows = []
            for i, tr in enumerate(trs):
                hd, spec = tr.find_parent("thead") is not None, []
                for c in tr.find_all(["th", "td"], recursive=False):
                    for br in c.find_all("br"):
                        br.replace_with("\n")
                    rs = max(1, len(trs) - i) if str(c.get("rowspan", "")).strip() == "0" else _span(c.get("rowspan"))
                    spec.append((c.get_text(separator="").strip(), rs, _span(c.get("colspan")), c.name == "th" or hd))
                rows.append(spec)
            if any(rows):
                out.append(Table(rows))
    return out


def table_test(t, md):
    k = t.get("max_diffs") or 0
    thr = lambda s: max(0.5, 1 - k / max(1, len(s)))
    cell = norm(t["cell"])
    for tb in tables(md):
        for rc, txt in tb.text.items():
            if ratio(cell, norm(txt)) / 100 < thr(cell):
                continue
            for key in ("up", "down", "left", "right", "left_heading", "top_heading"):
                want = norm(t.get(key) or "")
                if not want:
                    continue
                cands = tb.rel[key][rc] if key in tb.rel else tb.heading(rc, "left" if key == "left_heading" else "up")
                if not any(ratio(want, norm(tb.text[c])) / 100 >= thr(want) for c in cands):
                    break
            else:
                return True
    return False


# ------------------------------------------------------------------ math
class Render:
    def __init__(self):
        self.db = sqlite3.connect(os.path.join(S, "katex_cache.db"))
        self.db.execute("create table if not exists eq(eq text primary key, js text)")
        self.mem = {}

    def ensure(self, eqs):
        todo = []
        for e in set(eqs):
            if e not in self.mem:
                r = self.db.execute("select js from eq where eq=?", (e,)).fetchone()
                if r:
                    self.mem[e] = self._prep(json.loads(r[0]))
                else:
                    todo.append(e)
        if not todo:
            return
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, "i.json"), os.path.join(td, "o.jsonl")
            json.dump(todo, open(a, "w"))
            subprocess.run(["node", os.path.join(HERE, "katex_render.mjs"), os.path.join(S, "katex"), a, b], check=True)
            got = [json.loads(l) for l in open(b, encoding="utf-8")]
        assert len(got) == len(todo)
        for e, g in zip(todo, got):
            g.pop("eq", None)
            self.db.execute("insert or replace into eq values(?,?)", (e, json.dumps(g)))
            self.mem[e] = self._prep(g)
        self.db.commit()

    @staticmethod
    def _prep(g):
        ws = re.compile(r"[\s\u200a-\u200d\u2060\ufeff]+")
        if "error" in g:
            return ws.sub("", g["error"]), [], True
        sem = BeautifulSoup(g["mathml"], "xml").find("semantics")
        inner = "".join(str(c) for c in sem.contents if getattr(c, "name", None) != "annotation") if sem else g["mathml"]
        ch = []
        for text, x, y, w, h in g["spans"]:
            text = ws.sub("", text)
            for i, c in enumerate(text):
                ch.append((c, x + w * i / len(text) + w / len(text) / 2, y + h / 2))
        return ws.sub("", inner), ch, False


def _nb(sp, tol=5):
    out = []
    xs = np.array([s[1] for s in sp]); ys = np.array([s[2] for s in sp])
    for i in range(len(sp)):
        dx, dy = xs - xs[i], ys - ys[i]
        r = []
        for d, ok in ((-dy, (dy < 0) & (abs(dx) <= tol)), (dy, (dy > 0) & (abs(dx) <= tol)),
                      (-dx, (dx < 0) & (abs(dy) <= tol)), (dx, (dx > 0) & (abs(dy) <= tol))):
            ok[i] = False
            r.append(int(np.where(ok, d, np.inf).argmin()) if ok.any() else None)
        out.append(r)
    return out


def math_eq(ref, hyp):
    if ref[0] in hyp[0]:
        return True
    H, R = ref[1], hyp[1]
    pos = collections.defaultdict(list)
    for j, r in enumerate(R):
        pos[r[0]].append(j)
    if any(h[0] not in pos for h in H):
        return False
    hn, rn = _nb(H), _nb(R)
    used, asg, steps = [False] * len(R), {}, [0]

    def bt(i):
        if i == len(H):
            return True
        steps[0] += 1
        if steps[0] > 200000:
            return False
        for c in pos[H[i][0]]:
            if used[c]:
                continue
            asg[i] = c
            used[c] = True
            ok = True
            for a, b in zip(hn[i], rn[c]):
                if a is not None and (b is None or (asg[a] != b if a in asg else R[b][0] != H[a][0])):
                    ok = False
                    break
            if ok and bt(i + 1):
                return True
            used[c] = False
            del asg[i]
        return False
    return bt(0)


def equations(md, no_dollar=False):
    pats = [r"\\\((.+?)\\\)", r"\\\[(.+?)\\\]"] + ([] if no_dollar else [r"\$\$(.+?)\$\$", r"\$(.+?)\$"])
    out = []
    for p in pats:
        out += [e.strip() for e in re.findall(p, md, re.S)]
        md = re.sub(p, "", md, flags=re.S)
    return out


# ------------------------------------------------------------------ dispatch
_BAD = re.compile("[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
                  "\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]")


def baseline_test(t, md):
    if t.get("max_length") is not None:
        s = re.sub(r"!\[.*?\]\(.*?\)", "", md) if t.get("max_length_skips_image_alt_tags") else md
        return sum(c.isalnum() for c in s) <= t["max_length"]
    if not any(c.isalnum() for c in md):
        return False
    text = re.sub(r"\s+", " ", md)
    for n in range(1, 6):
        g, cnt, p = text[-n:], 0, len(text) - n
        while p >= 0 and text[p:p + n] == g:
            cnt += 1
            p -= n
        if cnt > (t.get("max_repeats") or 30):
            return False
    return not (t.get("check_disallowed_characters", True) and _BAD.search(md))


def run_test(t, md, rd):
    k, ty = t.get("max_diffs") or 0, t["type"]
    if ty in ("present", "absent"):
        q, h = norm(t["text"]), norm(md)
        if not t.get("case_sensitive", True):
            q, h = q.lower(), h.lower()
        f, l = t.get("first_n"), t.get("last_n")
        h = h[:f] + h[-l:] if f and l else h[:f] if f else h[-l:] if l else h
        hit = partial_ratio(q, h) / 100 >= 1 - k / max(1, len(q))
        return hit == (ty == "present")
    if ty == "order":
        h = norm(md)
        a = near(norm(t["before"]), h, k)
        b = near(norm(t["after"]), h, k) if a else []
        return bool(a and b and min(a) < max(b))
    if ty == "table":
        return table_test(t, md)
    if ty == "math":
        eqs = equations(md, t.get("ignore_dollar_delimited"))
        if t["math"] in eqs:
            return True
        rd.ensure([t["math"]] + eqs)
        ref = rd.mem[t["math"]]
        return any(math_eq(ref, rd.mem[e]) for e in dict.fromkeys(eqs))
    if ty == "baseline":
        return baseline_test(t, md)
    raise ValueError(ty)


def load_tests(cats):
    tests = []
    for c in cats:
        for l in open(os.path.join(S, "cache", CATS[c]), encoding="utf-8"):
            if l.strip():
                t = json.loads(l)
                t["cat"] = c
                tests.append(t)
    have = {t["pdf"] for t in tests if t["type"] == "baseline"}
    for p in dict.fromkeys(t["pdf"] for t in tests):
        if p not in have:
            tests.append(dict(pdf=p, id=p + "_baseline", type="baseline", cat="baseline"))
    return tests


def heldout_pdfs(tests):
    """PDFs never inspected during tuning: the first 40 per category were used by earlier work, and
    half of the rest (by hash) is the development set."""
    by = collections.defaultdict(set)
    for t in tests:
        if t["cat"] != "baseline":
            by[t["cat"]].add(t["pdf"])
    return {p for v in by.values() for p in sorted(v)[40:] if int(hashlib.sha1(p.encode()).hexdigest(), 16) % 2}


def read_md(d, rel):
    for p in (os.path.join(d, rel.replace("/", "__") + ".md"), os.path.join(d, rel + ".md")):
        if os.path.exists(p):
            return open(p, encoding="utf-8", errors="replace").read()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--cats", default=",".join(CATS))
    ap.add_argument("--split", choices=["all", "dev", "heldout"], default="all")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sysd = dict(s.split("=", 1) for s in a.systems)
    tests = load_tests([c for c in a.cats.split(",") if c])
    if a.split != "all":
        ho = heldout_pdfs(tests)
        tests = [t for t in tests if (t["pdf"] in ho) == (a.split == "heldout")]
    pdfs = list(dict.fromkeys(t["pdf"] for t in tests))
    mds = {n: {p: read_md(d, p) for p in pdfs} for n, d in sysd.items()}
    ok = {p for p in pdfs if all(mds[n][p] is not None for n in sysd)}
    if len(ok) < len(pdfs):
        print(f"PARTIAL: {len(ok)}/{len(pdfs)} PDFs have output from every system; the rest are excluded")
    rd = Render()
    math_pdfs = {t["pdf"] for t in tests if t["type"] == "math"} & ok
    rd.ensure([t["math"] for t in tests if t["type"] == "math" and t["pdf"] in ok]
              + [e for n in sysd for p in math_pdfs for e in equations(mds[n][p])])
    res = [dict(cat=t["cat"], pdf=t["pdf"], id=t.get("id"), type=t["type"],
                **{n: bool(run_test(t, mds[n][t["pdf"]], rd)) for n in sysd}) for t in tests if t["pdf"] in ok]
    out = dict(pdfs=len(ok), total_pdfs=len(pdfs), cats={}, overall={}, tests=res)
    print(f"{'category':<18}{'tests':>7}" + "".join(f"{n:>12}" for n in sysd))
    for c in list(CATS) + ["baseline"]:
        r = [x for x in res if x["cat"] == c]
        if r:
            out["cats"][c] = dict(tests=len(r), **{n: 100 * sum(x[n] for x in r) / len(r) for n in sysd})
            print(f"{c:<18}{len(r):>7}" + "".join(f"{out['cats'][c][n]:>12.1f}" for n in sysd))
    for n in sysd:
        out["overall"][n] = sum(v[n] for v in out["cats"].values()) / len(out["cats"])
    print(f"{'OVERALL':<18}{len(res):>7}" + "".join(f"{out['overall'][n]:>12.1f}" for n in sysd))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
