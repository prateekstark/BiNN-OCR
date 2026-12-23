"""Typeset formulas like those of old school and university textbooks, as gray crops at scan resolution.

The benchmark pages were used only to see which kinds of formulas exist (algebra, calculus, vectors); no formula is
copied from them. Damage (low resolution, 1-bit scans, uneven ink) is added while training, see train_math_v4.py.

    python research/prepare_textbook_math.py --n 60000 --out research/data/textbook_math --jobs 6 [--seed 1]
"""
import argparse, os, random, re, subprocess, sys, tempfile
from multiprocessing import Pool

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
LATEX_RE = re.compile(r"\\[a-zA-Z]+|\\[^a-zA-Z\s]|[^\s]")
GREEK = r"\alpha \beta \gamma \theta \phi \psi \omega \lambda \mu \xi \eta \rho \sigma \tau \epsilon \delta \kappa \nu \zeta \pi".split()
PRE = [r"\usepackage{amsmath,amssymb}"] * 5 + [r"\usepackage{amsmath,amssymb}\usepackage{mathptmx}", r"\usepackage{amsmath,amssymb}\usepackage{mathpazo}",
                                              r"\usepackage{amsmath,amssymb}\usepackage{newcent}", r"\usepackage{amsmath,amssymb}\usepackage{bookman}"]


class G:
    """Random formulas. Every method returns LaTeX made of tokens of the model's vocabulary."""

    def __init__(self, r):
        self.r = r
        self.pool = r.choice([["x"], ["x", "y"], ["x", "y", "z"], ["a", "b"], ["a", "b", "c"], ["a", "b", "c", "x"], ["m", "n", "p"], ["t", "x"],
                              ["u", "v"], ["r", "s", "t"], ["p", "q"], ["k", "n"], ["h", "x"], ["x", "y", "a", "b"], list("abcdefghkmnpqrstuvwxyz"),
                              r.sample(GREEK, 2), [r.choice(GREEK), "x"], [r.choice(GREEK), "a"], ["A", "B", "C"], ["X", "Y"]])

    def p(self, q): return self.r.random() < q
    def var(self): return self.r.choice(self.pool)

    def num(self):
        r = self.r.random()
        n = str(self.r.randint(2, 9)) if r < .55 else str(self.r.randint(10, 99)) if r < .8 else str(self.r.randint(100, 2400)) if r < .9 else \
            f"{self.r.randint(0, 40)}.{self.r.randint(1, 999)}" if r < .95 else f"{self.r.randint(1, 99)},{self.r.randint(0, 999):03d}"
        return n

    def sub(self, v):
        r = self.r.random()
        if r < .80: return v
        if r < .90: return f"{v}_{{{self.r.choice('0123in')}}}"
        if r < .97: return v + "^{\\prime}"
        return v + self.r.choice(["^{\\prime\\prime}", "_{%d}^{\\prime}" % self.r.randint(1, 3)])

    def pw(self, b):
        r = self.r.random()
        if r < .62: return f"{b}^{{{self.r.randint(2, 6)}}}" if "^" not in b else b
        if "^" in b: return b
        if r < .72: return f"{b}^{{{self.r.choice('nmkp')}}}"
        if r < .80: return f"{b}^{{-{self.r.randint(1, 4)}}}"
        if r < .88: return f"{b}^{{\\frac{{{self.r.randint(1, 5)}}}{{{self.r.randint(2, 5)}}}}}"
        if r < .94: return f"{b}^{{{self.r.choice('nmk')}{self.r.choice('+-')}{self.r.randint(1, 3)}}}"
        return f"{b}^{{{self.r.randint(2, 4)}{self.r.choice('nmx')}}}"

    def mono(self):
        s = self.num() if self.p(.45) else ""
        for v in dict.fromkeys(self.var() for _ in range(self.r.choice([1, 1, 1, 2, 2, 3]))):
            v = self.sub(v)
            s += self.pw(v) if self.p(.35) else v
        return s

    def poly(self, n=None):
        n = n or self.r.choice([2, 2, 2, 3, 3, 4])
        s = ("-" if self.p(.12) else "") + (self.num() if self.p(.12) else self.mono())
        for _ in range(n - 1): s += self.r.choice("+-") + (self.num() if self.p(.3) else self.mono())
        return s

    def paren(self, s=None):
        s = s or self.poly(2)
        tall = "\\frac" in s
        a, b = self.r.choice([("(", ")")] * 6 + [("[", "]"), ("\\{", "\\}")])
        return f"\\left{a}{s}\\right{b}" if tall else f"{a}{s}{b}"

    def func(self):
        v = self.var()
        f = self.r.choice(["\\sin", "\\cos", "\\tan", "\\sin", "\\cos", "\\log", "\\sec", "\\cot", "\\csc", "\\exp", "\\sinh", "\\cosh"])
        if self.p(.3) and f not in ("\\log", "\\exp"): f += "^{%s}" % self.r.choice(["2", "2", "-1", "-1", "3", "n"])
        arg = v if self.p(.55) else self.num() + v if self.p(.4) else self.paren() if self.p(.5) else f"\\frac{{{self.mono() if self.p(.5) else v}}}{{{self.r.choice(['2', '3', 'a', 'b', 'n'])}}}"
        return f + (" " if arg[0].isalpha() else "") + arg

    def frac(self, d=0):
        def part():
            r = self.r.random()
            if r < .22: return str(self.r.randint(1, 12))
            if r < .5: return self.mono()
            if r < .86 or d > 0: return self.poly(self.r.choice([2, 2, 3]))
            return self.root() if r < .97 else self.frac(d + 1)
        return f"\\frac{{{part()}}}{{{part()}}}"

    def root(self):
        s = self.poly(2) if self.p(.6) else self.mono() if self.p(.6) else str(self.r.randint(2, 30))
        return f"\\sqrt[{self.r.randint(3, 5)}]{{{s}}}" if self.p(.1) else f"\\sqrt{{{s}}}"

    def factor(self):
        return self.r.choices([self.mono, self.paren, self.frac, self.root, self.func, lambda: self.pw(self.paren()), lambda: f"{self.r.choice('fgF')}({self.var()})"], [34, 16, 18, 9, 10, 9, 4])[0]()

    def expr(self, n=None):
        s = "-" if self.p(.1) else ""
        for i in range(n or self.r.choice([1, 1, 2, 2, 3])):
            if i: s += self.r.choice("+-")
            s += self.factor() + (self.factor() if self.p(.22) else "")
        return s

    def chain(self, f, n=None):
        s = f()
        for _ in range(n or self.r.choice([1, 1, 1, 2])): s += "=" + (f() if self.p(.75) else self.num())
        return ("=" + s) if self.p(.12) else s

    # ---- kinds of formulas
    def equation(self): return self.poly() + "=" + self.r.choice([lambda: "0", self.num, self.poly, self.mono])()
    def general(self): return self.chain(self.expr)

    def brackets(self):
        def nest(d):
            s = ("-" if self.p(.2) else "") + (self.num() if self.p(.3) else "") + self.var()
            for _ in range(self.r.choice([1, 1, 2])):
                t = (self.num() if self.p(.3) else "") + self.var()
                s += self.r.choice("+-") + (nest(d - 1) if d > 0 and self.p(.75) else f"\\overline{{{t}{self.r.choice('+-')}{self.var()}}}" if self.p(.2) else t)
            a, b = [("(", ")"), ("[", "]"), ("\\{", "\\}")][min(d, 2)] if self.p(.8) else ("(", ")")
            return a + s + b
        s = (self.num() if self.p(.4) else "") + self.var() + self.r.choice("+-") + nest(self.r.randint(0, 3))
        return s + ("." if self.p(.3) else "")

    def ratio(self):
        t = lambda: self.mono() if self.p(.4) else self.num() if self.p(.5) else self.var()
        c = self.r.choice([":"] * 4 + ["\\colon"]).replace("\\colon", ":")
        return f"{t()}{c}{t()}" + self.r.choice(["=", "=", "::"]) + f"{t()}{c}{t()}" + (f"=1{c}{self.num()}" if self.p(.1) else "")

    def arithmetic(self):
        s = self.num()
        for _ in range(self.r.randint(1, 4)):
            s += self.r.choice(["+", "-", "\\times", "\\div", "\\times "]).strip()
            s += " " * 0 + (f"\\frac{{{self.r.randint(1, 20)}}}{{{self.r.randint(2, 60)}}}" if self.p(.4) else self.num())
        return re.sub(r"(\\[a-z]+)(?=[a-z])", r"\1 ", s) + ("=" + self.num() if self.p(.7) else "")

    def integral(self):
        v = self.r.choice(["x", "x", "x", "y", "z", "t", "u", "\\theta", "\\alpha", "s", "r"])
        self.pool = [v, v, v, self.r.choice("abcn")]
        dv = "d" + (" " * 0) + v
        lim = ""
        if self.p(.4):
            lo, hi = self.r.choice([("0", "\\infty"), ("0", "1"), ("a", "b"), ("0", "\\pi"), ("0", "\\frac{\\pi}{2}"), ("-\\infty", "\\infty"), ("x_{0}", "x_{1}"), ("0", v), ("-a", "a"), ("0", "a"), ("1", "2")])
            lim = f"_{{{lo}}}^{{{hi}}}"
        def one():
            n = self.r.choice(["\\int"] * 8 + ["\\int\\int", "\\iint"])
            r = self.r.random()
            if r < .45: body = f"\\frac{{{self.r.choice(['', '', self.mono(), self.func()])}{dv}}}{{{self.r.choice([self.poly, self.root, lambda: self.pw(self.paren()), lambda: self.mono() + self.root()])()}}}"
            elif r < .75: body = self.factor() + dv
            elif r < .9: body = self.paren(self.poly()) + dv
            else: body = f"e^{{{self.r.choice(['-', ''])}{self.mono()}}}" + (self.func() if self.p(.5) else "") + dv
            return n + lim + body
        s = one()
        if self.p(.65): s += "=" + (one() if self.p(.3) else self.r.choice([self.expr, self.frac, lambda: self.frac() + self.func(), lambda: f"\\log{self.paren()}", lambda: self.frac() + one()])())
        if self.p(.12): s = "=" + s
        if self.p(.12): s += "+C"
        return s

    def derivative(self):
        y, x = self.r.choice([("y", "x"), ("y", "x"), ("u", "x"), ("s", "t"), ("x", "t"), ("z", "x"), ("r", "\\theta"), ("v", "t"), ("y", "t")])
        self.pool = [x, y, self.r.choice("abk")]
        d = self.r.choice(["d", "d", "d", "\\partial "])
        def D(k=1):
            f = d.strip()
            sep = " " if f != "d" else ""
            return f"\\frac{{{f}{sep}{y}}}{{{f}{sep}{x}}}" if k == 1 else f"\\frac{{{f}^{{{k}}}{y}}}{{{f}{sep}{x}^{{{k}}}}}"
        r = self.r.random()
        if r < .4: return D(self.r.choice([1, 1, 2])) + "=" + self.expr()
        if r < .7: return D(2) + self.r.choice("+-") + self.r.choice([self.num(), self.var(), ""]) + D() + self.r.choice("+-") + self.mono() + "=" + self.r.choice(["0", self.func(), self.poly()])
        if r < .85: return f"d{y}={self.expr()}d{x}"
        return self.paren(self.poly()) + f"d{x}" + self.r.choice(["+", "=", "-"]) + self.paren(self.poly()) + f"d{y}" + self.r.choice(["", "=0"])

    def trig(self):
        self.pool = [self.r.choice(["\\theta", "\\phi", "\\alpha", "A", "x", "B"])]
        f = lambda: (self.r.choice(["", "", self.num()]) + self.func())
        s = f()
        for _ in range(self.r.choice([1, 1, 2])): s += self.r.choice(["+", "-", ""]) + f()
        return s + "=" + self.r.choice([lambda: "1", f, self.frac, lambda: f() + self.r.choice("+-") + f()])()

    def series(self):
        k, v = self.r.choice("nkir"), self.var()
        r = self.r.random()
        if r < .35: return f"{self.r.choice(['S', 'e^{x}', 'f(x)', 's'])}=1+{v}+{v}^{{2}}+\\cdots+{v}^{{{k}}}"
        if r < .65: return f"\\sum_{{{k}={self.r.randint(0, 1)}}}^{{{self.r.choice(['n', '\\infty', 'N'])}}}{self.r.choice([self.mono(), self.frac(), v + '_{' + k + '}', v + '^{' + k + '}'])}" + ("=" + self.expr() if self.p(.5) else "")
        if r < .85: return f"\\lim_{{{v}\\to {self.r.choice(['0', '\\infty', 'a'])}}}{self.frac()}={self.r.choice([self.num(), '0', '1', self.mono()])}"
        a = self.r.randint(1, 5)
        return ",".join([str(a * i) for i in range(1, self.r.randint(4, 6))]) + ",\\ldots"

    def linear(self):
        v = self.r.choice([["x", "y", "z"], ["A", "B", "C"], ["x_{1}", "x_{2}", "x_{3}"], ["\\xi_{1}", "\\xi_{2}", "\\xi_{3}"], ["dx", "dy", "dz"]])
        c = self.r.choice([["a", "b", "c"], ["d", "e", "f"], ["l", "m", "n"], ["g", "h", "k"], ["p", "q", "r"]])
        pr = self.r.choice(["", "", "^{\\prime}", "^{\\prime\\prime}", "_{1}", "_{2}"])
        n = self.r.choice([2, 3, 3])
        s = "+".join(f"{a}{pr}{b}" for a, b in zip(c[:n], v[:n])) + (self.r.choice([f"+{self.r.choice('dD')}", ""]))
        return self.r.choice([s + "=0", f"{v[0]}^{{\\prime}}={s}", s + "=" + self.num(), f"{self.r.choice('XYZABC')}={s}"])

    def func_def(self):
        f, v = self.r.choice(["f", "f", "F", "g", "\\phi", "\\psi", "h"]), self.r.choice(["x", "x", "t", "a", "y", "x+h", "-x", "x,y", "x,y,z", "2", "0"])
        if v[0].isalpha() and len(v) == 1: self.pool = [v]
        return f"{f}({v})" + self.r.choice(["=" + self.poly(), "=" + self.expr(), "=0", "=" + self.poly() + "=" + self.num(), f"-{f}(a)={self.poly()}"])

    def vector(self):
        x = self.r.choice(["\\xi", "x", "y", "\\eta", "r"])
        a, b = self.r.sample(["1", "2", "3", "i", "k"], 2)
        dot = lambda s: f"\\dot{{{s}}}" if self.p(.3) else s
        r = self.r.random()
        if r < .5: return f"{dot(x + '_{' + a + '}')}{dot(x + '_{' + b + '}')}=" + self.r.choice(["0", "1", f"-{x}_{{{b}}}{x}_{{{a}}}=0", self.mono()])
        if r < .75: return f"{dot(x)}^{{2}}=" + self.r.choice(["1", "0", f"{x}_{{1}}^{{2}}+{x}_{{2}}^{{2}}+{x}_{{3}}^{{2}}"])
        return f"[{dot(x)}{dot(x)}]=" + self.r.choice(["0", self.frac(), self.mono()])

    def geometry(self):
        P = lambda: "".join(self.r.sample("ABCDEFGHKMNOPQR", 2))
        r = self.r.random()
        if r < .4: return P() + "=" + self.r.choice([P(), self.num(), self.mono(), P() + "+" + P()])
        if r < .6: return f"{P()}^{{2}}={P()}^{{2}}" + self.r.choice("+-") + f"{P()}^{{2}}"
        if r < .8: return f"{P()}:{P()}" + self.r.choice(["=", "::"]) + f"{P()}:{P()}"
        return f"\\frac{{{P()}}}{{{P()}}}=\\frac{{{P()}}}{{{P()}}}"

    def matrix(self):
        n, m = self.r.choice([(2, 2), (2, 2), (3, 3), (2, 3), (3, 1), (2, 1)])
        e = lambda: self.r.choice([self.var, self.var, lambda: self.sub(self.var()), lambda: str(self.r.randint(0, 9)), self.mono])()
        b = "\\\\".join("&".join(e() for _ in range(m)) for _ in range(n))
        l, q = self.r.choice([("|", "|"), ("|", "|"), ("(", ")"), ("[", "]")])
        s = f"\\left{l}\\begin{{array}}{{{'c' * m}}}{b}\\end{{array}}\\right{q}"
        return s + ("=" + self.r.choice(["0", self.poly()]) if self.p(.6) else "")

    def relation(self): return self.poly(self.r.choice([1, 2])) + self.r.choice(["<", ">", "\\leq ", "\\geq ", "\\neq ", "\\equiv "]) + self.r.choice([self.num(), self.poly(2), "0"])
    def short(self): return self.sub(self.var()) + "=" + self.r.choice([self.num, self.mono, self.frac, self.root, lambda: "\\pm " + self.root(), lambda: "-" + self.num()])()

    KINDS = ["equation", "general", "brackets", "ratio", "arithmetic", "integral", "derivative", "trig", "series", "linear", "func_def", "vector", "geometry", "matrix", "relation", "short"]
    W = [13, 18, 5, 4, 4, 13, 8, 5, 5, 5, 6, 4, 4, 2, 2, 7]

    def formula(self):
        s = getattr(self, self.r.choices(self.KINDS, self.W)[0])()
        q = self.r.random()
        if q < .06:
            w = self.r.choice(["Let", "or", "and", "if", "when", "Put", "hence", "since", "where", "then", "but", "If", "Hence", "so that", "for", "area"])
            s = f"\\text{{{w}}}~{s}" if self.p(.6) else f"{s}~\\text{{{w}}}~{getattr(self, self.r.choice(['short', 'equation']))()}"
        elif q < .14: s += "," + self.r.choice(["", "~", "\\quad "]) + getattr(self, self.r.choice(["short", "short", "equation", "geometry"]))()
        if self.p(.22) and s[-1] not in ".,": s += self.r.choice(",.;.,")
        return s


def tex_of(s, r):
    """What is typeset: the label plus, sometimes, a sign that the model has no token for and has to skip."""
    t = s.replace("~", "\\ ")
    if r.random() < .35: t = t.replace("\\sqrt{", "\\oldroot{")  # a root sign with a separate line, as in old print
    if r.random() < .05: t = "\\therefore\\ " + t
    return t


def batch(job):
    seed, count, vset = job
    r = random.Random(seed)
    fs = []
    while len(fs) < count:
        s = G(r).formula()
        k = LATEX_RE.findall(s.replace("~", ""))
        if 3 <= len(k) <= 118 and all(t in vset for t in k): fs.append((s, k))
    dpi = r.randint(78, 190)  # text of 11 pt then has the pixel height it has on a scanned page
    pre = r.choice(PRE) + "\n\\newcommand\\oldroot[1]{\\surd\\overline{#1}}"
    if r.random() < .5: pre += "\n\\AtBeginDocument{\\thickmuskip=%dmu\\medmuskip=%dmu\\thinmuskip=%dmu}" % (r.randint(4, 12), r.randint(2, 9), r.randint(1, 6))
    out = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        body = "\n\\newpage\n".join(f"$\\displaystyle {tex_of(s, r)}$" for s, _ in fs)
        open(td + "/v.tex", "w").write(f"\\documentclass[11pt]{{article}}\n{pre}\n\\usepackage[paperwidth=60in,textwidth=58in,margin=1in]{{geometry}}\n\\pagestyle{{empty}}\\parindent0pt\n\\begin{{document}}\n{body}\n\\end{{document}}\n")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-format=dvi", "-output-directory", td, td + "/v.tex"], capture_output=True)
        subprocess.run(["dvipng", "-D", str(dpi), "-T", "tight", "-gamma", "1.4", "-bg", "rgb 1.0 1.0 1.0", "-o", td + "/e%d.png", td + "/v.dvi"], capture_output=True)
        n_pages = len([f for f in os.listdir(td) if f.endswith(".png")])
        if n_pages != len(fs): return []  # an error moved the pages: labels would not match
        for i, (s, k) in enumerate(fs, 1):
            a = np.asarray(Image.open(f"{td}/e{i}.png").convert("L"))
            if a.shape[0] < 6 or a.shape[1] < 8 or a.shape[0] > 260 or a.shape[1] > 1400: continue
            out.append((a, k))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--vocab", default=os.path.join(HERE, "data", "math_vocab512.txt"))
    a = ap.parse_args()
    vocab = open(a.vocab, encoding="utf-8").read().split("\n")
    v2i = {t: i for i, t in enumerate(vocab)}
    per = 200
    jobs = [(a.seed * 1000003 + i, per, frozenset(v2i)) for i in range(int(a.n / per * 1.6) + 2)]
    size, toks, n, bad = [], [], 0, 0
    with Pool(a.jobs) as pool, open(a.out + ".bin", "wb") as f:
        for res in pool.imap_unordered(batch, jobs):
            bad += not res
            for im, k in res:
                f.write(im.tobytes())
                size.append(im.shape)
                toks.append([v2i[t] for t in k])
                n += 1
            if len(size) // 5000 != (len(size) - len(res)) // 5000: print(n, "formulas,", bad, "batches dropped", flush=True)
            if n >= a.n:
                pool.terminate()
                break
    size = np.asarray(size, np.int32)
    np.savez_compressed(a.out + ".npz", size=size, off=np.concatenate([[0], np.cumsum(size[:, 0].astype(np.int64) * size[:, 1])]),
                        tok_off=np.concatenate([[0], np.cumsum([len(t) for t in toks])]), toks=np.concatenate(toks).astype(np.int16))
    print("done", n, "formulas,", os.path.getsize(a.out + ".bin") >> 20, "MB,", bad, "batches dropped")


if __name__ == "__main__":
    main()
