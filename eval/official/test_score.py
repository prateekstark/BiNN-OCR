"""Checks for the scorer primitives. Run: python eval/official/test_score.py"""
import difflib, random
import score as s

assert s.ratio("abc", "abc") == 100 and s.ratio("abc", "xyz") == 0
assert abs(s.ratio("this is a test", "this is a test!") - 96.55172413793103) < 1e-9  # rapidfuzz README value
assert s.partial_ratio("this is a test", "this is a test!") == 100
assert s.near("PATTERN", "---PATERN---", 1) == [3] and s.near("abc", "xxabcxxabc", 0) == [2, 7]


def lcs(a, b):
    p = [0] * (len(b) + 1)
    for x in a:
        q = [0]
        for j, y in enumerate(b):
            q.append(p[j] + 1 if x == y else max(p[j + 1], q[j]))
        p = q
    return p[-1]


random.seed(0)
for _ in range(300):
    a = "".join(random.choice("abc ") for _ in range(random.randint(1, 150)))
    b = "".join(random.choice("abc ") for _ in range(random.randint(1, 200)))
    assert abs(s.ratio(a, b) - 200 * lcs(a, b) / (len(a) + len(b))) < 1e-9
    if len(a) < 40 and len(a) < len(b):
        m = len(a)
        w = [b[max(0, i):i + m] for i in range(1 - m, len(b))]
        assert abs(s.partial_ratio(a, b) - max(200 * lcs(a, x) / (m + len(x)) for x in w)) < 1e-9
t = dict(type="table", cell="4", up="2", left="3", top_heading="b", max_diffs=0)
assert s.run_test(t, "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |", None)
assert s.run_test(dict(type="table", cell="x", top_heading="H", max_diffs=0),
                  "<table><tr><th colspan=2>H</th></tr><tr><td>y</td><td>x</td></tr></table>", None)
r = s.Render()
r.ensure([r"\frac{a}{b}", r"{a \over b}", r"\frac{b}{a}", r"x = \frac{a}{b} + c", r"\bad{"])
assert s.math_eq(r.mem[r"\frac{a}{b}"], r.mem[r"{a \over b}"])
assert s.math_eq(r.mem[r"\frac{a}{b}"], r.mem[r"x = \frac{a}{b} + c"])
assert not s.math_eq(r.mem[r"\frac{a}{b}"], r.mem[r"\frac{b}{a}"])
assert not s.math_eq(r.mem[r"\frac{a}{b}"], r.mem[r"\bad{"])
assert s.norm("“a” – **b**") == '"a" - b'
print("scorer checks passed")
