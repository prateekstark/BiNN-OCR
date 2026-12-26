"""Heavy augmentation for research/table_net.py. A table is a list of cells with their place in the grid; from that it is either distorted as
it is, or set again from scratch with other widths, alignments, line breaks and spacing. Then comes the damage of scans and OCR.

A word is [x0, y0, x1, y1, text, row, first column, last column, cell].
"""
import collections, math, random, re

LOOK = {"0": "Oo", "O": "0", "1": "lI", "l": "1I", "5": "S", "S": "5", "8": "B", "6": "G", ",": ".", ".": ",", "e": "c", "a": "o", "n": "u", "rn": "m", "$": "S", "%": "9"}
SYL = "ka ri to ne mu sha lo ve din par ten or al em ist und der la que ção ção ente ung heit राज का में বাং লা தமி ழ் తెలు గు ಕನ್ ನಡ 売上 合計 매출".split()


def undotted(W):
    """Without leader dots: they tie a label to its number, belong to no column, and the boxes of the data sets cut through them."""
    out = []
    for w in W:
        t = w[4]
        if re.fullmatch(r"[.…·•_\s]+", t): continue
        m = re.match(r"(.*?[^.…·_\s])[\s.…·_]{3,}$", t)
        if m: w = list(w); w[2] = w[0] + (w[2] - w[0]) * len(m[1]) / len(t); w[4] = m[1]
        out.append(w)
    return out


def parse(d):
    """Words with their place, from the boxes of rows, columns and spanning cells. None when they do not fit."""
    o = collections.defaultdict(list)
    for q in d["objects"]:
        if q[0] != "split": o[q[0]].append(q[1:])
    R = sorted(o["table row"], key=lambda b: b[1]); C = sorted(o["table column"], key=lambda b: b[0]); S = o["table spanning cell"] + o["table projected row header"]
    if len(R) < 2 or len(C) < 2: return None
    span = []
    for s in S:
        r = [i for i, b in enumerate(R) if s[1] - 1 <= (b[1] + b[3]) / 2 <= s[3] + 1]; c = [i for i, b in enumerate(C) if s[0] - 1 <= (b[0] + b[2]) / 2 <= s[2] + 1]
        if r and c: span.append((s, r[0], r[-1], c[0], c[-1]))
    W, cells, out = [], {}, 0; words = undotted(d["words"])
    for a, b, c, e, t in words:
        x, y = (a + c) / 2, (b + e) / 2; k = None
        for s, r0, r1, c0, c1 in span:
            if s[0] <= x <= s[2] and s[1] <= y <= s[3]: k = (r0, r1, c0, c1); break
        if k is None:
            r = [i for i, q in enumerate(R) if q[1] <= y <= q[3]]; j = [i for i, q in enumerate(C) if q[0] <= x <= q[2]]
            if not r or not j: out += 1; continue
            k = (r[0], r[0], j[0], j[0])
        n = cells.setdefault(k, len(cells)); W.append([a, b, c, e, t, k[0], k[2], k[3], n])
    if out > 0.05 * len(words) or len(W) < 4: return None
    return W, len(R), len(C), {n: k for k, n in cells.items()}


def width(t, cw): return max(1, sum(0.55 if c in "il.,:;'|! " else 1.45 if c in "mwMW%@" else 1.1 if c.isupper() else 1.0 for c in t)) * cw


def typeset(T, g):
    """Sets the table again."""
    W, nr, nc, cells = T; by = collections.defaultdict(list)
    for w in W: by[w[8]].append(w)
    h = 10.0; cw = g.uniform(3.9, 6.2); sp = g.uniform(0.2, 0.42) * h; pitch = h * g.uniform(1.0, 1.45); extra = h * g.choice([0, 0.1, 0.3, 0.6, 1.0, 1.6]); num = lambda t: any(c.isdigit() for c in t) and sum(c.isalpha() for c in t) <= 2
    text = {n: [w[4] for w in sorted(v, key=lambda w: (round((w[1] + w[3]) / 8), w[0]))] for n, v in by.items()}
    # some of the columns and rows
    keepc, keepr = list(range(nc)), list(range(nr))
    if nc > 2 and g.random() < 0.35: keepc = sorted(g.sample(keepc, g.randint(2, nc)))
    if nr > 3 and g.random() < 0.35: a = g.randint(0, nr - 3); keepr = list(range(a, g.randint(a + 2, nr - 1) + 1))
    if nr > 4 and g.random() < 0.15: keepr = sorted(g.sample(keepr, max(3, int(len(keepr) * g.uniform(0.5, 1)))))
    if len(keepc) > 2 and g.random() < 0.15: q = keepc[1:]; g.shuffle(q); keepc = keepc[:1] + q if all(k[2] == k[3] or k[3] - k[2] == nc - 1 for k in cells.values()) else keepc
    ci, ri = {c: i for i, c in enumerate(keepc)}, {r: i for i, r in enumerate(keepr)}; L = []
    for n, (r0, r1, c0, c1) in cells.items():
        r = [ri[x] for x in range(r0, r1 + 1) if x in ri]; c = [ci[x] for x in range(c0, c1 + 1) if x in ci]
        if r and c and n in text: L.append([n, min(r), max(r), min(c), max(c), text[n]])
    nc, nr = len(keepc), len(keepr)
    if not L: return None
    wid = lambda q: sum(width(t, cw) for t in q) + sp * (len(q) - 1); need = [3 * cw] * nc; longest = [2 * cw] * nc
    for n, r0, r1, c0, c1, t in L:
        if c0 == c1: need[c0] = max(need[c0], wid(t)); longest[c0] = max(longest[c0], max(width(x, cw) for x in t))
    room = [max(l, w * (g.uniform(0.3, 0.9) if w > 14 * cw and g.random() < 0.6 else 1.02)) for w, l in zip(need, longest)]
    tight = g.random() < 0.25; gap = [h * (g.uniform(0.25, 0.9) if tight else g.choice([0.8, 1.5, 2.5, 4]) * g.uniform(0.7, 1.5)) for _ in range(nc)]; x = [0.0]
    for c in range(nc): x.append(x[-1] + room[c] + gap[c])
    align = ["l" if c == 0 and g.random() < 0.93 else g.choice("rrrrccld") for c in range(nc)]; head = g.choice("sssccb"); valign = g.choice("tttmb"); dollar = g.random() < 0.6; first = min(2, max(1, nr // 6)); wrap = {}
    for q in L:
        n, r0, r1, c0, c1, t = q; m = x[c1 + 1] - gap[c1] - x[c0]; out = [[]]
        for u in t:
            if out[-1] and wid(out[-1] + [u]) > m + 0.5: out.append([])
            out[-1].append(u)
        wrap[n] = out
    tall = [1] * nr
    for n, r0, r1, c0, c1, t in L:
        if r0 == r1: tall[r0] = max(tall[r0], len(wrap[n]))
    for n, r0, r1, c0, c1, t in L:
        if r1 > r0: tall[r1] += max(0, len(wrap[n]) - sum(tall[r0:r1 + 1]))
    y = [0.0]
    for r in range(nr): y.append(y[-1] + tall[r] * pitch + extra * g.choice([1, 1, 1, 1, 1.8, 0.6]))
    indent = {r: g.choice([0, 0, 1, 2]) * g.uniform(0.6, 1.6) * h for r in range(nr)} if g.random() < 0.5 else {}; new = []
    for n, r0, r1, c0, c1, t in L:
        l = wrap[n]; space = (sum(tall[r0:r1 + 1]) - len(l)) * pitch; v = "b" if r1 < first and g.random() < 0.7 else valign; y0 = y[r0] + (0 if v == "t" else space / 2 if v == "m" else space); al = "c" if c1 > c0 and g.random() < 0.8 else align[c0]
        if r0 < first and head != "s": al = "c" if head == "c" else al
        for k, u in enumerate(l):
            w = wid(u); a, b = x[c0], x[c1 + 1] - gap[c1]; p = a if al == "l" else b - w if al in "rd" else (a + b - w) / 2
            if al == "d" and u and u[-1][-1:] not in ")%": p -= cw * 0.6
            if al == "l" and c0 == 0: p += min(indent.get(r0, 0), max(0, b - a - w)) + (g.choice([0, 0, 0.8 * h]) if k else 0)
            for j, s in enumerate(u):
                q = p
                if dollar and j == 0 and s in "$€£" and c0 == c1 and len(u) > 1: q = a
                new.append([q, y0 + k * pitch, q + width(s, cw), y0 + k * pitch + h, s, r0, c0, c1, n]); p += width(s, cw) + sp
    return new, nr, nc, None


def damage(W, g, hard):
    """Skew, waves, other boxes, joined and split words, misread letters, lost words and specks."""
    if not W: return W
    hh = sorted(w[3] - w[1] for w in W)[len(W) // 2] or 10.0; X0, X1 = min(w[0] for w in W), max(w[2] for w in W); Y1 = max(w[3] for w in W); X = max(1, X1 - X0)
    sx, sy = g.uniform(0.75, 1.3), g.uniform(0.85, 1.25); skew = math.tan(math.radians(g.gauss(0, 0.45))) if hard and g.random() < 0.6 else 0; bend = g.gauss(0, 0.35) * hh if hard and g.random() < 0.4 else 0; shear = g.gauss(0, 0.004) if hard else 0; ph = g.random() * 6; tb, bb = (g.uniform(-0.12, 0.3), g.uniform(-0.12, 0.3)) if g.random() < 0.7 else (0, 0); jit = hh * (g.uniform(0, 0.09) if hard else 0.01)
    out = []
    for a, b, c, e, t, r, c0, c1, n in W:
        m = (a + c) / 2 - X0; dy = skew * m + bend * math.sin(3.1 * m / X + ph); dx = shear * (b - Y1 / 2); k = e - b
        out.append([(a + dx) * sx + g.gauss(0, jit), (b + dy + tb * k) * sy + g.gauss(0, jit), (c + dx) * sx + g.gauss(0, jit), (e + dy - bb * k) * sy + g.gauss(0, jit), t, r, c0, c1, n])
    out = [w for w in out if w[2] > w[0] and w[3] > w[1]]
    # OCR gives pieces of lines, not words: join words of a cell that stand side by side
    join = g.choice([0, 0, 0.3, 1.0]) if hard else g.choice([0, 0, 0, 0.5]); new = []; out.sort(key=lambda w: (w[8], round((w[1] + w[3]) / (hh * sy)), w[0]))
    for w in out:
        p = new[-1] if new else None
        if p and p[8] == w[8] and abs(p[1] - w[1]) < 0.4 * hh and -0.2 * hh < w[0] - p[2] < 0.9 * hh and g.random() < join: p[2] = max(p[2], w[2]); p[1] = min(p[1], w[1]); p[3] = max(p[3], w[3]); p[4] += " " + w[4]
        else: new.append(list(w))
    out = []
    lose, split, noise, swap = (g.uniform(0, 0.05), g.uniform(0, 0.05), g.choice([0, 0, 0.03, 0.1]), 0) if hard else (0, 0.01, 0, 0)
    mode = g.random()  # other languages: the letters say nothing, the shape stays
    for w in new:
        if g.random() < lose: continue
        t = w[4]
        if mode < 0.15 and not any(c.isdigit() for c in t) and len(t) > 1: t = "".join(g.choice(SYL) for _ in range(max(1, len(t) // 3)))[:max(2, len(t))]; t = t.capitalize() if w[4][:1].isupper() else t
        elif mode < 0.22: t = t.upper() if mode < 0.19 else t.lower()
        if noise: t = "".join(g.choice(LOOK[c]) if c in LOOK and g.random() < noise else c for c in t if g.random() > noise / 6) or t
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", t) and g.random() < 0.1: t = t.replace(",", g.choice([".", " ", ""]))
        w = w[:4] + [t] + w[5:]
        if len(t) > 3 and g.random() < split: k = g.randint(1, len(t) - 1); x = w[0] + (w[2] - w[0]) * k / len(t); out += [[w[0], w[1], x - 0.03 * hh, w[3], t[:k]] + w[5:], [x + 0.03 * hh, w[1], w[2], w[3], t[k:]] + w[5:]]
        else: out.append(w)
    if hard and g.random() < 0.3 and out:
        for _ in range(g.randint(1, 4)): q = g.choice(out); x, y = X0 * sx + g.random() * X * sx, g.random() * Y1 * sy; s = hh * g.uniform(0.15, 0.7); out.append([x, y, x + s, y + s, g.choice(".-|'!I~"), None, None, None, -1])
    return out


def sample(T, g):
    """One augmented table: words with their places, or None."""
    k = g.random()
    if k < 0.06: W = [list(w) for w in T[0]]
    elif k < 0.40: W = damage([list(w) for w in T[0]], g, g.random() < 0.7)
    else:
        S = typeset(T, g)
        if not S: return None
        W = damage(S[0], g, g.random() < 0.6)
    g.shuffle(W); return W
