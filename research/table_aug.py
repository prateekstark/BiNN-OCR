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


def parse(d, inside=True):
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
    if inside and o["table"]: t = o["table"][0]; words = [w for w in words if t[0] - 1 <= (w[0] + w[2]) / 2 <= t[2] + 1 and t[1] - 1 <= (w[1] + w[3]) / 2 <= t[3] + 1]  # captions and text around the table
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
    if 3 <= nc <= 9 and g.random() < 0.12:  # very wide tables: the columns after the labels again and again
        k = nc - 1; rep = g.randint(2, max(2, min(5, 420 // max(1, sum(len(q[5]) for q in L))))); L = [q for q in L if q[3] == 0 and q[4] == 0] + [[q[0] + 100000 * z, q[1], q[2], q[3] + k * z, q[4] + k * z, q[5]] for q in L if q[3] > 0 for z in range(rep)] + [q[:4] + [q[4] + k * (rep - 1), q[5]] for q in L if q[3] == 0 and q[4] == nc - 1 and nc > 1]; nc = 1 + k * rep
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


def draw_rules(W, g):
    """Ruling lines that suit the grid of the words: none, a few below the heading and at the ends, every row, a full grid, underlined
    headings and totals. Some are missing, some mean nothing. Lines are [x0, y0, x1, y1]."""
    real = [w for w in W if w[5] is not None]; k = g.random()
    if k < 0.28 or len(real) < 4: return []
    rows, cols = {}, {}
    for w in real:
        a = rows.setdefault(w[5], [1e9, -1e9]); a[0], a[1] = min(a[0], w[1]), max(a[1], w[3])
        if w[6] == w[7]: b = cols.setdefault(w[6], [1e9, -1e9]); b[0], b[1] = min(b[0], w[0]), max(b[1], w[2])
    R, C = sorted(rows), sorted(cols); h = sorted(w[3] - w[1] for w in real)[len(real) // 2]; x0, x1 = min(w[0] for w in real) - g.uniform(0, 0.6) * h, max(w[2] for w in real) + g.uniform(0, 0.6) * h
    ys = [rows[R[0]][0] - g.uniform(0.1, 0.6) * h]
    for a, b in zip(R, R[1:]): u, v = max(rows[r][1] for r in R if r <= a), min(rows[r][0] for r in R if r >= b); ys.append((u + v) / 2 if v > u - 0.35 * h else None)
    ys.append(max(q[1] for q in rows.values()) + g.uniform(0.1, 0.6) * h); xs = [x0]
    for a, b in zip(C, C[1:]): u, v = max(cols[c][1] for c in C if c <= a), min(cols[c][0] for c in C if c >= b); xs.append((u + v) / 2 if v > u - 0.2 * h else None)
    xs.append(x1); head = min(len(R) - 1, g.choice([1, 1, 1, 2, 2, 3])); H, V = set(), False
    if k < 0.62: H = {0, head, len(R)} if g.random() < 0.8 else {head}; H |= {i for i in range(head, len(R)) if g.random() < g.choice([0, 0, 0.1, 0.25])}
    elif k < 0.76: H = set(range(len(R) + 1))
    elif k < 0.95: H = set(range(len(R) + 1)) if g.random() < 0.7 else {0, head, len(R)}; V = True
    else: V = True
    out = [[x0, ys[i], x1, ys[i]] for i in H if ys[i] is not None and g.random() > 0.04]; pieces = g.random() < 0.3
    if pieces and len([x for x in xs if x is not None]) > 2:  # drawn cell by cell
        X = [x for x in xs if x is not None]; out = [[a, y, b, y] for _, y, _, _ in out for a, b in zip(X, X[1:]) if g.random() > 0.03]
    if V:
        spans = [(min(q[6] for q in z), max(q[7] for q in z), min(q[1] for q in z), max(q[3] for q in z)) for z in _cells(real).values() if z[0][6] != z[0][7]]
        for i in range(0 if g.random() < 0.7 else 1, len(xs) - (0 if g.random() < 0.7 else 1)):
            if xs[i] is None or g.random() < 0.04: continue
            y = ys[0]
            for c0, c1, a, b in sorted(spans, key=lambda q: q[2]):  # not through a cell over several columns
                if 0 < i < len(C) and c0 <= C[i - 1] and c1 >= C[i]:
                    if a - 0.2 * h > y + h: out.append([xs[i], y, xs[i], a - 0.2 * h])
                    y = max(y, b + 0.2 * h)
            if ys[-1] > y + h: out.append([xs[i], y, xs[i], ys[-1]])
    if not V and g.random() < 0.55:  # headings over several columns are underlined as far as they reach
        for z in _cells(real).values():
            c0, c1 = z[0][6], z[0][7]
            if c0 == c1 or c0 not in cols or c1 not in cols or c1 - c0 + 1 >= len(C): continue
            y = max(q[3] for q in z) + g.uniform(0.05, 0.3) * h; out.append([cols[c0][0], y, cols[c1][1], y])
    if g.random() < 0.2:  # sums
        for z in _cells(real).values():
            if z[0][6] == z[0][7] and z[0][6] != C[0] and any(c.isdigit() for q in z for c in q[4]) and g.random() < 0.12:
                y = (max(q[3] for q in z) + 0.1 * h) if g.random() < 0.6 else min(q[1] for q in z) - 0.1 * h; c = cols.get(z[0][6]); out.append([c[0], y, c[1], y])
    if g.random() < 0.06: q = g.choice(real); out.append([q[0], q[3], q[0] + g.uniform(1, 12) * h, q[3]])
    j = 0.08 * h; return [[a + g.gauss(0, j), b + e, c + g.gauss(0, j), d + e] if b == d else [a + e, b + g.gauss(0, j), c + e, d + g.gauss(0, j)] for a, b, c, d in out for e in [g.gauss(0, j)]]


def _cells(W):
    out = collections.defaultdict(list)
    for w in W: out[w[8]].append(w)
    return out
