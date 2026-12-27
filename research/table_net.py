"""Small table-structure model (docs/PLAN-2.md, section 12). It copies no text and draws no cells: for the words of one table it says where the
column borders are and which text line begins a new row. Tokens are the words, 192 places across the table, and the text lines.
Every training sample is made afresh by research/table_aug.py; training goes on from out/last.pt after a stop.

    python research/table_net.py --data fintab.jsonl.gz pubtab.jsonl.gz --out research/full/table_v1 [--steps 200000]
"""
import argparse, collections, gzip, json, math, os, random, re, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ste_layers import STEBinaryLinear, sign_ste

BINS, MAXW, MAXL, FEAT = 192, 512, 96, 24


def lines_of(W):
    """Text lines: words whose middles are at one height."""
    o = sorted(range(len(W)), key=lambda i: (W[i][1] + W[i][3]) / 2); L = []
    for i in o:
        c = (W[i][1] + W[i][3]) / 2; h = W[i][3] - W[i][1]
        if L and abs(c - L[-1][1]) < 0.45 * max(4.0, min(h, L[-1][2])): L[-1][0].append(i); n = len(L[-1][0]); L[-1][1] += (c - L[-1][1]) / n
        else: L.append([[i], c, h])
    return [sorted(x[0], key=lambda i: W[i][0]) for x in L]


def text_features(t):
    n = max(1, len(t)); d = sum(c.isdigit() for c in t); a = sum(c.isalpha() for c in t)
    return [d / n, a / n, float(t[:1].isupper()), float(t[:1].islower()), float(t in ("$", "€", "£", "¥")), float("%" in t), float(t[:1] == "("), float(t[-1:] in ":"), float(t[-1:] == ","), float(t in ("—", "-", "–", "--")), float(bool(re.fullmatch(r"(19|20)\d\d", t))), min(n, 20) / 20]


def features(W, rules=()):
    """W: words [x0, y0, x1, y1, text]; rules: ruling lines [x0, y0, x1, y1]. Returns token features and kinds, or None when the table is too large."""
    if not 4 <= len(W) <= MAXW: return None
    x0, x1 = min(w[0] for w in W), max(w[2] for w in W); y0, y1 = min(w[1] for w in W), max(w[3] for w in W); X = max(1.0, x1 - x0)
    h = float(np.median([w[3] - w[1] for w in W])) or 1.0; L = lines_of(W)
    if len(L) > MAXL: return None
    line = {i: n for n, l in enumerate(L) for i in l}; cy = [np.mean([(W[i][1] + W[i][3]) / 2 for i in l]) for l in L]
    fw = []; hw = []; Hr = [(q[0], q[2], (q[1] + q[3]) / 2) for q in rules if q[2] - q[0] >= q[3] - q[1]]; Vr = [(q[1], q[3], (q[0] + q[2]) / 2) for q in rules if q[2] - q[0] < q[3] - q[1]]
    up = lambda n: cy[n - 1] if n else cy[0] - 2.5 * h
    level = lambda a, b: [q for q in Hr if a < q[2] < b]; share = lambda q: min(1.0, sum(max(0.0, min(z, x1) - max(a, x0)) for a, z, _ in q) / X); above = [level(up(n), cy[n]) for n in range(len(L))] + [level(cy[-1], cy[-1] + 2.5 * h)]
    at = lambda q, c: float(any(a < c < z for a, z, _ in q)); post = lambda a, b, y: float(any(a < v < b and q < y < z for q, z, v in Vr))
    for i, w in enumerate(W):
        l = L[line[i]]; k = l.index(i); left = (w[0] - W[l[k - 1]][2]) / h if k else 9.0; right = (W[l[k + 1]][0] - w[2]) / h if k + 1 < len(l) else 9.0
        fw.append([(w[0] - x0) / X, (w[2] - x0) / X, line[i] / MAXL, min(4, (w[3] - w[1]) / h) / 2, max(-1, min(9, left)) / 9, max(-1, min(9, right)) / 9, float(k == 0), X / h / 100] + text_features(w[4]) + [at(above[line[i]], (w[0] + w[2]) / 2), at(above[line[i] + 1], (w[0] + w[2]) / 2), post(W[l[k - 1]][2] - 1 if k else w[0] - 2 * h, w[0] + 1, (w[1] + w[3]) / 2), post(w[2] - 1, W[l[k + 1]][0] + 1 if k + 1 < len(l) else w[2] + 2 * h, (w[1] + w[3]) / 2)]); hw.append(hash_word(w[4]))
    e = np.linspace(x0, x1, BINS + 1); a = np.asarray([[w[0], w[2]] for w in W]); c = (e[:-1] + e[1:]) / 2; over = (a[:, :1] < c) & (a[:, 1:] > c); fb = np.zeros((BINS, FEAT), np.float32); n = over.sum(0)
    fb[:, 0] = (np.arange(BINS) + 0.5) / BINS; fb[:, 1] = n / len(W); fb[:, 2] = np.minimum(1.0, n / len(L)); fb[:, 3] = n == 0; fb[:, 4] = X / h / 100; fb[:, 6] = len(Vr) > 0; step = e[1] - e[0]
    for q, z, v in Vr: fb[(v >= e[:-1] - 0.5 * step) & (v <= e[1:] + 0.5 * step), 5] += max(0.0, min(z, y1) - max(q, y0)) / max(1.0, y1 - y0)
    fb[:, 5] = np.minimum(1.0, fb[:, 5])
    fl = []
    for n, l in enumerate(L):
        g = (cy[n] - cy[n - 1]) / h if n else 9.0; g2 = (cy[n + 1] - cy[n]) / h if n + 1 < len(L) else 9.0; t = [W[i][4] for i in l]
        fl.append([n / MAXL, min(9, g) / 9, min(9, g2) / 9, (W[l[0]][0] - x0) / X, (W[l[-1]][2] - x0) / X, len(l) / 30, np.mean([any(c.isdigit() for c in q) for q in t]), len(L) / MAXL] + text_features(t[0]) + [share(above[n]), share(above[n + 1]), min(1.0, len(above[n]) / 8), float(len(Hr) > 0)])
    return dict(word=np.asarray(fw, np.float32), id=np.asarray(hw, np.int64), row=np.asarray([line[i] for i in range(len(W))], np.int64), bin=fb, line=np.asarray(fl, np.float32), lines=L, x0=x0, x1=x1)


def hash_word(t):
    t = re.sub(r"\d", "0", t.lower())[:12]; v = 5381
    for c in t: v = (v * 33 + ord(c)) & 0xFFFFFFFF
    return v % 2048


def eight_bits(x):
    """Values of a token on 255 even steps between its smallest and its largest one, as w1a8 in src/core/kernels.h takes them."""
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True); step = ((hi - lo) / 255).clamp(min=1e-8)
    return x + (((x - lo) / step).round() * step + lo - x).detach()


BAYES = False  # --rule bayes: the stored value is the natural parameter of a Bernoulli posterior


def one_bit(w, training):
    """The 1-bit weights: signs with a straight-through gradient, or (BayesBiNN 2.0) a sample of the posterior while training and its mode afterwards."""
    if not (BAYES and training): return sign_ste(w)
    u = torch.rand_like(w).clamp_(1e-6, 1 - 1e-6); soft = torch.tanh(w + 0.5 * torch.log(u / (1 - u))); return torch.where(soft >= 0, 1.0, -1.0).to(w.dtype) + (soft - soft.detach())


class BitLinear(STEBinaryLinear):
    """1-bit weights, 8-bit activations."""
    def forward(s, x): return F.linear(eight_bits(x), one_bit(s.weight, s.training) * s.alpha[:, None], s.bias)


class BitBlock(nn.Module):
    def __init__(s, d, heads):
        super().__init__(); s.h = heads; s.n1, s.n2, s.n3, s.n4 = (nn.LayerNorm(d) for _ in range(4)); s.qkv, s.out = BitLinear(d, 3 * d, True), BitLinear(d, d, True); s.up, s.down = BitLinear(d, 3 * d, True), BitLinear(3 * d, d, True)

    def forward(s, x, mask):
        B, T, d = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask[:, None, None]).transpose(1, 2).reshape(B, T, d); x = x + s.n2(s.out(y))
        return x + s.n4(s.down(F.relu(s.up(s.n3(x)))))


class BitEncoder(nn.Module):
    def __init__(s, d, layers, heads): super().__init__(); s.b = nn.ModuleList(BitBlock(d, heads) for _ in range(layers))

    def forward(s, x, src_key_padding_mask):
        for b in s.b: x = b(x, src_key_padding_mask)
        return x


class BitEmbedding(nn.Module):
    def __init__(s, n, d): super().__init__(); s.weight = nn.Parameter(torch.empty(n, d).uniform_(-1, 1)); s.weight._ste = True; s.alpha = nn.Parameter(torch.full((d,), 0.05))

    def forward(s, i): return F.embedding(i, one_bit(s.weight, s.training)) * s.alpha


class Net(nn.Module):
    """w1a8: all large layers and the word table have 1-bit weights and 8-bit activations; the small layers for the 20 features and the answers do not."""
    def __init__(s, d=128, layers=4, heads=4, w1a8=False):
        super().__init__(); s.word, s.bin, s.line = nn.Linear(FEAT, d), nn.Linear(FEAT, d), nn.Linear(FEAT, d); s.emb = nn.Embedding(2048, d); s.pos = nn.Embedding(MAXL, d); s.kind = nn.Embedding(3, d); nn.init.normal_(s.emb.weight, std=0.02); nn.init.normal_(s.pos.weight, std=0.02); nn.init.normal_(s.kind.weight, std=0.02)
        s.freq = nn.Parameter(2 ** torch.arange(6).float() * math.pi, requires_grad=False); s.xs = nn.Linear(12, d)
        l = nn.TransformerEncoderLayer(d, heads, 3 * d, 0.05, "gelu", batch_first=True, norm_first=True); s.enc = nn.TransformerEncoder(l, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d); s.col, s.new = nn.Linear(d, 1), nn.Linear(d, 1)
        if w1a8: s.enc, s.emb = BitEncoder(d, layers, heads), BitEmbedding(2048, d)
        s.ask, s.at, s.up, s.top = nn.Linear(d, 96), nn.Linear(d, 48), nn.Linear(d, 48), nn.Linear(d, 48)  # every word points at the place of its first and last column and at the first line of its row

    def wave(s, x): a = x[..., None] * s.freq; return s.xs(torch.cat([a.sin(), a.cos()], -1))

    def forward(s, b):
        w = s.word(b["word"]) + s.emb(b["id"]) + s.pos(b["row"]) + s.wave((b["word"][..., 0] + b["word"][..., 1]) / 2) + s.kind.weight[0]
        c = s.bin(b["bin"]) + s.wave(b["bin"][..., 0]) + s.kind.weight[1]; l = s.line(b["line"]) + s.pos.weight[:b["line"].shape[1]] + s.wave(b["line"][..., 3]) + s.kind.weight[2]
        B = len(c); mask = torch.cat([b["wmask"], torch.zeros(B, BINS, dtype=torch.bool, device=c.device), b["lmask"]], 1)
        z = s.norm(s.enc(torch.cat([w, c, l], 1), src_key_padding_mask=mask)); n = w.shape[1]
        w, c, l = z[:, :n], z[:, n:n + BINS], z[:, n + BINS:]; q = s.ask(w); k = s.at(c).transpose(1, 2) / 7
        up = (s.up(w) @ s.top(l).transpose(1, 2) / 7).float().masked_fill(b["lmask"][:, None], -1e4)
        return s.col(c)[..., 0], s.new(l)[..., 0], q[..., :48] @ k, q[..., 48:] @ k, up


def batch(I, dev):
    n = max(len(i[0]["word"]) for i in I); m = max(len(i[0]["line"]) for i in I); B = len(I)
    b = dict(word=np.zeros((B, n, FEAT), np.float32), id=np.zeros((B, n), np.int64), row=np.zeros((B, n), np.int64), bin=np.stack([i[0]["bin"] for i in I]), line=np.zeros((B, m, FEAT), np.float32), wmask=np.ones((B, n), bool), lmask=np.ones((B, m), bool)); col = np.stack([i[1][0] for i in I]) if I[0][1] else None; new = np.full((B, m), -1, np.float32); word = np.full((B, n, 3), -1, np.int64)
    for k, (f, t) in enumerate(I):
        a, c = len(f["word"]), len(f["line"]); b["word"][k, :a] = f["word"]; b["id"][k, :a] = f["id"]; b["row"][k, :a] = f["row"]; b["line"][k, :c] = f["line"]; b["wmask"][k, :a] = False; b["lmask"][k, :c] = False
        if t: new[k, :c] = t[1]; word[k, :a] = t[2]
    b = {k: torch.as_tensor(v, device=dev) for k, v in b.items()}
    return b, (torch.as_tensor(col, device=dev) if col is not None else None), torch.as_tensor(new, device=dev), torch.as_tensor(word, device=dev)


def borders(W, f, pc):
    """Column borders: the emptiest place of every run of places that were called a gap."""
    X = f["x1"] - f["x0"]; cuts = []; b = 0; xs = np.asarray([[w[0], w[2]] for w in W])
    while b < BINS:
        if pc[b] < 0.5: b += 1; continue
        e = b
        while e < BINS and pc[e] >= 0.5: e += 1
        x = np.linspace(f["x0"] + b / BINS * X, f["x0"] + e / BINS * X, 4 * (e - b) + 1); over = ((xs[:, :1] < x) & (xs[:, 1:] > x)).sum(0); far = np.minimum(abs(xs[:, :1] - x), abs(xs[:, 1:] - x)).min(0)
        cuts.append(float(x[np.lexsort((-far, over))[0]])); b = e
    return [c for c in cuts if (xs.mean(1) < c).any() and (xs.mean(1) > c).any()]


def grid(W, f, pc, pn, left, right, up):
    """The table as rows of cell texts, and its spans as (row, first column, last column). left, right, up: for every word the shares of the places and lines."""
    X = f["x1"] - f["x0"]; cuts = borders(W, f, pc); n = len(cuts) + 1; col = np.searchsorted(cuts, f["x0"] + (np.arange(BINS) + 0.5) / BINS * X); L = f["lines"]
    start = [i for i in range(len(L)) if i == 0 or pn[i] >= 0.5]; S = lambda q: np.stack([q[:, col == c].sum(1) for c in range(n)], 1)
    a, z, r = S(left).argmax(1), S(right).argmax(1), up[:, start].argmax(1); G = [["" for _ in range(n)] for _ in start]; spans = set()
    for l in L:
        for i in l: G[r[i]][a[i]] += (" " if G[r[i]][a[i]] else "") + W[i][4]; spans |= {(int(r[i]), int(a[i]), int(z[i]))} if z[i] > a[i] else set()
    return G, spans


def placed_targets(W, f):
    """Targets for words that carry their place in the grid (research/table_aug.py). Columns or rows that lost all their words leave no trace."""
    real = [w for w in W if w[5] is not None]; lo, hi = {}, {}
    for w in real:
        if w[6] == w[7]: lo[w[6]] = min(lo.get(w[6], 1e9), w[0]); hi[w[6]] = max(hi.get(w[6], -1e9), w[2])
    C = sorted(lo); X = max(1.0, f["x1"] - f["x0"]); col = np.zeros(BINS, np.float32)
    if len(C) < 2: return None
    for k in range(len(C) - 1):
        a, b = max(hi[c] for c in C[:k + 1]), min(lo[c] for c in C[k + 1:])
        if b <= a:  # columns that overlap a little: the middle between the neighbours
            a2, b2 = hi[C[k]], lo[C[k + 1]]
            if lo[C[k]] >= b2: return None
            a, b = (a2, b2) if b2 > a2 else ((a2 + b2) / 2 - 0.5, (a2 + b2) / 2 + 0.5)
        i, j = (a - f["x0"]) / X * BINS, (b - f["x0"]) / X * BINS; i2, j2 = math.ceil(i - 0.25), math.floor(j + 0.25)
        if j2 <= i2: i2 = int((i + j) / 2); j2 = i2 + 1
        col[max(0, i2):min(BINS, j2)] = 1
    new = np.zeros(len(f["lines"]), np.float32); last = -1
    for n, l in enumerate(f["lines"]):
        v = [W[i][5] for i in l if W[i][5] is not None]
        if not v: new[n] = -1; continue
        r = max(set(v), key=v.count); new[n] = float(r > last); last = max(last, r)
    # for every word: middle of its first and last column, first line of its row; -1 where it cannot be said
    mid = {c: min(BINS - 1, max(0, int(((lo[c] + hi[c]) / 2 - f["x0"]) / X * BINS))) for c in C}; first = {}; word = np.full((len(W), 3), -1, np.int64)
    for n, l in enumerate(f["lines"]):
        if new[n] == 1: v = [W[i][5] for i in l if W[i][5] is not None]; first[max(set(v), key=v.count)] = n
    for i, w in enumerate(W):
        if w[5] is None: continue
        a, b = [c for c in C if c >= w[6]], [c for c in C if c <= w[7]]
        if a and b and a[0] <= b[-1]: word[i, :2] = mid[a[0]], mid[b[-1]]
        word[i, 2] = first.get(w[5], -1)
    return col, new, word


def example(T, g, plain=False):
    import table_aug as A
    for _ in range(6):
        W = [list(w) for w in T[0]] if plain else A.sample(T, g)
        f = W and features([w[:5] for w in W], A.draw_rules(W, g)); t = f and placed_targets(W, f)
        if t: return f, t
    return None


def _one(l):
    import zlib, table_aug as A
    d = json.loads(l); i = d["id"].split("_")[0]
    if i in _one.banned: return "banned"
    if d["objects"][-1] == ["split", "test"] or len(d["words"]) < 4: return None
    T = A.parse(d)
    if not T or not 4 <= len(T[0]) <= MAXW: return None
    known = len(d["words"]) <= MAXW and A.parse(d, False) is not None  # taken by the loader before 27 December 2026 as well
    return zlib.crc32(i.encode()) % 10 == 0, known, (len(T[0]), zlib.compress(json.dumps(T[:3] + (list(T[3].items()),), separators=(",", ":")).encode(), 1))


def read(paths, limit=0, jobs=4):
    """Packed tables, by part. Validation: a tenth of the companies or papers, none of whose tables is trained on; the test part and the
    papers with tables in the benchmark (ParseBench-2, complex_table_headers) are left out. val: tables without text around them, which are
    all that runs before 27 December 2026 knew, so that scores compare; new: the others."""
    import itertools, multiprocessing as mp
    _one.banned = set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "table_benchmark_papers.json")))); out = dict(train=[], val=[], new=[]); left = 0
    with mp.get_context("fork").Pool(jobs) as pool:
        for p in paths:
            n = 0
            with gzip.open(p, "rt") as z:
                for r in pool.imap(_one, itertools.islice(z, limit or None), 64):
                    if r == "banned": left += 1
                    elif r: out["train" if not r[0] else "val" if r[1] else "new"].append(r[2]); n += 1
            print(os.path.basename(p), n, "tables", flush=True)
    print(left, "tables of benchmark papers left out", flush=True); return out


def unpack(b):
    import zlib
    W, r, c, k = json.loads(zlib.decompress(b)); return W, r, c, {n: tuple(q) for n, q in k}


class Stream(torch.utils.data.IterableDataset):
    """Endless batches of fresh samples, tables of similar size together."""
    def __init__(s, D, bs, seed): s.D, s.bs, s.seed = sorted(D, key=lambda x: x[0]), bs, seed

    def __iter__(s):
        w = torch.utils.data.get_worker_info(); g = random.Random(f"{s.seed}-{w.id if w else 0}"); n = 16 * s.bs
        while True:
            k = g.randrange(-n, len(s.D)); I = []
            while len(I) < s.bs:
                e = example(unpack(s.D[min(len(s.D) - 1, max(0, k + g.randrange(n)))][1]), g)
                if e: I.append(e)
            yield batch(I, "cpu")


def check(net, V, dev):
    """Share of tables whose columns, rows, and words with their columns and rows are entirely right; last the share of right words."""
    net.eval(); ok = np.zeros(4); words = 0; runs = lambda q: (q[:, 1:] > q[:, :-1]).sum(1) + (q[:, 0] > 0)
    with torch.no_grad():
        for i in range(0, len(V), 24):
            b, col, new, word = batch(V[i:i + 24], dev); pc, pn, *pw = net(b); a, t = (pc > 0).int(), (col > 0.5).int()
            meets = ((a > 0) & (t > 0)).int(); c = (runs(a) == runs(t)) & (runs(meets) == runs(t)); r = (((pn > 0) == (new > 0.5)) | (new < 0)).all(1)
            seg = torch.cat([torch.zeros_like(t[:, :1]), ((t[:, 1:] > t[:, :-1]).int()).cumsum(1)], 1); known = word >= 0; w = torch.ones_like(word[..., 0], dtype=torch.bool)
            for k in range(3):
                g, y = pw[k].argmax(-1), word[..., k].clamp(min=0); w &= ((g == y) if k == 2 else seg.gather(1, g) == seg.gather(1, y)) | ~known[..., k]
            m = known.any(-1); ok += [c.sum().item(), r.sum().item(), (c & r & w.all(1)).sum().item(), (w & m).sum().item()]; words += m.sum().item()
    net.train(); return ok / np.asarray([len(V) or 1] * 3 + [words or 1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True, nargs="+"); ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=200000); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--lr", type=float, default=6e-4); ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--max", type=int, default=0); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--every", type=int, default=2000); ap.add_argument("--amp", action="store_true"); ap.add_argument("--w1a8", action="store_true"); ap.add_argument("--warm", default=""); ap.add_argument("--rule", default="ste", choices=["ste", "ivon", "bayes"], help="how 1-bit weights are learned: straight-through, IVON-sign, BayesBiNN 2.0 (the last two need bayesbinn2.0)"); a = ap.parse_args()
    global BAYES; BAYES = a.rule == "bayes"; torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); D = read(a.data, a.max); g = random.Random(7); pick = g.sample(D["val"], min(480, len(D["val"])))
    clean = [e for e in (example(unpack(x[1]), g, True) for x in pick) if e]; hard = [e for e in (example(unpack(x[1]), g) for x in pick) if e]
    g2 = random.Random(8); more = [e for e in (example(unpack(x[1]), g2) for x in g2.sample(D["new"], min(480, len(D["new"])))) if e]
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = Net(a.d, a.layers, w1a8=a.w1a8).to(dev); ema = Net(a.d, a.layers, w1a8=a.w1a8).to(dev); ema.load_state_dict(net.state_dict()); bits = [p for p in net.parameters() if getattr(p, "_ste", False)]; rest = [p for p in net.parameters() if not getattr(p, "_ste", False)]
    opt = torch.optim.AdamW([dict(params=rest, weight_decay=0.02)] + ([dict(params=bits, weight_decay=0.0)] if bits else []), a.lr); ivon, wide = None, 8.0 if BAYES else 1.0
    if BAYES: [p.data.mul_(0.5) for p in bits + [p for p in ema.parameters() if getattr(p, "_ste", False)]]; opt.param_groups[1]["times"] = 8.0
    if a.rule == "ivon":
        sys.path.insert(0, os.path.expanduser("~/Projects/bayesbinn2.0")); from bayesbinn2.ivon import IVONSign
        opt = torch.optim.AdamW(rest, a.lr, weight_decay=0.02); ivon = IVONSign([dict(params=bits, ivon=True, lr=a.lr, weight_decay=1e-6, ess=1e11, hess_init=1e-8, estimator="vadam")])  # the best setting of its sweep
    first, best = 1, 0; scale = torch.amp.GradScaler(dev, enabled=a.amp, init_scale=1024.0)
    if a.warm:  # weights of an earlier model; new features begin at zero
        z = torch.load(a.warm, map_location=dev)["net"]
        for m in (net, ema):
            for k, v in m.state_dict().items(): v.zero_() if k in ("word.weight", "bin.weight", "line.weight") else None; q = z[k]; v[tuple(slice(0, n) for n in q.shape)].copy_(q)
    if os.path.exists(a.out + "/last.pt"): z = torch.load(a.out + "/last.pt", map_location=dev); net.load_state_dict(z["raw"]); ema.load_state_dict(z["net"]); opt.load_state_dict(z["opt"]); first, best = z["step"] + 1, z["best"] if z.get("nval") == len(D["val"]) else 0  # other data, other validation tables
    print(f"{len(D['train'])} train, {len(D['val'])} validation tables, {sum(p.numel() for p in net.parameters())} weights, {sum(p.numel() for p in bits)} of them 1-bit, from step {first}, {time.time() - t0:.0f} s", flush=True)
    it = iter(torch.utils.data.DataLoader(Stream(D["train"], a.bs, first), batch_size=None, num_workers=a.workers, prefetch_factor=6 if a.workers else None, pin_memory=dev == "cuda")); t0 = time.time(); total = recent = 0.0
    for step in range(first, a.steps + 1):
        for q in opt.param_groups + (ivon.param_groups if ivon else []): q["lr"] = q.get("times", 1.0) * a.lr * min(1, step / 1000) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        b, col, new, word = next(it); b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}; col, new, word = col.to(dev), new.to(dev), word.to(dev); m = new >= 0
        if ivon: ivon.sample()
        with torch.autocast(dev, dtype=torch.float16, enabled=a.amp): pc, pn, *pw = net(b)
        loss = F.binary_cross_entropy_with_logits(pc.float(), col) + F.binary_cross_entropy_with_logits(pn.float()[m], new[m]) + 0.3 * sum(F.cross_entropy(q.float().flatten(0, 1), word[..., k].flatten(), ignore_index=-1) for k, q in enumerate(pw))
        net.zero_grad(set_to_none=True); scale.scale(loss).backward(); scale.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); scale.step(opt); scale.update(); ivon and ivon.step(); [p.data.clamp_(-wide, wide) for p in bits]; total += loss.detach(); recent += loss.detach()
        with torch.no_grad():
            k = min(0.9995, step / (step + 100))
            for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 1 - k) if p.is_floating_point() else None
        if step % 100 == 0: v = (time.time() - t0) / (step - first + 1); print(f"{time.strftime('%H:%M:%S')}  {step:,} of {a.steps:,} ({100 * step / a.steps:.1f} %)  loss {float(recent) / min(100, step - first + 1):.4f}  {v:.2f} s/step  {(a.steps - step) * v / 3600:.1f} h left", flush=True); recent = 0.0
        if step % a.every == 0 or step == a.steps:
            c, h = check(ema, clean, dev), check(ema, hard, dev); v = float(c[2] + h[2]) / 2
            print(f"step {step} loss {float(total) / a.every:.4f} | as printed: columns {c[0]:.3f} rows {c[1]:.3f} all {c[2]:.3f} words {c[3]:.4f} | augmented: columns {h[0]:.3f} rows {h[1]:.3f} all {h[2]:.3f} words {h[3]:.4f} | {(time.time() - t0) / (step - first + 1):.3f} s/step", flush=True); total = 0.0
            if more: m = check(ema, more, dev); print(f"step {step} tables with text around them, augmented: columns {m[0]:.3f} rows {m[1]:.3f} all {m[2]:.3f} words {m[3]:.4f}", flush=True)
            z = dict(net=ema.state_dict(), d=a.d, layers=a.layers, w1a8=a.w1a8, rule=a.rule, step=step, both=v)
            if v >= best: best = v; torch.save(z, a.out + "/best.pt")
            torch.save(dict(z, raw=net.state_dict(), opt=opt.state_dict(), best=best, nval=len(D["val"])), a.out + "/last.tmp"); os.replace(a.out + "/last.tmp", a.out + "/last.pt")


if __name__ == "__main__": main()
