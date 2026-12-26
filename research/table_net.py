"""Small table-structure model (docs/PLAN-2.md, section 12). It copies no text and draws no cells: for the words of one table it says where the
column borders are and which text line begins a new row. Tokens are the words, 128 places across the table, and the text lines.
Every training sample is made afresh by research/table_aug.py; training goes on from out/last.pt after a stop.

    python research/table_net.py --data fintab.jsonl.gz pubtab.jsonl.gz --out research/full/table_v1 [--steps 200000]
"""
import argparse, collections, gzip, json, math, os, random, re, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

BINS, MAXW, MAXL = 128, 384, 96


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


def features(W):
    """W: words [x0, y0, x1, y1, text]. Returns token features and kinds, or None when the table is too large."""
    if not 4 <= len(W) <= MAXW: return None
    x0, x1 = min(w[0] for w in W), max(w[2] for w in W); y0, y1 = min(w[1] for w in W), max(w[3] for w in W); X = max(1.0, x1 - x0)
    h = float(np.median([w[3] - w[1] for w in W])) or 1.0; L = lines_of(W)
    if len(L) > MAXL: return None
    line = {i: n for n, l in enumerate(L) for i in l}; cy = [np.mean([(W[i][1] + W[i][3]) / 2 for i in l]) for l in L]
    fw = []; hw = []
    for i, w in enumerate(W):
        l = L[line[i]]; k = l.index(i); left = (w[0] - W[l[k - 1]][2]) / h if k else 9.0; right = (W[l[k + 1]][0] - w[2]) / h if k + 1 < len(l) else 9.0
        fw.append([(w[0] - x0) / X, (w[2] - x0) / X, line[i] / MAXL, min(4, (w[3] - w[1]) / h) / 2, max(-1, min(9, left)) / 9, max(-1, min(9, right)) / 9, float(k == 0), X / h / 100] + text_features(w[4])); hw.append(hash_word(w[4]))
    fb = []; e = np.linspace(x0, x1, BINS + 1); a = np.asarray([[w[0], w[2]] for w in W])
    for b in range(BINS):
        c = (e[b] + e[b + 1]) / 2; over = (a[:, 0] < c) & (a[:, 1] > c); fb.append([(b + 0.5) / BINS, over.mean(), min(1.0, over.sum() / len(L)), float(not over.any()), X / h / 100] + [0.0] * 15)
    fl = []
    for n, l in enumerate(L):
        g = (cy[n] - cy[n - 1]) / h if n else 9.0; g2 = (cy[n + 1] - cy[n]) / h if n + 1 < len(L) else 9.0; t = [W[i][4] for i in l]
        fl.append([n / MAXL, min(9, g) / 9, min(9, g2) / 9, (W[l[0]][0] - x0) / X, (W[l[-1]][2] - x0) / X, len(l) / 30, np.mean([any(c.isdigit() for c in q) for q in t]), len(L) / MAXL] + text_features(t[0]))
    return dict(word=np.asarray(fw, np.float32), id=np.asarray(hw, np.int64), row=np.asarray([line[i] for i in range(len(W))], np.int64), bin=np.asarray(fb, np.float32), line=np.asarray(fl, np.float32), lines=L, x0=x0, x1=x1)


def hash_word(t):
    t = re.sub(r"\d", "0", t.lower())[:12]; v = 5381
    for c in t: v = (v * 33 + ord(c)) & 0xFFFFFFFF
    return v % 2048


class Net(nn.Module):
    def __init__(s, d=128, layers=4, heads=4):
        super().__init__(); s.word, s.bin, s.line = nn.Linear(20, d), nn.Linear(20, d), nn.Linear(20, d); s.emb = nn.Embedding(2048, d); s.pos = nn.Embedding(MAXL, d); s.kind = nn.Embedding(3, d); nn.init.normal_(s.emb.weight, std=0.02); nn.init.normal_(s.pos.weight, std=0.02); nn.init.normal_(s.kind.weight, std=0.02)
        s.freq = nn.Parameter(2 ** torch.arange(6).float() * math.pi, requires_grad=False); s.xs = nn.Linear(12, d)
        l = nn.TransformerEncoderLayer(d, heads, 3 * d, 0.05, "gelu", batch_first=True, norm_first=True); s.enc = nn.TransformerEncoder(l, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d); s.col, s.new = nn.Linear(d, 1), nn.Linear(d, 1)

    def wave(s, x): a = x[..., None] * s.freq; return s.xs(torch.cat([a.sin(), a.cos()], -1))

    def forward(s, b):
        w = s.word(b["word"]) + s.emb(b["id"]) + s.pos(b["row"]) + s.wave((b["word"][..., 0] + b["word"][..., 1]) / 2) + s.kind.weight[0]
        c = s.bin(b["bin"]) + s.wave(b["bin"][..., 0]) + s.kind.weight[1]; l = s.line(b["line"]) + s.pos.weight[:b["line"].shape[1]] + s.wave(b["line"][..., 3]) + s.kind.weight[2]
        B = len(c); mask = torch.cat([b["wmask"], torch.zeros(B, BINS, dtype=torch.bool, device=c.device), b["lmask"]], 1)
        z = s.norm(s.enc(torch.cat([w, c, l], 1), src_key_padding_mask=mask)); n = w.shape[1]
        return s.col(z[:, n:n + BINS])[..., 0], s.new(z[:, n + BINS:])[..., 0]


def batch(I, dev):
    n = max(len(i[0]["word"]) for i in I); m = max(len(i[0]["line"]) for i in I); B = len(I)
    b = dict(word=np.zeros((B, n, 20), np.float32), id=np.zeros((B, n), np.int64), row=np.zeros((B, n), np.int64), bin=np.stack([i[0]["bin"] for i in I]), line=np.zeros((B, m, 20), np.float32), wmask=np.ones((B, n), bool), lmask=np.ones((B, m), bool)); col = np.stack([i[1][0] for i in I]) if I[0][1] else None; new = np.full((B, m), -1, np.float32)
    for k, (f, t) in enumerate(I):
        a, c = len(f["word"]), len(f["line"]); b["word"][k, :a] = f["word"]; b["id"][k, :a] = f["id"]; b["row"][k, :a] = f["row"]; b["line"][k, :c] = f["line"]; b["wmask"][k, :a] = False; b["lmask"][k, :c] = False
        if t: new[k, :c] = t[1]
    b = {k: torch.as_tensor(v, device=dev) for k, v in b.items()}
    return b, (torch.as_tensor(col, device=dev) if col is not None else None), torch.as_tensor(new, device=dev)


def grid(W, f, pc, pn):
    """The table as rows of cell texts, from the two answers."""
    X = f["x1"] - f["x0"]; cuts = []; b = 0
    while b < BINS:
        if pc[b] < 0.5: b += 1; continue
        e = b
        while e < BINS and pc[e] >= 0.5: e += 1
        a, z = f["x0"] + b / BINS * X, f["x0"] + e / BINS * X; best = None  # the emptiest place of the run
        for x in np.linspace(a, z, 4 * (e - b) + 1): n = sum(w[0] < x < w[2] for w in W); d = min([min(abs(x - w[0]), abs(x - w[2])) for w in W]); best = min(best, (n, -d, x)) if best else (n, -d, x)
        cuts.append(best[2]); b = e
    R = []
    for n, l in enumerate(f["lines"]):
        if n == 0 or pn[n] >= 0.5 or not R: R.append([])
        R[-1].append(l)
    G = []
    for r in R:
        c = [[] for _ in range(len(cuts) + 1)]
        for l in r:
            run = []
            for i in l:  # words closer than a space belong together, also across a border: a heading over several columns
                if run and W[i][0] - W[run[-1]][2] > 0.6 * (W[i][3] - W[i][1]) or run and any(W[run[-1]][2] <= x <= W[i][0] for x in cuts): c[place(W, run, cuts)] += run; run = []
                run.append(i)
            if run: c[place(W, run, cuts)] += run
        G.append([" ".join(W[i][4] for i in q) for q in c])
    return G


def place(W, run, cuts): return int(np.searchsorted(cuts, W[run[0]][0] + 0.5 * (W[run[0]][2] - W[run[0]][0])))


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
    return col, new


def example(T, g, plain=False):
    import table_aug as A
    for _ in range(6):
        W = [list(w) for w in T[0]] if plain else A.sample(T, g)
        f = W and features([w[:5] for w in W]); t = f and placed_targets(W, f)
        if t: return f, t
    return None


def read(paths, limit=0):
    """Packed tables, by part. Validation: a tenth of the companies or papers, none of whose tables is trained on; the test part is left out."""
    import zlib, table_aug as A
    out = dict(train=[], val=[])
    for p in paths:
        n = 0
        with gzip.open(p, "rt") as z:
            for l in z:
                d = json.loads(l)
                if d["objects"][-1] == ["split", "test"] or not 4 <= len(d["words"]) <= MAXW: continue
                T = A.parse(d)
                if not T: continue
                v = zlib.crc32(d["id"].split("_")[0].encode()) % 10 == 0; out["val" if v else "train"].append((len(d["words"]), zlib.compress(json.dumps(T[:3] + (list(T[3].items()),), separators=(",", ":")).encode(), 1))); n += 1
                if limit and n >= limit: break
    return out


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
    """Share of tables whose columns, rows and both are entirely right."""
    net.eval(); ok = np.zeros(3); runs = lambda q: (q[:, 1:] > q[:, :-1]).sum(1) + (q[:, 0] > 0)
    with torch.no_grad():
        for i in range(0, len(V), 24):
            b, col, new = batch(V[i:i + 24], dev); pc, pn = net(b); a, t = (pc > 0).int(), (col > 0.5).int()
            meets = ((a > 0) & (t > 0)).int(); c = (runs(a) == runs(t)) & (runs(meets) == runs(t)); r = (((pn > 0) == (new > 0.5)) | (new < 0)).all(1); ok += [c.sum().item(), r.sum().item(), (c & r).sum().item()]
    net.train(); return ok / max(1, len(V))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True, nargs="+"); ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=200000); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--lr", type=float, default=6e-4); ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--max", type=int, default=0); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--every", type=int, default=2000); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); D = read(a.data, a.max); g = random.Random(7); pick = g.sample(D["val"], min(480, len(D["val"])))
    clean = [e for e in (example(unpack(x[1]), g, True) for x in pick) if e]; hard = [e for e in (example(unpack(x[1]), g) for x in pick) if e]
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = Net(a.d, a.layers).to(dev); ema = Net(a.d, a.layers).to(dev); ema.load_state_dict(net.state_dict()); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02); first, best = 1, 0
    if os.path.exists(a.out + "/last.pt"): z = torch.load(a.out + "/last.pt", map_location=dev); net.load_state_dict(z["raw"]); ema.load_state_dict(z["net"]); opt.load_state_dict(z["opt"]); first, best = z["step"] + 1, z["best"] if z.get("nval") == len(D["val"]) else 0  # other data, other validation tables
    print(f"{len(D['train'])} train, {len(D['val'])} validation tables, {sum(p.numel() for p in net.parameters())} weights, from step {first}, {time.time() - t0:.0f} s", flush=True)
    it = iter(torch.utils.data.DataLoader(Stream(D["train"], a.bs, first), batch_size=None, num_workers=a.workers, prefetch_factor=6 if a.workers else None, pin_memory=dev == "cuda")); t0 = time.time(); total = recent = 0.0
    for step in range(first, a.steps + 1):
        for q in opt.param_groups: q["lr"] = a.lr * min(1, step / 1000) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        b, col, new = next(it); b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}; col, new = col.to(dev), new.to(dev); pc, pn = net(b); m = new >= 0
        loss = F.binary_cross_entropy_with_logits(pc, col) + F.binary_cross_entropy_with_logits(pn[m], new[m]); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); total += loss.detach(); recent += loss.detach()
        with torch.no_grad():
            k = min(0.9995, step / (step + 100))
            for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 1 - k) if p.is_floating_point() else None
        if step % 100 == 0: v = (time.time() - t0) / (step - first + 1); print(f"{time.strftime('%H:%M:%S')}  {step:,} of {a.steps:,} ({100 * step / a.steps:.1f} %)  loss {float(recent) / min(100, step - first + 1):.4f}  {v:.2f} s/step  {(a.steps - step) * v / 3600:.1f} h left", flush=True); recent = 0.0
        if step % a.every == 0 or step == a.steps:
            c, h = check(ema, clean, dev), check(ema, hard, dev); v = float(c[2] + h[2]) / 2
            print(f"step {step} loss {float(total) / a.every:.4f} | as printed: columns {c[0]:.3f} rows {c[1]:.3f} both {c[2]:.3f} | augmented: columns {h[0]:.3f} rows {h[1]:.3f} both {h[2]:.3f} | {(time.time() - t0) / (step - first + 1):.3f} s/step", flush=True); total = 0.0
            z = dict(net=ema.state_dict(), d=a.d, layers=a.layers, step=step, both=v)
            if v >= best: best = v; torch.save(z, a.out + "/best.pt")
            torch.save(dict(z, raw=net.state_dict(), opt=opt.state_dict(), best=best, nval=len(D["val"])), a.out + "/last.tmp"); os.replace(a.out + "/last.tmp", a.out + "/last.pt")


if __name__ == "__main__": main()
