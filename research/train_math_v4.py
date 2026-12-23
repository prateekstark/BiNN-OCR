"""Trains the formula recognizer for scanned textbooks. Resumes exactly from --ckpt/last.pt.

Sources are "name:weight" pairs. textbook* files hold gray crops at scan resolution (prepare_textbook_math.py);
math, unimer, vintage and inline files hold crops of height 64. All get the same scan damage and then the crop
preparation of src/vision/math_rec.cpp, so the network sees in training what it sees in use.

    python research/train_math_v4.py --ckpt research/full/bimath_v4 --warm-start research/full/bimath_v3_grpo/best_grpo.pt \\
        --sources textbook_math:0.6,unimer_train:0.2,math_train:0.2 --total 1.5e6 --bs 32
"""
import argparse, json, math, os, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PAD, BOS, EOS, W_MAX = 0, 1, 2, 576
cv2.setNumThreads(1)


# ---- data
class Source:
    def __init__(self, name, vocab):
        z = np.load(f"{HERE}/data/{name}.npz", allow_pickle=True)
        self.px = np.memmap(f"{HERE}/data/{name}.bin", np.uint8, "r")
        self.off, self.to = z["off"], z["tok_off"] if "tok_off" in z else None
        self.size = z["size"] if "size" in z else None
        self.scan = self.size is not None
        toks = z["toks"].astype(np.int64)
        v = [str(t) for t in z["vocab"]] if "vocab" in z else None
        n = len(self.to) - 1
        ok = np.diff(self.to) >= 2
        if v is not None and v != vocab:
            idx = {t: i for i, t in enumerate(vocab)}
            m = np.array([idx.get(t, -1) for t in v])
            toks = m[toks]
            bad = np.concatenate([[0], np.cumsum(toks < 0)])
            ok &= bad[self.to[1:]] == bad[self.to[:-1]]
        self.toks, self.ids = toks, np.where(ok & (np.diff(self.to) <= 130))[0]
        assert len(self.ids) > 0.3 * n, name

    def get(self, i):
        a, b = int(self.off[i]), int(self.off[i + 1])
        if self.scan: im = np.asarray(self.px[a:b]).reshape(self.size[i])
        else: im = np.asarray(self.px[a * 64:b * 64]).reshape(b - a, 64).T
        return im, self.toks[self.to[i]:self.to[i + 1]]


def trim(a, m=0):
    ys, xs = np.where(a < 235)
    if not len(ys): return a
    return a[max(0, ys.min() - m):ys.max() + 1 + m, max(0, xs.min() - m):xs.max() + 1 + m]


def damage(a, r, scan):
    """A gray crop as a scanner, a copier or a book page would give it."""
    a = trim(a)
    if not scan:  # height-64 crops: bring text to the pixel size it has on a page
        f = float(r.uniform(0.48, 0.95))
        a = cv2.resize(a, (max(8, round(a.shape[1] * f)), max(6, round(a.shape[0] * f))), interpolation=cv2.INTER_AREA)
    if r.random() < 0.15: return np.pad(a, 6, constant_values=255)  # clean
    up = float(r.uniform(1.6, 2.6))  # work above the final resolution
    p = 14
    b = cv2.resize(np.pad(a, 8, constant_values=255), None, fx=up * float(r.uniform(.90, 1.12)), fy=up, interpolation=cv2.INTER_CUBIC)
    b = np.pad(b, p, constant_values=255)
    h, w = b.shape
    if r.random() < 0.6:
        t = float(r.normal(0, 0.007))
        M = np.float32([[1, float(r.normal(0, 0.03)), 0], [t, 1, -t * w / 2]])
        b = cv2.warpAffine(b, M, (w, h), borderValue=255)
    x = 1.0 - b.astype(np.float32) / 255.0
    x = cv2.GaussianBlur(x, (0, 0), float(r.uniform(0.5, 1.5)))
    field = lambda s, k: cv2.resize(r.normal(0, s, (max(2, h // k + 2), max(2, w // k + 2))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    ink = x[x > 0.15]
    th = float(r.uniform(0.34, 0.62)) * (float(np.percentile(ink, 85)) if len(ink) else 1.0)  # thin strokes survive
    x += field(float(r.uniform(0, 0.13)), int(r.integers(4, 14))) * (x > 0.12)  # uneven ink
    x += field(float(r.uniform(0, 0.10)), 2)  # paper grain
    if r.random() < 0.55:
        x = (x > th).astype(np.float32)  # 1-bit scan
        if r.random() < 0.3:
            n = r.random(x.shape)
            x[n < 0.0015], x[n > 0.9985] = 1, 0
    else:
        k = float(r.uniform(4, 14))
        x = 1 / (1 + np.exp(-k * (x - th)))
    f = 1 / up * float(r.uniform(0.85, 1.25))
    x = cv2.resize(x, (max(8, round(w * f)), max(8, round(h * f))), interpolation=cv2.INTER_AREA if r.random() < 0.75 else cv2.INTER_LINEAR)
    paper, ink = (255.0, 0.0) if r.random() < 0.55 else (float(r.uniform(175, 252)), float(r.uniform(0, 90)))
    y = paper + (ink - paper) * np.clip(x, 0, 1)
    if paper < 254:
        y += r.normal(0, float(r.uniform(0, 7)), y.shape)
        y += np.linspace(-1, 1, y.shape[1])[None] * float(r.normal(0, 7))
    y = np.clip(y, 0, 255).astype(np.uint8)
    if r.random() < 0.3: y = cv2.imdecode(cv2.imencode(".jpg", y, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(35, 90))])[1], 0)
    # Cut like the page code does: a margin of about 8 pixels, sometimes too tight, sometimes with a trace of a neighbour.
    ys, xs = np.where(y < paper - 0.4 * (paper - ink))
    if len(ys):
        m = r.integers(-1, 11, 4) if r.random() < 0.2 else np.full(4, 8)
        y = y[max(0, ys.min() - m[0]):ys.max() + 1 + max(0, m[1]), max(0, xs.min() - m[2]):xs.max() + 1 + max(0, m[3])]
    if r.random() < 0.12 and y.shape[1] > 60:
        n, at = int(r.integers(1, 4)), int(r.integers(0, y.shape[1] - 40))
        row = y[:n] if r.random() < 0.5 else y[-n:]
        row[:, at:at + int(r.integers(5, 40))] = int(ink)
    return y


def prepare(g):
    """The same steps as MathRecognizer::recognize: paper to white, trim, height 56 in a frame of 64."""
    c = np.cumsum(np.bincount(g.ravel(), minlength=256))
    n = g.size
    fg, bg = int(np.argmax(c >= n // 30)), int(np.argmax(c >= n * 4 // 5))
    a = g.astype(np.float32)
    if bg - fg > 20 and (bg < 245 or fg > 18): a = np.floor(np.clip((a - fg) * 255.0 / max(1.0, 0.85 * (bg - fg)), 0, 255) + 0.5).clip(0, 255)
    ys, xs = np.where(a < 235)
    if not len(ys): return None
    a = a[max(0, ys.min() - 4):ys.max() + 5, max(0, xs.min() - 4):xs.max() + 5]
    h, w = a.shape
    nw, nh = max(8, round(w * 56 / h)), 56
    if nw > W_MAX - 8: nw, nh = W_MAX - 8, max(12, round(h * (W_MAX - 8) / w))
    W = min(W_MAX, max(32, (nw + 15) // 8 * 8))
    o = np.zeros((64, W), np.float32)
    y, x = (64 - nh) // 2, (W - nw) // 2
    o[y:y + nh, x:x + nw] = 1 - cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR) / 255.0
    return o


SRC = None


def init_worker(sources, vocab):
    global SRC
    cv2.setNumThreads(1)
    SRC = ([Source(n, vocab) for n, _ in sources], np.array([w for _, w in sources]) / sum(w for _, w in sources))


def make_group(seed, step, bs, k):
    """k batches of similar width."""
    r = np.random.default_rng([seed, step])
    items = []
    while len(items) < bs * k:
        s = SRC[0][r.choice(len(SRC[0]), p=SRC[1])]
        im, t = s.get(int(r.choice(s.ids)))
        x = prepare(damage(im, r, s.scan))
        if x is not None: items.append((x, t))
    items.sort(key=lambda q: q[0].shape[1])
    out = []
    for j in r.permutation(k):
        b = items[j * bs:(j + 1) * bs]
        W, T = max(q[0].shape[1] for q in b), max(len(q[1]) for q in b) + 1
        x, yi, yo = np.zeros((bs, 1, 64, W), np.float16), np.zeros((bs, T), np.int64), np.zeros((bs, T), np.int64)
        for n, (im, t) in enumerate(b):
            x[n, 0, :, :im.shape[1]] = im
            yi[n, 0], yi[n, 1:1 + len(t)], yo[n, :len(t)], yo[n, len(t)] = BOS, t, t, EOS
        out.append((x, np.array([q[0].shape[1] for q in b]), yi, yo))
    return out


def edit(a, b):
    d = np.arange(len(b) + 1)
    b = np.asarray(b)
    for i, c in enumerate(a, 1):
        sub = d[:-1] + (b != c)
        n = np.concatenate([[i], np.minimum(sub, d[1:] + 1)])
        d = np.minimum.accumulate(n - np.arange(len(n))) + np.arange(len(n))
    return int(d[-1])


def main():
    import torch
    import torch.nn.functional as F
    from math_net import BiMathNet
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--warm-start", default="")
    ap.add_argument("--sources", default="textbook_math:0.6,unimer_train:0.2,math_train:0.2")
    ap.add_argument("--val", default="textbook_val,unimer_val,math_val")
    ap.add_argument("--total", type=float, default=1.5e6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lrL", type=float, default=2.4e-3)
    ap.add_argument("--every", type=float, default=50e3)
    ap.add_argument("--save-minutes", type=float, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-temp", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.ckpt, exist_ok=True)
    last = f"{a.ckpt}/last.pt"
    k = torch.load(last if os.path.exists(last) else a.warm_start, map_location="cpu", weights_only=False)
    vocab = [str(v) for v in k["vocab"]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = BiMathNet(len(vocab), D=k["D"], L=k["L"], heads=k["heads"]).to(dev)
    net.load_state_dict(k["net"])
    lat = [p for p in net.parameters() if getattr(p, "_ste", False)]
    li = set(map(id, lat))
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in li], lr=a.lr, weight_decay=1e-4), dict(params=lat, lr=a.lrL, weight_decay=0.0)])
    step, seen, best = 0, 0, 9.0
    if os.path.exists(last):
        opt.load_state_dict(k["opt"])
        step, seen, best = k["step"], k["seen"], k["best"]
        print(f"resumed: step {step}, {seen / 1e6:.2f}M", flush=True)
    sources = [(n, float(w)) for n, w in (s.split(":") for s in a.sources.split(","))]
    # Fixed validation crops with fixed damage.
    init_worker([(n, 1.0) for n in a.val.split(",")], vocab)
    vals = {}
    for s, n in zip(SRC[0], a.val.split(",")):
        r = np.random.default_rng(7)
        vals[n] = [(prepare(damage(s.get(int(i))[0], r, s.scan)), s.get(int(i))[1]) for i in r.choice(s.ids, 192, replace=False)]
        vals[n] = sorted([v for v in vals[n] if v[0] is not None], key=lambda v: v[0].shape[1])

    def save(name):
        if not all(torch.isfinite(p).all() for p in net.parameters()): raise SystemExit(f"weights are not finite at step {step}")
        torch.save(dict(step=step, seen=seen, best=best, D=net.D, L=net.L, heads=net.heads, W_max=W_MAX, vocab=vocab, net=net.state_dict(), opt=opt.state_dict()), f"{a.ckpt}/{name}.tmp")
        os.replace(f"{a.ckpt}/{name}.tmp", f"{a.ckpt}/{name}")

    @torch.no_grad()
    def validate():
        nonlocal best
        net.eval()
        rec = {}
        for n, v in vals.items():
            e = t = ex = 0
            for i in range(0, len(v), 32):
                b = v[i:i + 32]
                x = torch.zeros(len(b), 1, 64, max(q[0].shape[1] for q in b), device=dev)
                for j, q in enumerate(b): x[j, 0, :, :q[0].shape[1]] = torch.from_numpy(q[0])
                o = net.greedy_decode(x, torch.tensor([q[0].shape[1] for q in b], device=dev), bos_id=BOS, eos_id=EOS, max_len=120).cpu().numpy()
                for h, q in zip(o, b):
                    h = h[1:] if len(h) and h[0] == BOS else h
                    h = list(h[:int(np.argmax(h == EOS))]) if (h == EOS).any() else list(h)
                    d = edit(h, list(q[1]))
                    e, t, ex = e + min(d, len(q[1])), t + len(q[1]), ex + (d == 0)
            rec[n], rec[n + "_exact"] = round(e / t, 4), round(ex / len(v), 3)
        score = sum(rec[n] for n in vals) / len(vals)
        if score < best:
            best = score
            save("best.pt")
        rec = dict(step=step, seen=seen, loss=round(run or 0, 4), score=round(score, 4), **rec)
        open(f"{a.ckpt}/val.jsonl", "a").write(json.dumps(rec) + "\n")
        print("VAL", json.dumps(rec), flush=True)

    def train_mode():
        net.train()
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()  # the exporter fuses these statistics

    K = 8
    run, t0, s0, t_save = None, time.time(), seen, time.time()
    if step == 0: validate()
    train_mode()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=init_worker, initargs=(sources, vocab)) as ex:
        q, n = deque(), step // K
        next_val = (seen // a.every + 1) * a.every
        while seen < a.total and not (a.max_steps and step >= a.max_steps):
            while len(q) < a.workers + 2:
                q.append(ex.submit(make_group, a.seed, n, a.bs, K))
                n += 1
            for x, w, yi, yo in q.popleft().result():
                f = min(1.0, (step + 1) / 400) * (0.5 * (1 + math.cos(math.pi * min(1.0, seen / a.total))) + 0.02)
                opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = a.lr * f, a.lrL * f
                x, w, yi, yo = (torch.from_numpy(v).to(dev, non_blocking=True) for v in (x, w, yi, yo))
                out = net(x.float(), yi, w)
                loss = F.cross_entropy(out.reshape(-1, len(vocab)), yo.reshape(-1), ignore_index=PAD, label_smoothing=0.02)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                g = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                if torch.isfinite(g):
                    opt.step()
                    with torch.no_grad():
                        for p in lat: p.clamp_(-1, 1)
                step, seen = step + 1, seen + a.bs
                v = float(loss.detach())
                run = v if run is None else 0.98 * run + 0.02 * v
                if step % 200 == 0:
                    v = (seen - s0) / (time.time() - t0)
                    print(f"step {step} | {seen / 1e6:.3f}M | loss {run:.4f} | {v:.0f}/s | {(a.total - seen) / v / 3600:.1f} h left", flush=True)
                    if a.max_temp:
                        import subprocess
                        while int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[0]) > a.max_temp: time.sleep(5)
            if seen >= next_val:  # only between groups, so that a resumed run sees the same batches
                next_val += a.every
                validate()
                train_mode()
            if time.time() - t_save > 60 * a.save_minutes:
                save("last.pt")
                t_save = time.time()
        for f in q: f.cancel()
    save("last.pt")
    validate()


if __name__ == "__main__":
    main()
