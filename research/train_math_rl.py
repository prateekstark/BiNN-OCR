"""Reinforcement learning (GRPO) for the formula recognizer, on the data and scan damage of train_math_v4.py.

Reward of a sampled formula: -min(1, token edits / length), +0.5 if it is right, -0.3 for endless repetition. "Right" means the
same tokens, or, when they differ a little, the same MathML after rendering with KaTeX, as in olmOCR-bench. A KL term holds the
model near its start, a small cross-entropy term near the truth. Saves only when the validation score falls and no set gets worse.

    python research/train_math_rl.py --ckpt research/full/bimath_v7/best.pt --out research/full/bimath_v7rl --steps 6000
"""
import argparse, copy, json, math, os, subprocess, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_math_v4 import BOS, EOS, Source, damage, edit, init_worker, make_group, prepare  # noqa: E402

KATEX = os.environ.get("KATEX_DIR", os.path.expanduser("~/.cache/binn-olmocr-bench/katex"))


def text(ids, vocab):
    out, prev = [], ""
    for i in ids:
        if i == EOS: break
        if i <= EOS: continue
        t = vocab[i]
        if prev[:1] == "\\" and prev[1:2].isalpha() and t[:1].isalpha(): out.append(" ")
        out.append(t)
        prev = t
    return "".join(out)


class Katex:
    def __init__(self):
        self.p = subprocess.Popen(["node", os.path.join(HERE, "katex_mathml.mjs"), KATEX], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.mem = {}

    def __call__(self, eqs):
        todo = [e for e in dict.fromkeys(eqs) if e not in self.mem]
        if todo:
            self.p.stdin.write(json.dumps(todo) + "\n")
            self.p.stdin.flush()
            if len(self.mem) > 200000: self.mem.clear()
            self.mem.update(zip(todo, json.loads(self.p.stdout.readline())))
        return [self.mem.get(e, "") for e in eqs]


def cut(row):
    row = list(row)
    return row[:row.index(EOS)] if EOS in row else row


def judge(pairs, vocab, katex):
    """[(hypothesis ids, truth ids)] -> token edits, right?"""
    e = [edit(h, t) if h else len(t) for h, t in pairs]
    near = [i for i, (h, t) in enumerate(pairs) if 0 < e[i] <= max(3, 0.3 * len(t))]
    m = katex([text(q, vocab) for i in near for q in pairs[i]])
    right = [x == 0 for x in e]
    for n, i in enumerate(near): right[i] = bool(m[2 * n]) and m[2 * n] == m[2 * n + 1]
    return e, right


def loops(h):
    return len(h) >= 24 and any(all(h[-1 - k] == h[-1 - k - p] for k in range(3 * p)) for p in range(1, 7) if len(h) > 4 * p)


def main():
    import torch
    import torch.nn.functional as F
    from math_net import BiMathNet
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="textbook_math2:0.6,unimer_train:0.2,math_train:0.2")
    ap.add_argument("--val", default="textbook_val,unimer_val,math_val")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--G", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--lrL", type=float, default=1.2e-4)
    ap.add_argument("--kl", type=float, default=0.12)
    ap.add_argument("--ce", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--slack", type=float, default=0.003)
    ap.add_argument("--n-val", type=int, default=384)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--max-temp", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    k = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    k.pop("opt", None)
    vocab = [str(v) for v in k["vocab"]]
    net = BiMathNet(len(vocab), D=k["D"], L=k["L"], heads=k["heads"]).to(dev)
    net.load_state_dict(k["net"])
    ref = copy.deepcopy(net).eval()
    for p in ref.parameters(): p.requires_grad_(False)
    lat = [p for p in net.parameters() if getattr(p, "_ste", False)]
    li = set(map(id, lat))
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in li], lr=a.lr, weight_decay=0.0), dict(params=lat, lr=a.lrL, weight_decay=0.0)])
    katex, vals = Katex(), {}
    for n in a.val.split(","):
        s, r = Source(n, vocab), np.random.default_rng(7)
        v = [(prepare(damage(s.get(int(i))[0], r, s.scan)), list(s.get(int(i))[1])) for i in r.choice(s.ids, min(a.n_val, len(s.ids)), replace=False)]
        vals[n] = sorted([q for q in v if q[0] is not None], key=lambda q: q[0].shape[1])

    def frame(items):
        x = torch.zeros(len(items), 1, 64, max(q.shape[1] for q in items), device=dev)
        for j, q in enumerate(items): x[j, 0, :, :q.shape[1]] = torch.from_numpy(np.asarray(q, np.float32))
        return x, torch.tensor([q.shape[1] for q in items], device=dev)

    @torch.no_grad()
    def validate():
        net.eval()
        rec = {}
        for n, v in vals.items():
            pairs = []
            for i in range(0, len(v), 24):
                x, w = frame([q[0] for q in v[i:i + 24]])
                pairs += [(cut(h), q[1]) for h, q in zip(net.greedy_decode(x, w, bos_id=BOS, eos_id=EOS, max_len=130).cpu().numpy().tolist(), v[i:i + 24])]
            e, right = judge(pairs, vocab, katex)
            rec[n] = sum(min(q, len(t)) for q, (_, t) in zip(e, pairs)) / sum(len(t) for _, t in pairs)
            rec[n + "_right"] = sum(right) / len(right)
        # Half the token errors, half the formulas that are not right.
        return sum(0.5 * rec[n] + 0.5 * (1 - rec[n + "_right"]) for n in vals) / len(vals), rec

    def log(st, score, rec, **more):
        d = dict(step=st, score=round(score, 5), **{n: round(q, 4) for n, q in rec.items()}, **more, minutes=round((time.time() - t0) / 60, 1))
        open(f"{a.out}/val.jsonl", "a").write(json.dumps(d) + "\n")
        print("VAL", json.dumps(d), flush=True)

    t0 = time.time()
    best, first = validate()
    log(0, best, first)
    torch.save(k, f"{a.out}/best.pt")
    sources = [(n, float(w)) for n, w in (s.split(":") for s in a.sources.split(","))]
    K, G, B = 8, a.G, a.bs
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=init_worker, initargs=(sources, vocab)) as ex:
        q, n, st, seen = deque(), 0, 0, []
        while st < a.steps:
            while len(q) < a.workers + 2:
                q.append(ex.submit(make_group, a.seed, n, B, K))
                n += 1
            for x, w, yi, yo in q.popleft().result():
                if st >= a.steps: break
                st += 1
                net.train()
                for m in net.modules():
                    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
                f = min(1.0, st / 50) * (0.5 * (1 + math.cos(math.pi * (st - 1) / a.steps)) + 0.05)
                opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = a.lr * f, a.lrL * f
                x, w, yi, yo = (torch.from_numpy(v).to(dev) for v in (x, w, yi, yo))
                x = x.float()
                top = min(130, int((yo > 0).sum(1).max()) + 12)
                torch.manual_seed(a.seed * 1000003 + st)
                with torch.no_grad():
                    seq = net.rollout_sample(x, w, G=G, bos_id=BOS, eos_id=EOS, max_len=top, temp=a.temp)
                hyp, truth = seq[:, 1:].cpu().numpy().tolist(), [cut(t) for t in yo.cpu().numpy().tolist()]
                pairs = [(cut(h), truth[i // G]) for i, h in enumerate(hyp)]
                e, right = judge(pairs, vocab, katex)
                R = np.array([-min(1.0, q / max(1, len(t))) + 0.5 * ok - 0.3 * loops(h) for q, ok, (h, t) in zip(e, right, pairs)], np.float32).reshape(B, G)
                sd = R.std(1, keepdims=True)
                adv = torch.from_numpy(np.where(sd > 1e-5, (R - R.mean(1, keepdims=True)) / (sd + 1e-5), 0).astype(np.float32)).reshape(-1).to(dev)
                ti, tt = seq[:, :-1], seq[:, 1:]
                end = (tt == EOS).cumsum(1)
                mask = ((end == 0) | ((end == 1) & (tt == EOS))).float()
                rep = lambda v: v[:, None].expand(B, G, *v.shape[1:]).reshape(B * G, *v.shape[1:])
                mem, pad = net.encode(x, w)
                lp = net.decode(ti, rep(mem), rep(pad)).log_softmax(-1)
                with torch.no_grad():
                    rmem, rpad = ref.encode(x, w)
                    rp = ref.decode(ti, rep(rmem), rep(rpad)).log_softmax(-1)
                rl = -(adv * (lp.gather(-1, tt[..., None])[..., 0] * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()
                kl = ((lp.exp() * (lp - rp)).sum(-1) * mask).sum() / mask.sum()
                ce = F.cross_entropy(net.decode(yi, mem, pad).reshape(-1, len(vocab)), yo.reshape(-1), ignore_index=0)
                opt.zero_grad(set_to_none=True)
                (rl + a.kl * kl + a.ce * ce).backward()
                if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
                    opt.step()
                    with torch.no_grad():
                        for p in lat: p.clamp_(-1, 1)
                seen.append((R.mean(), np.mean(right), float(kl.detach())))
                if st % 50 == 0:
                    m = np.mean(seen[-50:], 0)
                    print(f"step {st} | reward {m[0]:+.3f} right {m[1]:.3f} | kl {m[2]:.4f} | {st / (time.time() - t0):.2f} it/s", flush=True)
                    if a.max_temp:
                        while int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[0]) > a.max_temp: time.sleep(5)
                if st % a.every == 0 or st == a.steps:
                    score, rec = validate()
                    # A share of right formulas is known only to about sqrt(p (1 - p) / n): smaller drops are noise.
                    noise = {v: math.sqrt(first[v + "_right"] * (1 - first[v + "_right"]) / a.n_val) for v in vals}
                    worse = [v for v in vals if rec[v] > first[v] * 1.03 + a.slack or rec[v + "_right"] < first[v + "_right"] - 1.2 * noise[v]]
                    if score < best and not worse:
                        best = score
                        torch.save(dict(k, best=score, rl_steps=st, net={i: v.cpu() for i, v in net.state_dict().items()}), f"{a.out}/best.pt.tmp")
                        os.replace(f"{a.out}/best.pt.tmp", f"{a.out}/best.pt")
                        log(st, score, rec, saved=True)
                    else: log(st, score, rec, worse=worse)
                    if st == a.steps: torch.save(dict(k, best=score, rl_steps=st, net={i: v.cpu() for i, v in net.state_dict().items()}), f"{a.out}/last.pt")
        for v in q: v.cancel()


if __name__ == "__main__":
    main()
