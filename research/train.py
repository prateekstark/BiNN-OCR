"""One run. python train.py --name X --set mixer=conv opt=adam lr=2e-3 lrL=1e-2 [--seed 0] [--steps 2000]"""
import argparse, math, os, time, unicodedata
import numpy as np, torch, torch.nn.functional as F
from model import Cfg, Rec, cost, fit_width
from augment import mild, strong
from optim import make
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = dict(mixer="conv", w="ste", abits=1)
COLS = "name seed steps val_cer en hi bn ta macs_M bytes D train_loss sec vram_mb set note".split()


def load(split):
    if split == "train2":  # memory-mapped; see prepare_v2.py
        z = np.load(f"{HERE}/data/train2.npz"); px = np.memmap(f"{HERE}/data/train2.bin", np.uint8, "r").reshape(-1, 32).T
        return px, z["off"], [unicodedata.normalize("NFC", t) for t in z["text"]], z["lang"]
    z = np.load(f"{HERE}/data/{split}.npz"); return z["px"], z["off"], [unicodedata.normalize("NFC", t) for t in z["text"]], z["lang"]


def edit(a, b):
    r = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        d, r[0] = r[0], i
        for j, y in enumerate(b, 1): d, r[j] = r[j], min(d + (x != y), r[j] + 1, r[j - 1] + 1)
    return r[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--note", default=""); ap.add_argument("--device", default="cuda"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--out", default="results.tsv")
    ap.add_argument("--ckpt", help="directory for checkpoints; resumes from last.pt if present"); ap.add_argument("--aug", default="mild"); ap.add_argument("--data", default="train"); ap.add_argument("--every", type=int, default=2000); a = ap.parse_args()
    assert a.data in ("train", "train2") and a.aug in ("mild", "strong")
    kv = dict(x.split("=") for x in a.set); opt, lr, lrL = kv.pop("opt", "adam"), float(kv.pop("lr", 2e-3)), float(kv.pop("lrL", 1e-2))
    kv.setdefault("abits", "1" if kv.get("w", "ste") in ("ste", "bayes") else "8"); kv.setdefault("w", "bayes" if opt == "bayes" else "ste")
    kw = {k: (v if k in ("w", "mixer") else int(v)) for k, v in kv.items()}
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); dev = a.device
    px, off, text, lang = load(a.data)
    chars = sorted(set("".join(text if a.data == "train" else load("train")[2]))); idx = {ch: i + 1 for i, ch in enumerate(chars)}
    nc, nl = len(chars) + 1, int(lang.max()) + 1
    cap = cost(Cfg(**BASE), nc, nl)[0]
    c = fit_width({k: v for k, v in kw.items() if k != "D"}, cap, nc, nl) if "D" not in kw else Cfg(**kw)
    macs, by = cost(c, nc, nl); net = Rec(c, nc, nl).to(dev)
    opts, sampler = make(net, opt, lr, lrL); base_lr = [[g["lr"] for g in o.param_groups] for o in opts]
    order = np.argsort(np.diff(off)); w_all = np.diff(off)

    def batch(ids, P, O, aug):
        W = int(max(O[i + 1] - O[i] for i in ids) + 3) // 4 * 4
        x = np.full((len(ids), 32, W), 255, np.uint8)
        for n, i in enumerate(ids): x[n, :, :O[i + 1] - O[i]] = P[:, O[i]:O[i + 1]]
        x = 1 - torch.from_numpy(x).to(dev).float()[:, None] / 255
        w = torch.tensor([int(O[i + 1] - O[i]) for i in ids], device=dev)
        if aug: x = mild(x) if a.aug == "mild" else strong(x, w)
        return x, w

    def evaluate(split="val"):
        """BatchNorm statistics re-estimated on augmented training lines, then greedy CER on val."""
        if c.w == "bayes":
            from bayesbinn2.layers import set_mode; set_mode(net, "map")
        bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]; old = [m.momentum for m in bns]
        net.train()
        for m in bns: m.reset_running_stats(); m.momentum = None
        er = np.random.default_rng(1)
        with torch.no_grad():
            for _ in range(30): net(*batch(er.choice(len(text), a.bs), px, off, True))
        for m, o in zip(bns, old): m.momentum = o
        net.eval(); px2, off2, tx2, lg2 = load(split); err = np.zeros(nl); tot = np.zeros(nl); o2 = np.argsort(np.diff(off2))
        with torch.no_grad():
            for i in range(0, len(o2), 64):
                ids = o2[i:i + 64]; x, w = batch(ids, px2, off2, False); out = net(x, w)[0].argmax(-1).cpu().numpy()
                for n, j in enumerate(ids):
                    q = out[n, :int(w[n]) // 4]; q = [k for p, k in enumerate(q) if k and (p == 0 or k != q[p - 1])]
                    err[lg2[j]] += edit("".join(chars[k - 1] for k in q), tx2[j]); tot[lg2[j]] += len(tx2[j])
        return err / tot

    def save(st):
        os.makedirs(a.ckpt, exist_ok=True); f = f"{a.ckpt}/last.pt"
        torch.save(dict(step=st, run=run, net=net.state_dict(), opts=[o.state_dict() for o in opts], cfg=vars(c), chars=chars, set=a.set,
                        rng=rng.bit_generator.state, trng=torch.get_rng_state(), left=left), f + ".tmp"); os.replace(f + ".tmp", f)

    t0 = time.time(); run = 0.0; left = []; start = 0
    if a.ckpt and os.path.exists(f"{a.ckpt}/last.pt"):
        k = torch.load(f"{a.ckpt}/last.pt", map_location=dev, weights_only=False); assert k["chars"] == chars and k["set"] == a.set
        net.load_state_dict(k["net"]); [o.load_state_dict(z) for o, z in zip(opts, k["opts"])]
        for o, b in zip(opts, base_lr):
            for g, l in zip(o.param_groups, b): g["lr"] = l
        start, run, left = k["step"], k["run"], k["left"]; rng.bit_generator.state = k["rng"]; torch.set_rng_state(k["trng"].cpu()); print("resumed at", start, flush=True)
    net.train()
    for st in range(start, a.steps):
        f = min(1, (st + 1) / 100) * 0.5 * (1 + math.cos(math.pi * st / a.steps)) + 1e-3
        for o, b in zip(opts, base_lr):
            for g, l in zip(o.param_groups, b): g["lr"] = l * f
        if not left:  # shuffled pools sorted by width, cut into batches
            perm = rng.permutation(len(text))
            left = [q[i:i + a.bs] for q in (p[np.argsort(w_all[p])] for p in np.array_split(perm, max(1, len(perm) // (a.bs * 20)))) for i in range(0, len(q) - a.bs + 1, a.bs)]
            rng.shuffle(left)
        ids = left.pop(); x, w = batch(ids, px, off, True)
        y = torch.tensor([idx[ch] for i in ids for ch in text[i]]); yl = torch.tensor([len(text[i]) for i in ids])
        if sampler: sampler.sample()
        out, sc = net(x, w)
        loss = F.ctc_loss(out.float().log_softmax(-1).transpose(0, 1).cpu(), y, (w // 4).cpu(), yl, zero_infinity=True) if dev == "cpu" else \
            F.ctc_loss(out.float().log_softmax(-1).transpose(0, 1), y.to(dev), w // 4, yl.to(dev), zero_infinity=True)
        loss = loss + 0.2 * F.cross_entropy(sc, torch.as_tensor(lang[ids]).to(dev))
        for o in opts: o.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss): raise SystemExit("loss is not finite")
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        for o in opts: o.step()
        run = loss.item() if st == 0 else 0.98 * run + 0.02 * loss.item()
        if a.ckpt and (st + 1) % a.every == 0:
            save(st + 1); v = evaluate(); net.train(); print(f"VAL {st + 1} cer {v.mean():.4f} " + " ".join(f"{q:.4f}" for q in v), flush=True)
            with open(f"{a.ckpt}/val.tsv", "a") as f: f.write("\t".join([str(st + 1), f"{run:.4f}", f"{v.mean():.4f}"] + [f"{q:.4f}" for q in v]) + "\n")
        if st % 100 == 0: print(st, f"{run:.3f} {time.time() - t0:.0f}s", flush=True)
    sec = time.time() - t0; cer = evaluate()
    scan = evaluate("val_scan") if os.path.exists(f"{HERE}/data/val_scan.npz") else cer * np.nan
    print(f"SCAN cer {scan.mean():.4f} " + " ".join(f"{q:.4f}" for q in scan), flush=True); a.note += f" [aug={a.aug} data={a.data} val_scan={scan.mean():.4f}]"
    vm = torch.cuda.max_memory_allocated() // 2**20 if dev == "cuda" else 0
    if a.ckpt: torch.save(dict(net=net.state_dict(), cfg=vars(c), chars=chars, set=a.set, cer=float(cer.mean())), f"{a.ckpt}/final.pt")
    row = [a.name, a.seed, a.steps, f"{cer.mean():.4f}", *[f"{v:.4f}" for v in cer], f"{macs / 1e6:.1f}", by, c.D, f"{run:.3f}", f"{sec:.0f}", vm, " ".join(a.set), a.note]
    sp = getattr(net.mix[0], "sparsity", None)
    print("RESULT", *row, "" if sp is None else f"active={sp.item():.3f}")
    if not a.dry:
        p = f"{HERE}/{a.out}"; new = not os.path.exists(p)
        with open(p, "a") as f: f.write(("\t".join(COLS) + "\n" if new else "") + "\t".join(map(str, row)) + "\n")


main()
