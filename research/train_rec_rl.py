"""Reinforcement learning for the recognizer of train_rec.py: the GRPO recipe of train_grpo_balanced.py for any model size.

For every line the greedy reading and G-1 sampled ones are rewarded with -CER, plus 0.30 when the line is exactly right. A KL
term holds the network near its start, and a small CTC term keeps the frame alignment. Batch-norm statistics stay frozen.
A checkpoint counts as better only when the score of train_rec.py falls and no validation set rises by more than --slack.

    python research/train_rec_rl.py --ckpt out/best.pt --out out_rl --sources print_train:0.2,old_scans_train:0.25,... --steps 3000
"""
import argparse, copy, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
import augment, model
from data_rec import Mix, collate
from optim import make
from train_rec import Evaluator, to_ink, tiny
try:
    from rapidfuzz.distance.Levenshtein import distance as edit
except ImportError:
    from train_rec import edit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--lr-latent", type=float, default=1.2e-3)
    ap.add_argument("--kl", type=float, default=0.08)
    ap.add_argument("--ctc", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--slack", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--guard", default="", help="see train_rec.py")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    k = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    k.pop("opts", None)
    chars, langs = k["chars"], k["langs"]
    net = model.Rec(model.Cfg(**k["cfg"]), len(chars) + 1, len(langs)).to(dev)
    net.load_state_dict(k["net"])
    ref = copy.deepcopy(net).eval()
    for p in ref.parameters(): p.requires_grad_(False)
    mix, idx = Mix(a.sources), {c: i + 1 for i, c in enumerate(chars)}
    ev = Evaluator(chars, langs, dev, 1300)
    if a.guard: ev.set_guard(a.guard)
    opts, _ = make(net, "adam", a.lr, a.lr_latent)
    base = [[g["lr"] for g in o.param_groups] for o in opts]
    t0 = time.time()

    def report(st, extra):
        score, sets, by_lang = ev.run(net)
        rec = dict(step=st, score=round(score, 5), **{n: round(v, 5) for n, v in sets.items()}, forgotten=ev.forgotten, **extra, minutes=round((time.time() - t0) / 60, 1))
        with open(f"{a.out}/val.jsonl", "a") as f: f.write(json.dumps(dict(rec, by_lang=by_lang)) + "\n")
        return score, sets, rec

    best, first, rec = report(0, {})
    torch.save(k, f"{a.out}/best.pt")
    print("VAL", json.dumps(rec), flush=True)
    for st in range(1, a.steps + 1):
        net.train()
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
        f = min(1.0, st / 50) * (0.5 * (1 + math.cos(math.pi * (st - 1) / a.steps)) + 0.05)
        for o, b in zip(opts, base):
            for g, l in zip(o.param_groups, b): g["lr"] = l * f
        rng = np.random.default_rng([a.seed, st])
        torch.manual_seed(a.seed * 1000003 + st)
        lines, name = mix.lines(rng, a.bs)
        x, w = collate(lines)
        x, w = to_ink(x, dev), torch.as_tensor(w, device=dev)
        r = rng.random()
        if "cursive" in name or "screen" in name: x = augment.mild(x)
        elif r < 0.08: x = augment.screen(x, w, 0.38 if any(q in name for q in ("mozhi", "13", "indic")) else 0.25)
        elif r < 0.18: x = augment.mild(tiny(x, float(rng.uniform(0.32, 0.7)))).clamp(0, 1)
        else: x = augment.strong(x, w) if r < 0.43 else augment.mild(x)
        out = net(x, w)[0].float()
        lp = out.log_softmax(-1)
        with torch.no_grad(): rp = ref(x, w)[0].float().log_softmax(-1)
        B, T, V = lp.shape
        n = (w // 4).clamp_min(1)
        with torch.no_grad():
            s = torch.multinomial((out / a.temp).softmax(-1).reshape(B * T, V), a.G - 1, replacement=True).reshape(B, T, a.G - 1).permute(0, 2, 1)
            path = torch.cat([out.argmax(-1)[:, None], s], 1)  # [B, G, T]
        pn, nn_, R = path.cpu().numpy(), n.cpu().numpy(), np.zeros((B, a.G), np.float32)
        for i, (_, t, _) in enumerate(lines):
            for g in range(a.G):
                q = pn[i, g, :nn_[i]]
                e = edit("".join(chars[c - 1] for j, c in enumerate(q) if c and (j == 0 or c != q[j - 1])), t)
                R[i, g] = -e / max(1, len(t)) + (0.30 if e == 0 else 0.0)
        sd = R.std(1, keepdims=True)
        adv = torch.from_numpy(np.where(sd > 1e-5, (R - R.mean(1, keepdims=True)) / (sd + 1e-5), 0).astype(np.float32)).to(dev)
        mask = (torch.arange(T, device=dev)[None] < n[:, None]).float()
        tok = lp[:, None].expand(B, a.G, T, V).gather(-1, path[..., None])[..., 0]
        rl = -(adv * ((tok * mask[:, None]).sum(-1) / n[:, None])).mean()
        kl = (((lp.exp() * (lp - rp)).sum(-1)) * mask).sum() / mask.sum()
        y = torch.tensor([idx[c] for _, t, _ in lines for c in t], device=dev)
        ctc = F.ctc_loss(lp.transpose(0, 1), y, n, torch.tensor([len(t) for _, t, _ in lines], device=dev), zero_infinity=True)
        loss = rl + a.kl * kl + a.ctc * ctc
        for o in opts: o.zero_grad(set_to_none=True)
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
            for o in opts: o.step()
        if st % 100 == 0: print(f"step {st} | reward {R.mean():+.3f} greedy {R[:, 0].mean():+.3f} | kl {float(kl.detach()):.4f} | ctc {float(ctc.detach()):.3f} | {st / (time.time() - t0):.1f} it/s", flush=True)
        if st % a.every == 0 or st == a.steps:
            score, sets, rec = report(st, dict(kl=round(float(kl.detach()), 4)))
            worse = [s for s in sets if sets[s] > first[s] + a.slack]
            if score < best and not worse:
                best = score
                torch.save(dict(k, best=score, net={n: v.cpu() for n, v in net.state_dict().items()}, rl_steps=st), f"{a.out}/best.pt.tmp")
                os.replace(f"{a.out}/best.pt.tmp", f"{a.out}/best.pt")
                rec["saved"] = True
            print("VAL", json.dumps(rec), ("worse: " + ",".join(worse)) if worse else "", flush=True)


if __name__ == "__main__":
    main()
