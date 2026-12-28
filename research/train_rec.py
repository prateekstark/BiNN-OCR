"""Recognizer trainer for the laptop and for Colab: same script, same checkpoints.

Progress is counted in training lines, not steps, so a run may move between machines with different batch sizes. The
learning rate depends only on progress, batches only on (seed, step). `last.pt` is replaced atomically.

    python research/train_rec.py --ckpt research/full/rec_v11_d384 --total 12e6 --bs 32 --minutes 600 \
        --set D=384 L=6 heads=6 C2=64 C3=128 --warm-start research/full/retnet_13lang_d256_v10_cursive_grpo/final.pt
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np, torch, torch.nn.functional as F
import augment, model
from data_rec import DATA, Mix, Split, collate
from optim import make

SOURCES = "train13_v2:0.34,mozhi_full:0.36:join,old_scans_train:0.14,cursive_train:0.06,fin_tables_train:0.06,inline_math:0.04"
VALS = dict(mozhi_val=0.35, val13=0.25, old_scans_val=0.15, tiny=0.15, cursive_val=0.10, letters_val=0.20, latin_val=0.15, spaced_val=0.10, screen_val=0.25, receipt_val=0.20)  # weights of the selection score; missing sets do not count


def edit(a, b):
    r = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        d, r[0] = r[0], i
        for j, y in enumerate(b, 1):
            d, r[j] = r[j], min(d + (x != y), r[j] + 1, r[j - 1] + 1)
    return r[-1]


def to_ink(x, dev):
    return 1 - torch.from_numpy(x).to(dev, non_blocking=True).float()[:, None] / 255


def tiny(x, scale):
    """The line as it looks when scanned at `scale` of its size: small, blurred, then enlarged again."""
    H, W = x.shape[2:]
    lo = F.interpolate(x, size=(max(8, round(H * scale)), max(8, round(W * scale))), mode="area")
    return F.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)


def gpu_temp():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], timeout=5))
    except Exception:
        return 0


class Evaluator:
    def __init__(s, chars, langs, dev, limit):
        s.chars, s.dev, s.langs = chars, dev, langs
        s.sets, s.guard, s.slack, s.forgotten = {}, {}, 0.004, {}
        for name in VALS:
            f = "old_scans_val" if name == "tiny" else name
            if os.path.exists(f"{DATA}/{f}.npz"):
                sp = Split(f)
                ids = np.arange(len(sp.text))
                if len(ids) > limit:
                    ids = np.sort(np.random.default_rng(0).choice(ids, limit, replace=False))
                s.sets[name] = (sp, ids[np.argsort(sp.w[ids], kind="stable")])

    @torch.no_grad()
    def run(s, net, bs=64):
        net.eval()
        out, by_lang = {}, {}
        for name, (sp, ids) in s.sets.items():
            err, tot = np.zeros(len(sp.langs)), np.zeros(len(sp.langs))
            for i in range(0, len(ids), bs):
                part = [(sp.crop(j), sp.text[j], sp.lang[j]) for j in ids[i:i + bs]]
                x, w = collate(part)
                x = to_ink(x, s.dev)
                if name == "tiny":
                    x = tiny(x, 0.42)
                q = net(x, torch.as_tensor(w, device=s.dev))[0].argmax(-1).cpu().numpy()
                for n, (_, t, l) in enumerate(part):
                    k = q[n, :w[n] // 4]
                    hyp = "".join(s.chars[c - 1] for p, c in enumerate(k) if c and (p == 0 or c != k[p - 1]))
                    err[l] += edit(hyp, t)
                    tot[l] += len(t)
            have = tot > 0
            out[name] = float((err[have] / tot[have]).mean())
            by_lang[name] = {sp.langs[l]: round(float(err[l] / tot[l]), 4) for l in np.flatnonzero(have)}
        ws = sum(VALS[n] for n in out)
        score = sum(VALS[n] * v for n, v in out.items()) / ws
        # Forgetting: a language (or a set of English lines, such as handwriting) that reads worse than the guard model costs extra.
        s.forgotten = {f"{n}/{l}": round(v - s.guard[n][l], 4) for n, r in by_lang.items() for l, v in r.items() if n in s.guard and l in s.guard[n] and v > s.guard[n][l] + s.slack}
        return score + 0.25 * sum(v - s.slack for v in s.forgotten.values()), out, by_lang

    def set_guard(s, path, slack=0.004):
        """Errors of the model at `path` on every set and language become the limits of later checkpoints."""
        k = torch.load(path, map_location="cpu", weights_only=False)
        net = model.Rec(model.Cfg(**k["cfg"]), len(k["chars"]) + 1, len(k["langs"])).to(s.dev)
        net.load_state_dict(k["net"])
        chars, s.chars = s.chars, k["chars"]
        _, sets, by_lang = s.run(net)
        s.chars, s.guard, s.slack = chars, by_lang, slack
        print("GUARD", json.dumps({n: round(v, 5) for n, v in sets.items()}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--sources", default=SOURCES)
    ap.add_argument("--total", type=float, default=12e6, help="training lines in the whole schedule")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-latent", type=float, default=1e-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warm-start", default="", help="copy every tensor whose name and shape match, on a fresh start")
    ap.add_argument("--anchor", type=float, default=0, help="weight of a KL term to the readings of the warm start; plain training otherwise undoes its RL gains")
    ap.add_argument("--guard", default="", help="checkpoint whose errors per set and language are the limits: more costs extra in the choice of best.pt")
    ap.add_argument("--freeze-bn", action="store_true", help="keep the BatchNorm statistics of the warm start, in training too, as the RL trainer does: batches of one "
                    "source have other statistics than the average, and a model tuned with fixed ones loses its gains")
    ap.add_argument("--ema", type=float, default=0, help="running average of the weights (0.999 = about 1000 steps); it is what gets checked and kept as best.pt, "
                    "because single states of 1-bit weights swing between the languages")
    ap.add_argument("--free", default="letters,latin,spaced,screen,receipt,joined", help="sources without the anchor (comma list of name parts): what the warm start cannot read yet")
    ap.add_argument("--amp", choices=["no", "fp16", "bf16"], default="no")
    ap.add_argument("--every", type=float, default=64e3, help="lines between validations")
    ap.add_argument("--save-minutes", type=float, default=10)
    ap.add_argument("--minutes", type=float, default=0, help="stop cleanly after this time")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing and tests)")
    ap.add_argument("--val-limit", type=int, default=1300)
    ap.add_argument("--max-temp", type=int, default=0, help="pause above this GPU temperature")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev, t_start = a.device, time.time()
    os.makedirs(a.ckpt, exist_ok=True)
    last = f"{a.ckpt}/last.pt"
    k = torch.load(last, map_location="cpu", weights_only=False) if os.path.exists(last) else None

    mix = Mix(a.sources)
    ws = torch.load(a.warm_start, map_location="cpu", weights_only=False) if a.warm_start and not k else {}
    chars = k["chars"] if k else mix.chars()
    if set(chars) <= set(ws.get("chars", [])):  # keep the output layer of the warm start
        chars = ws["chars"]
    langs = max((s[0].langs for s in mix.src), key=len)  # English-only sets list one language
    assert all(s[0].langs == langs[:len(s[0].langs)] for s in mix.src), "the sources number their languages differently"
    idx = {c: i + 1 for i, c in enumerate(chars)}
    missing = set(mix.chars()) - set(chars)
    assert not missing, f"characters outside the checkpoint's alphabet: {sorted(missing)[:20]}"
    if k:
        cfg = {n: v for n, v in k["cfg"].items()}
    else:
        cfg = dict(w="ste", mixer="retnet", abits=8, C2=64, C3=128, D=384, L=6, heads=6)
        cfg.update({n: (v if n in ("w", "mixer") else int(v)) for n, v in (x.split("=") for x in a.set)})
    c = model.Cfg(**cfg)
    torch.manual_seed(a.seed)
    net = model.Rec(c, len(chars) + 1, len(langs)).to(dev)
    opts, _ = make(net, "adam", a.lr, a.lr_latent)
    base = [[g["lr"] for g in o.param_groups] for o in opts]
    step, seen, run, best, seen0 = 0, 0, None, 9.0, 0
    if k:
        net.load_state_dict(k["net"])
        for o, s in zip(opts, k.get("opts", [])):
            o.load_state_dict(s)
        step, seen, run, best = k["step"], k["seen"], k["run"], k["best"]
        if "opts" not in k:  # weights copied by colab_watch.sh: warm the optimizers up again
            seen0 = seen
        print(f"resumed: step {step}, {seen / 1e6:.2f}M of {a.total / 1e6:.1f}M lines", flush=True)
    elif a.warm_start:
        old, new = ws["net"], net.state_dict()
        hit = [n for n, v in old.items() if n in new and new[n].shape == v.shape]
        new.update({n: old[n] for n in hit})
        net.load_state_dict(new)
        print(f"warm start: {len(hit)} of {len(new)} tensors copied", flush=True)
    avg = None
    if a.ema:
        assert a.freeze_bn, "the average would need BatchNorm statistics of its own"
        avg = {n: v.detach().clone().float() for n, v in net.named_parameters()}
        if k and "avg" in k: avg = {n: v.to(dev) for n, v in k["avg"].items()}
    ref = None
    if a.anchor:
        rk = ws or torch.load(a.warm_start, map_location="cpu", weights_only=False)
        assert rk["chars"] == chars, "the anchor needs the alphabet of the warm start"
        ref = model.Rec(model.Cfg(**rk["cfg"]), len(chars) + 1, len(langs)).to(dev).eval()
        ref.load_state_dict(rk["net"])
        for p in ref.parameters(): p.requires_grad_(False)
    print(json.dumps(dict(cfg=vars(c), chars=len(chars), params=sum(p.numel() for p in net.parameters()), backend=model.BACKEND,
                          sources=a.sources, bs=a.bs, amp=a.amp)), flush=True)

    ev = Evaluator(chars, langs, dev, a.val_limit)
    if a.guard: ev.set_guard(a.guard)
    if k and k.get("vals", sorted(ev.sets)) != sorted(ev.sets):
        best = 9.0  # scores over other validation sets do not compare
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp == "fp16")
    amp_type = dict(fp16=torch.float16, bf16=torch.bfloat16).get(a.amp)

    def make_batch(st):
        rng = np.random.default_rng([a.seed, st, a.bs])
        lines, name = mix.lines(rng, a.bs)
        x, w = collate(lines)
        y = torch.tensor([idx[ch] for _, t, _ in lines for ch in t])
        yl = torch.tensor([len(t) for _, t, _ in lines])
        return x, w, y, yl, torch.tensor([int(l) for _, _, l in lines]), name, rng

    def prefetch(first):
        """Batches are made in threads (NumPy releases the interpreter lock while copying)."""
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            q, n = deque(), first
            while True:
                while len(q) < 2 * a.workers + 1:
                    q.append(ex.submit(make_batch, n))
                    n += 1
                yield q.popleft().result()

    def augmented(x, w, name, rng):
        """The line with fresh damage, and whether the reference model is a fair teacher for it."""
        r = rng.random()
        if "screen" in name:  # damaged when they were made
            return augment.mild(augment.geometry(x, w).clamp(0, 1) if r < 0.4 else x), False
        if "cursive" in name or "letters" in name:
            return (augment.screen(x, w, 0.38 if any(q in name for q in ("mozhi", "13", "indic")) else 0.25), False) if r < 0.08 else (augment.strong(x, w), True) if r < 0.58 else (augment.mild(x), True)
        if r < 0.16:
            return augment.screen(x, w, 0.38 if any(q in name for q in ("mozhi", "13", "indic")) else 0.25), False
        if r < 0.28:
            return augment.mild(tiny(x, float(rng.uniform(0.32, 0.7)))).clamp(0, 1), True
        return (augment.strong(x, w) if r < 0.60 else augment.mild(x)), True

    def set_bn():
        """BatchNorm statistics from 40 fixed training batches, as the exporter needs them."""
        if a.freeze_bn: return
        bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        old = [m.momentum for m in bns]
        net.train()
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        rs = torch.get_rng_state(), torch.cuda.get_rng_state() if dev == "cuda" else None
        torch.manual_seed(1)
        with torch.no_grad():
            for i in range(40):
                x, w, _, _, _, name, rng = make_batch(10 ** 9 + i)
                w = torch.as_tensor(w, device=dev)
                net(augment.mild(to_ink(x, dev)), w)
        torch.set_rng_state(rs[0])
        if rs[1] is not None:
            torch.cuda.set_rng_state(rs[1])
        for m, o in zip(bns, old):
            m.momentum = o

    def save(name):
        f = f"{a.ckpt}/{name}"
        if not all(torch.isfinite(p).all() for p in net.parameters()):  # never replace a good checkpoint by a broken one
            raise SystemExit(f"weights are not finite at step {step}; {name} was not written")
        torch.save(dict(step=step, seen=seen, run=run, best=best, net=net.state_dict(), opts=[o.state_dict() for o in opts], **(dict(avg=avg) if avg and name == "last.pt" else {}),
                        cfg=vars(c), chars=chars, langs=langs, sources=a.sources, total=a.total, vals=sorted(ev.sets)), f + ".tmp")
        os.replace(f + ".tmp", f)

    def validate():
        nonlocal best
        set_bn()
        own = {n: v.detach().clone() for n, v in net.named_parameters()} if avg else None
        def put(weights):
            with torch.no_grad():
                for n, v in net.named_parameters(): v.copy_(weights[n])
        if avg: put(avg)
        score, sets, by_lang = ev.run(net)
        if score < best:
            best = score
            save("best.pt")  # with the average as its weights
        if avg: put(own)
        rec = dict(step=step, seen=seen, loss=round(run or 0, 4), score=round(score, 5), **{n: round(v, 5) for n, v in sets.items()}, forgotten=ev.forgotten,
                   by_lang=by_lang, minutes=round((time.time() - t_start) / 60, 1))
        with open(f"{a.ckpt}/val.jsonl", "a") as fv:
            fv.write(json.dumps(rec) + "\n")
        print("VAL", json.dumps({n: v for n, v in rec.items() if n != "by_lang"}), flush=True)
        train_mode()

    def train_mode():
        net.train()
        if a.freeze_bn:
            for m in net.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()

    train_mode()
    bad = skipped = 0
    t0, s0, t_save, next_val = time.time(), step, time.time(), (seen // a.every + 1) * a.every
    for x, w, y, yl, lg, name, rng in prefetch(step):
        if seen >= a.total:
            break
        f = min(1.0, (seen - seen0 + a.bs) / (300 * a.bs + 8000)) * 0.5 * (1 + math.cos(math.pi * min(1.0, seen / a.total))) + 1e-3
        for o, b in zip(opts, base):
            for g, l in zip(o.param_groups, b):
                g["lr"] = l * f
        torch.manual_seed(a.seed * 1000003 + step)
        x, w = to_ink(x, dev), torch.as_tensor(w, device=dev)
        x, fair = augmented(x, w, name, rng)
        with torch.autocast("cuda", amp_type, enabled=amp_type is not None):
            out, sc = net(x, w)
        lp = out.float().log_softmax(-1)
        loss = F.ctc_loss(lp.transpose(0, 1), y.to(dev), w // 4, yl.to(dev), zero_infinity=True)
        loss = loss + 0.2 * F.cross_entropy(sc.float(), lg.to(dev))
        if ref is not None and fair and not any(n in name for n in a.free.split(",")):
            with torch.no_grad(), torch.autocast("cuda", amp_type, enabled=amp_type is not None):
                want = ref(x, w)[0]
            want = want.float().log_softmax(-1)
            on = (torch.arange(lp.shape[1], device=dev)[None] < (w // 4)[:, None]).float()
            loss = loss + a.anchor * (((want.exp() * (want - lp)).sum(-1)) * on).sum() / on.sum()
        for o in opts:
            o.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        for o in opts:
            scaler.unscale_(o)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        if torch.isfinite(norm):
            for o in opts:
                scaler.step(o)
        else:  # skip for every optimizer: clipping by a non-finite norm has spoiled all gradients, not only the overflown
            skipped += 1
            if not scaler.is_enabled():
                print(f"step {step}: gradient is not finite, skipped", flush=True)
        scaler.update()
        step, seen = step + 1, seen + a.bs
        if avg:
            with torch.no_grad():
                names, now = zip(*net.named_parameters())
                torch._foreach_lerp_([avg[n] for n in names], [v.detach().float() for v in now], 1 - a.ema)
        if step % 20 == 0 or run is None:
            v = loss.item()
            bad = 0 if math.isfinite(v) else bad + 1  # half precision may overflow once; the scaler skips that step
            assert bad < 5, "loss stays non-finite"
            if not bad:
                run = v if run is None else 0.9 * run + 0.1 * v
        if step % 200 == 0:
            r = (step - s0) / (time.time() - t0)
            print(f"step {step} | {seen / 1e6:.3f}M lines | loss {run or 0:.4f} | {r * a.bs:.0f} lines/s | "
                  f"{(a.total - seen) / (r * a.bs) / 3600:.1f} h left | {skipped} skipped", flush=True)
            while a.max_temp and gpu_temp() > a.max_temp:
                time.sleep(5)
        if seen >= next_val:
            next_val += a.every
            validate()
        if time.time() - t_save > 60 * a.save_minutes:
            save("last.pt")
            t_save = time.time()
        if (a.minutes and time.time() - t_start > 60 * a.minutes) or (a.max_steps and step - s0 >= a.max_steps):
            break
    if not a.max_steps or seen >= a.total:
        validate()
    save("last.pt")
    if seen >= a.total:
        save("final.pt")
    print(f"stopped at step {step}, {seen} of {a.total:.0f} lines", flush=True)


if __name__ == "__main__":
    main()
