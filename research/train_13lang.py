"""Train a 13-language 1-bit RetNet recognizer on research/data/{train13,val13}.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/train_13lang.py --ckpt research/full/retnet_13lang \
      --steps 40000 --every 2000 --set mixer=retnet opt=adam abits=8 D=128 lr=2e-3 lrL=1e-1
"""
import argparse, collections, copy, difflib, math, os, subprocess, time, unicodedata
import numpy as np, torch, torch.nn.functional as F
from model import Cfg, Rec, cost
from augment import mild, strong
from optim import make

HERE = os.path.dirname(os.path.abspath(__file__))


def gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, timeout=3
        ).decode().strip()
        return int(out.splitlines()[0])
    except Exception:
        return 0


def thermal_guard(hi=93, lo=80):
    t = gpu_temp()
    if t >= hi:
        print(f"  [THERMAL GUARD] GPU {t}C >= {hi}C, cooling to <= {lo}C...", flush=True)
        while t > lo:
            time.sleep(8)
            t = gpu_temp()
        print(f"  [THERMAL GUARD] Resumed at {t}C", flush=True)


def load13(split):
    z = np.load(f"{HERE}/data/{split}.npz", allow_pickle=True)
    if os.path.exists(f"{HERE}/data/{split}.bin"):
        px = np.memmap(f"{HERE}/data/{split}.bin", np.uint8, "r").reshape(-1, 32).T
    else:
        px = z["px"]
    langs = [str(x) for x in z["langs"]]
    return px, z["off"], [unicodedata.normalize("NFC", str(t)) for t in z["text"]], z["lang"].astype(np.int64), langs


def edit(a, b):
    r = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        d, r[0] = r[0], i
        for j, y in enumerate(b, 1):
            d, r[j] = r[j], min(d + (x != y), r[j] + 1, r[j - 1] + 1)
    return r[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="retnet_13lang")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--train-split", default="train13")
    ap.add_argument("--extra-splits", default="", help="Comma-separated split:prob pairs, e.g. inline_math:0.2,mozhi_train:0.35")
    ap.add_argument("--warm-start", default="", help="Optional .pt checkpoint to warm-start backbone + matching CTC rows")
    ap.add_argument("--val-split", default="val13")
    ap.add_argument("--strong-prob", type=float, default=0.15, help="Fraction of batches with strong scan augmentation")
    ap.add_argument("--freeze-bn", action="store_true", help="Freeze BatchNorm running stats when fine-tuning")
    ap.add_argument("--kl-anchor", type=float, default=0.0, help="KL weight to warm-start teacher on non-cursive batches")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    kv = dict(x.split("=") for x in a.set)
    opt, lr, lrL = kv.pop("opt", "adam"), float(kv.pop("lr", 2e-3)), float(kv.pop("lrL", 1e-1))
    kv.setdefault("abits", "8")
    kv.setdefault("w", "ste")
    kw = {k: (v if k in ("w", "mixer") else int(v)) for k, v in kv.items()}

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = a.device

    px, off, text, lang, langs = load13(a.train_split)
    extras = []
    char_set = set("".join(text))
    if a.extra_splits:
        for spec in a.extra_splits.split(","):
            if not spec.strip(): continue
            sp_name, sp_prob = spec.split(":")
            epx, eoff, etxt, elg, _ = load13(sp_name.strip())
            char_set.update("".join(etxt))
            ew_ord = np.argsort(np.diff(eoff))
            extras.append((sp_name.strip(), float(sp_prob), epx, eoff, etxt, elg, ew_ord))
            print(f"Loaded extra split {sp_name.strip()}: N={len(etxt)}, prob={float(sp_prob):.2f}", flush=True)
    chars = sorted(char_set)
    idx = {ch: i + 1 for i, ch in enumerate(chars)}
    nc, nl = len(chars) + 1, len(langs)

    c = Cfg(**kw)
    macs, by = cost(c, nc, nl)
    net = Rec(c, nc, nl).to(dev)
    opts, sampler = make(net, opt, lr, lrL)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]
    w_all = np.diff(off)
    print(f"13-lang Rec: langs={nl} ({','.join(langs)}), chars={len(chars)}, D={c.D}, abits={c.abits}, ~{by/1024:.1f} KB, {macs/1e6:.1f}M cost", flush=True)

    def batch(ids, P, O, aug_mode):
        W = int(max(O[i + 1] - O[i] for i in ids) + 3) // 4 * 4
        x = np.full((len(ids), 32, W), 255, np.uint8)
        for n, i in enumerate(ids):
            x[n, :, :O[i + 1] - O[i]] = P[:, O[i]:O[i + 1]]
        x = 1 - torch.from_numpy(x).to(dev).float()[:, None] / 255
        w = torch.tensor([int(O[i + 1] - O[i]) for i in ids], device=dev)
        if aug_mode == "mild":
            x = mild(x)
        elif aug_mode == "strong":
            x = strong(x, w)
        return x, w

    pxv, offv, txv, lgv, _ = load13(a.val_split)
    o2 = np.argsort(np.diff(offv))
    has_osv = os.path.exists(f"{HERE}/data/old_scans_val.npz")
    if has_osv:
        px_osv, off_osv, tx_osv, _, _ = load13("old_scans_val")
        o_osv = np.argsort(np.diff(off_osv))
    has_curv = os.path.exists(f"{HERE}/data/cursive_val.npz")
    if has_curv:
        px_cv, off_cv, tx_cv, _, _ = load13("cursive_val")
        o_cv = np.argsort(np.diff(off_cv))

    def log_confusions(step_num, pairs, tag):
        cnt = collections.Counter()
        for ref, hyp in pairs:
            sm = difflib.SequenceMatcher(None, ref, hyp)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op == "replace":
                    for rc, hc in zip(ref[i1:i2], hyp[j1:j2]):
                        if rc != hc: cnt[f"{rc}->{hc}"] += 1
                elif op == "delete":
                    for rc in ref[i1:i2]: cnt[f"DEL({rc})"] += 1
                elif op == "insert":
                    for hc in hyp[j1:j2]: cnt[f"INS({hc})"] += 1
        top = ", ".join(f"{k}:{v}" for k, v in cnt.most_common(12))
        line = f"[{tag} @{step_num}] top_errors: {top}"
        print("  " + line, flush=True)
        os.makedirs(a.ckpt, exist_ok=True)
        with open(f"{a.ckpt}/confusions.log", "a") as fc:
            fc.write(line + "\n")

    def eval_split_en(px_s, off_s, tx_s, o_s):
        s_err = s_tot = s_em = 0
        pairs = []
        with torch.no_grad():
            for i in range(0, len(o_s), 64):
                ids = o_s[i:i + 64]
                x, w = batch(ids, px_s, off_s, "none")
                out = net(x, w)[0].argmax(-1).cpu().numpy()
                for n, j in enumerate(ids):
                    q = out[n, :int(w[n]) // 4]
                    q = [k for p, k in enumerate(q) if k and (p == 0 or k != q[p - 1])]
                    hyp = "".join(chars[k - 1] for k in q)
                    e = edit(hyp, tx_s[j])
                    s_err += e
                    s_tot += len(tx_s[j])
                    if e == 0: s_em += 1
                    pairs.append((tx_s[j], hyp))
        return s_err / max(s_tot, 1), s_em / max(len(tx_s), 1), pairs

    def evaluate(step_num=0):
        if not a.freeze_bn:
            bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
            old = [m.momentum for m in bns]
            net.train()
            for m in bns:
                m.reset_running_stats()
                m.momentum = None
            er = np.random.default_rng(1)
            with torch.no_grad():
                for bn_i in range(30):
                    if extras and bn_i % 2 == 1:
                        _, _, epx, eoff, etxt, _, _ = extras[bn_i % len(extras)]
                        net(*batch(er.choice(len(etxt), a.bs), epx, eoff, "mild"))
                    else:
                        net(*batch(er.choice(len(text), a.bs), px, off, "mild"))
            for m, o in zip(bns, old):
                m.momentum = o
        net.eval()
        err = np.zeros(nl)
        tot = np.zeros(nl)
        en_pairs = []
        with torch.no_grad():
            for i in range(0, len(o2), 64):
                ids = o2[i:i + 64]
                x, w = batch(ids, pxv, offv, "none")
                out = net(x, w)[0].argmax(-1).cpu().numpy()
                for n, j in enumerate(ids):
                    q = out[n, :int(w[n]) // 4]
                    q = [k for p, k in enumerate(q) if k and (p == 0 or k != q[p - 1])]
                    hyp = "".join(chars[k - 1] for k in q)
                    err[lgv[j]] += edit(hyp, txv[j])
                    tot[lgv[j]] += len(txv[j])
                    if lgv[j] == 0:
                        en_pairs.append((txv[j], hyp))
        os_cer = cur_cer = None
        if has_osv and step_num > 0:
            os_cer, os_em, os_pairs = eval_split_en(px_osv, off_osv, tx_osv, o_osv)
            print(f"  [OLD_SCANS_VAL @{step_num}] cer={os_cer:.4f} em={os_em:.4f}", flush=True)
            log_confusions(step_num, os_pairs, "old_scans")
        if has_curv and step_num > 0:
            cur_cer, cur_em, cur_pairs = eval_split_en(px_cv, off_cv, tx_cv, o_cv)
            print(f"  [CURSIVE_VAL @{step_num}] cer={cur_cer:.4f} em={cur_em:.4f}", flush=True)
            log_confusions(step_num, cur_pairs, "cursive")
        if step_num > 0 and en_pairs:
            log_confusions(step_num, en_pairs, "val13_en")
        return err / np.maximum(tot, 1), os_cer, cur_cer

    def save(st, fname="last.pt", cer=None):
        os.makedirs(a.ckpt, exist_ok=True)
        f = f"{a.ckpt}/{fname}"
        payload = dict(step=st, run=run, net=net.state_dict(), opts=[o.state_dict() for o in opts],
                       cfg=vars(c), chars=chars, langs=langs, set=a.set,
                       rng=rng.bit_generator.state, trng=torch.get_rng_state(), left=left)
        if cer is not None:
            payload["cer"] = float(cer)
        torch.save(payload, f + ".tmp")
        os.replace(f + ".tmp", f)

    t0 = time.time()
    run = 0.0
    left = []
    start = 0
    best_cer = 9.0
    best_joint = 9.0
    if os.path.exists(f"{a.ckpt}/last.pt"):
        k = torch.load(f"{a.ckpt}/last.pt", map_location=dev, weights_only=False)
        assert k["chars"] == chars
        net.load_state_dict(k["net"])
        [o.load_state_dict(z) for o, z in zip(opts, k["opts"])]
        for o, b in zip(opts, base_lr):
            for g, l in zip(o.param_groups, b):
                g["lr"] = l
        start, run, left = k["step"], k["run"], k["left"]
        rng.bit_generator.state = k["rng"]
        torch.set_rng_state(k["trng"].cpu())
        print("resumed at", start, flush=True)
    elif a.warm_start and os.path.exists(a.warm_start):
        k = torch.load(a.warm_start, map_location=dev, weights_only=False)
        old_sd = k["net"]
        new_sd = net.state_dict()
        loaded = 0
        for name, param in old_sd.items():
            if name in new_sd and new_sd[name].shape == param.shape:
                new_sd[name].copy_(param)
                loaded += 1
        # Map matching CTC head rows (blank=0 + every shared char)
        old_chars = k["chars"]
        if "head.weight" in old_sd and "head.weight" in new_sd:
            new_sd["head.weight"][0].copy_(old_sd["head.weight"][0])
            if "head.bias" in old_sd and "head.bias" in new_sd:
                new_sd["head.bias"][0].copy_(old_sd["head.bias"][0])
            mapped = 0
            for oi, ch in enumerate(old_chars):
                ni = idx.get(ch)
                if ni is not None:
                    new_sd["head.weight"][ni].copy_(old_sd["head.weight"][oi + 1])
                    if "head.bias" in old_sd and "head.bias" in new_sd:
                        new_sd["head.bias"][ni].copy_(old_sd["head.bias"][oi + 1])
                    mapped += 1
            print(f"Warm-started from {a.warm_start}: {loaded} tensors + {mapped}/{len(chars)} CTC chars mapped", flush=True)
        net.load_state_dict(new_sd)

    ref_net = None
    if a.kl_anchor > 0.0 and a.warm_start and os.path.exists(a.warm_start):
        ref_net = copy.deepcopy(net).to(dev)
        for p in ref_net.parameters():
            p.requires_grad_(False)
        ref_net.eval()

    net.train()
    for st in range(start, a.steps):
        if a.freeze_bn:
            for m in net.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        if st > start and st % 100 == 0:
            thermal_guard()
        f = min(1, (st + 1) / 200) * 0.5 * (1 + math.cos(math.pi * st / a.steps)) + 1e-3
        for o, b in zip(opts, base_lr):
            for g, l in zip(o.param_groups, b):
                g["lr"] = l * f

        # Pick main split or one of the extra splits (inline_math / mozhi_train)
        pick_r = rng.random()
        acc_p = 0.0
        chosen_extra = None
        for ex in extras:
            acc_p += ex[1]
            if pick_r < acc_p:
                chosen_extra = ex
                break

        aug_mode = "strong" if rng.random() < a.strong_prob else "mild"
        chosen_name = a.train_split
        if chosen_extra is not None:
            chosen_name, _, epx, eoff, etxt, elg, ew_ord = chosen_extra
            # Bucketed sample along width-sorted index for tight padding
            c_i = int(rng.integers(0, len(ew_ord)))
            lo = max(0, c_i - 400)
            hi = min(len(ew_ord), c_i + 400)
            ids = ew_ord[rng.integers(lo, hi, size=a.bs)]
            x, w = batch(ids, epx, eoff, aug_mode)
            y = torch.tensor([idx[ch] for i in ids for ch in etxt[i]])
            yl = torch.tensor([len(etxt[i]) for i in ids])
            lg_t = torch.as_tensor(elg[ids]).to(dev)
        else:
            if not left:
                perm = rng.permutation(len(text))
                left = [q[i:i + a.bs] for q in (p[np.argsort(w_all[p])] for p in np.array_split(perm, max(1, len(perm) // (a.bs * 20))))
                        for i in range(0, len(q) - a.bs + 1, a.bs)]
                rng.shuffle(left)
            ids = left.pop()
            x, w = batch(ids, px, off, aug_mode)
            y = torch.tensor([idx[ch] for i in ids for ch in text[i]])
            yl = torch.tensor([len(text[i]) for i in ids])
            lg_t = torch.as_tensor(lang[ids]).to(dev)
        if sampler:
            sampler.sample()
        out, sc = net(x, w)
        lp = out.float().log_softmax(-1)
        loss = F.ctc_loss(lp.transpose(0, 1), y.to(dev), w // 4, yl.to(dev), zero_infinity=True)
        loss = loss + 0.2 * F.cross_entropy(sc, lg_t)
        if ref_net is not None and chosen_name != "cursive_train":
            with torch.no_grad():
                ref_out, _ = ref_net(x, w)
                ref_lp = ref_out.float().log_softmax(-1)
            valid_t = (w // 4).clamp_min(1)
            t_mask = (torch.arange(lp.shape[1], device=dev)[None, :] < valid_t[:, None]).float()
            kl = (lp.exp() * (lp - ref_lp)).sum(dim=-1)
            loss = loss + a.kl_anchor * (kl * t_mask).sum() / t_mask.sum().clamp_min(1.0)
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            raise SystemExit("loss is not finite")
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        for o in opts:
            o.step()
        run = loss.item() if st == 0 else 0.98 * run + 0.02 * loss.item()
        if (st + 1) % a.every == 0:
            v, os_cer, cur_cer = evaluate(st + 1)
            mean_cer = float(v.mean())
            save(st + 1, "last.pt", mean_cer)
            if mean_cer < best_cer:
                best_cer = mean_cer
                save(st + 1, "best.pt", mean_cer)
            joint = 0.50 * mean_cer + 0.25 * (os_cer if os_cer is not None else mean_cer) + 0.25 * (cur_cer if cur_cer is not None else mean_cer)
            if joint < best_joint:
                best_joint = joint
                save(st + 1, "best_joint.pt", joint)
            net.train()
            print(f"VAL {st + 1} cer {mean_cer:.4f} joint {joint:.4f} " + " ".join(f"{lg}:{q:.4f}" for lg, q in zip(langs, v)), flush=True)
            with open(f"{a.ckpt}/val.tsv", "a") as fv:
                fv.write("\t".join([str(st + 1), f"{run:.4f}", f"{mean_cer:.4f}"] + [f"{q:.4f}" for q in v]) + "\n")
        if st % 100 == 0:
            print(st, f"{run:.3f} {time.time() - t0:.0f}s", flush=True)

    cer, _, _ = evaluate()
    save(a.steps, "final.pt", float(cer.mean()))
    print(f"FINAL cer {cer.mean():.4f} " + " ".join(f"{lg}:{q:.4f}" for lg, q in zip(langs, cer)), flush=True)


if __name__ == "__main__":
    main()
