"""BiMathNet v3 (D=384, L=6, W_max=576) Local PC Training:
  Stage 1 (SFT + 0.15x KL Anchor): wide UniMER (W<=576) + vintage integrals + math_train
  Stage 2 (Multi-Domain GRPO + 0.15x KL Anchor): direct discrete LaTeX + scan reward

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/train_math_v3.py --stage sft --steps 3200
  ~/anaconda3/envs/starkml/bin/python -u research/train_math_v3.py --stage grpo --steps 600
"""
import argparse, copy, math, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from math_net import BiMathNet
from optim import make
from train_13lang import edit, gpu_temp, thermal_guard
from train_math import augment_math
from train_grpo_math import canon_latex, degrade_old_scan_math, detok, has_loop

PAD, BOS, EOS = 0, 1, 2
W_MAX = 576
LATEX_RE = re.compile(r"\\[a-zA-Z]+|\\[^a-zA-Z\s]|[^\s]")


def load_math_mapped(prefix: str, v2i: dict):
    z = np.load(f"{HERE}/data/{prefix}.npz", allow_pickle=True)
    H = int(z["H"])
    px = np.memmap(f"{HERE}/data/{prefix}.bin", np.uint8, "r").reshape(-1, H).T
    off = z["off"]
    texts = [str(t) for t in z["text"]]
    src_vocab = [str(v) for v in z["vocab"]]
    if len(src_vocab) == len(v2i) and all(v2i.get(t, -1) == i for i, t in enumerate(src_vocab)):
        return px, off, z["tok_off"], z["toks"], texts, np.arange(len(texts)), H

    # Re-map 420-vocab math_train/val cleanly to 512-vocab IDs and drop any OOV items
    remap = np.array([v2i.get(t, -1) for t in src_vocab], dtype=np.int32)
    tk_src = z["toks"]
    to_src = z["tok_off"]
    new_toks, new_to, keep = [], [0], []
    for i in range(len(texts)):
        sl = remap[tk_src[to_src[i]:to_src[i + 1]]]
        if len(sl) >= 4 and len(sl) <= 130 and (sl >= 0).all():
            new_toks.extend(sl.tolist())
            new_to.append(len(new_toks))
            keep.append(i)
        else:
            new_to.append(new_to[-1])
    return px, off, np.asarray(new_to, np.int64), np.asarray(new_toks, np.int16), texts, np.asarray(keep, np.int64), H


def make_batch(ids, px, off, tok_off, toks, H, dev, w_max=W_MAX, aug=False, old_scan_p=0.0, gen=None):
    ws = [min(w_max, int(off[i + 1] - off[i])) for i in ids]
    W = min(w_max, max(32, ((max(ws) + 7) // 8) * 8))
    arr = np.full((len(ids), H, W), 255, dtype=np.uint8)
    for n, i in enumerate(ids):
        cw = min(W, int(off[i + 1] - off[i]))
        arr[n, :, :cw] = px[:, off[i]:off[i] + cw]
    x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
    if old_scan_p > 0.0:
        for b in range(len(ids)):
            r = float(torch.rand(1, generator=gen).item()) if gen is not None else float(np.random.random())
            if r < old_scan_p:
                x[b:b + 1] = degrade_old_scan_math(x[b:b + 1], gen=gen)
    elif aug:
        x = augment_math(x)

    tlens = [int(tok_off[i + 1] - tok_off[i]) for i in ids]
    T = max(tlens) + 1
    yin = np.full((len(ids), T), PAD, dtype=np.int64)
    yout = np.full((len(ids), T), PAD, dtype=np.int64)
    for n, i in enumerate(ids):
        seq = toks[tok_off[i]:tok_off[i + 1]]
        L_s = len(seq)
        yin[n, 0] = BOS
        yin[n, 1:1 + L_s] = seq
        yout[n, :L_s] = seq
        yout[n, L_s] = EOS
    return x, torch.tensor(ws, device=dev, dtype=torch.long), torch.from_numpy(yin).to(dev), torch.from_numpy(yout).to(dev)


@torch.no_grad()
def eval_split(net, px, off, tok_off, toks, texts, keep_ids, H, vocab, dev, n_eval=80, degraded=False):
    net.eval()
    lens = np.array([len(texts[i]) for i in keep_ids])
    sel = keep_ids[np.where((lens >= 6) & (lens <= 125))[0][:n_eval]]
    gen = torch.Generator().manual_seed(12345) if degraded else None
    err = tot = exact = cem = loops = 0
    for i in range(0, len(sel), 16):
        ids = sel[i:i + 16]
        x, w, _, _ = make_batch(
            ids, px, off, tok_off, toks, H, dev, w_max=W_MAX,
            aug=False, old_scan_p=(1.0 if degraded else 0.0), gen=gen)
        out = net.greedy_decode(x, w, bos_id=BOS, eos_id=EOS, max_len=84).cpu().numpy()
        for n, j in enumerate(ids):
            hyp = detok(out[n], vocab)
            ref = texts[j].replace(" ", "")
            e = edit(hyp.replace(" ", ""), ref)
            err += e
            tot += max(1, len(ref))
            if e == 0:
                exact += 1
            if edit(canon_latex(hyp), canon_latex(texts[j])) == 0:
                cem += 1
            if has_loop(hyp):
                loops += 1
    net.train()
    return err / max(1, tot), exact / max(1, len(sel)), cem / max(1, len(sel)), loops


def evaluate_all(net, vals, H, vocab, dev):
    res = {}
    for name, (px, off, to, tk, tx, kp, deg) in vals.items():
        res[name] = eval_split(net, px, off, to, tk, tx, kp, H, vocab, dev, n_eval=80, degraded=deg)
    return res


def format_eval(res):
    parts = []
    for k, (cer, em, cem, lp) in res.items():
        parts.append(f"{k}:CER={cer*100:.2f}%/cEM={cem*100:.1f}%")
    return " | ".join(parts)


def run_sft(args, net, ref_net, trains, vals, H, vocab, dev):
    # Mild LR so W1A8 encoder adapts to W=576 + vintage scans while KL-anchored decoder keeps v2 precision
    lat = [p for p in net.parameters() if getattr(p, "_ste", False)]
    lat_ids = set(map(id, lat))
    real = [p for p in net.parameters() if id(p) not in lat_ids]
    opt = torch.optim.AdamW([
        {"params": real, "lr": args.lr, "weight_decay": 1e-4},
        {"params": lat, "lr": args.lrL, "weight_decay": 0.0},
    ])

    os.makedirs(args.out_dir, exist_ok=True)
    res0 = evaluate_all(net, vals, H, vocab, dev)
    print(f"[BEFORE SFT] {format_eval(res0)}", flush=True)
    best_score = sum(r[0] for r in res0.values()) / len(res0)

    rng = np.random.default_rng(7)
    names = list(trains.keys())
    weights = np.array([trains[k][6] for k in names], dtype=np.float64)
    weights /= weights.sum()
    t0 = time.time()
    run_loss = 0.0

    for st in range(1, args.steps + 1):
        net.train()
        # Freeze Stem + Encoder BN running stats like stable Stage 1 cursive SFT
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

        f = min(1.0, st / 150.0) * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / args.steps)) + 0.05
        opt.param_groups[0]["lr"] = args.lr * f
        opt.param_groups[1]["lr"] = args.lrL * f

        sp = rng.choice(names, p=weights)
        px, off, to, tk, tx, kp, _, osp, use_aug = trains[sp]
        # Sample clean vs scan dynamically (math split is clean when osp_step == 0)
        osp_step = osp if rng.random() < 0.5 else 0.0
        ids = rng.choice(kp, size=args.bs, replace=False)
        x, w, yin, yout = make_batch(ids, px, off, to, tk, H, dev, w_max=W_MAX,
                                     aug=(use_aug and rng.random() < 0.70), old_scan_p=osp_step)
        logits = net(x, yin, w)
        ce = F.cross_entropy(logits.reshape(-1, len(vocab)), yout.reshape(-1), ignore_index=PAD)

        # KL anchor ONLY on clean math_train where ref_net (v2_grpo) is strong; never anchor UniMER to v2's 183% OOD logits
        if args.kl_anchor > 0.0 and sp == "math" and osp_step == 0.0:
            with torch.no_grad():
                r_lp = F.log_softmax(ref_net(x, yin, w), dim=-1)
            lp = F.log_softmax(logits, dim=-1)
            mask = (yout != PAD).float()
            kl = ((lp.exp() * (lp - r_lp)).sum(-1) * mask).sum() / mask.sum().clamp_min(1.0)
            loss = ce + args.kl_anchor * kl
        else:
            loss = ce

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        with torch.no_grad():
            for p in lat:
                p.clamp_(-1.0, 1.0)

        run_loss = float(loss.item()) if st == 1 else 0.96 * run_loss + 0.04 * float(loss.item())
        if st % 100 == 0:
            sps = st / max(time.time() - t0, 1e-3)
            print(f"  [SFT step {st:4d}/{args.steps}] loss={run_loss:.4f} | {sps:.2f} st/s | GPU {gpu_temp()}C", flush=True)
        if st % 150 == 0:
            thermal_guard(93, 80)

        if st % args.every == 0 or st == args.steps:
            res = evaluate_all(net, vals, H, vocab, dev)
            score = sum(r[0] for r in res.values()) / len(res)
            mark = ""
            if score < best_score:
                best_score = score
                torch.save(dict(step=st, D=net.D, L=net.L, heads=net.heads, W_max=W_MAX,
                                vocab=vocab, net={k: v.cpu() for k, v in net.state_dict().items()},
                                joint_cer=score),
                           f"{args.out_dir}/best_sft.pt")
                mark = " [NEW BEST]"
            torch.save(dict(step=st, D=net.D, L=net.L, heads=net.heads, W_max=W_MAX,
                            vocab=vocab, net={k: v.cpu() for k, v in net.state_dict().items()}),
                       f"{args.out_dir}/last_sft.pt")
            print(f"[SFT @{st:4d}/{args.steps}] loss={run_loss:.4f} joint={score*100:.2f}% | {format_eval(res)} | {time.time()-t0:.0f}s | GPU {gpu_temp()}C{mark}", flush=True)


def run_grpo(args, net, ref_net, trains, vals, H, vocab, dev):
    for p in net.stem.parameters():
        p.requires_grad_(False)
    for idx, blk in enumerate(net.enc):
        if idx < len(net.enc) - 1:
            for p in blk.parameters():
                p.requires_grad_(False)
    opts, _ = make(net, "adam", lr=args.lr, lrL=args.lrL)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]

    os.makedirs(args.out_dir, exist_ok=True)
    res0 = evaluate_all(net, vals, H, vocab, dev)
    print(f"[BEFORE GRPO] {format_eval(res0)}", flush=True)
    best_score = sum(r[0] for r in res0.values()) / len(res0)

    rng = np.random.default_rng(19)
    names = list(trains.keys())
    weights = np.array([trains[k][6] for k in names], dtype=np.float64)
    weights /= weights.sum()
    t0 = time.time()
    max_len, temp = 92, 0.78

    for st in range(1, args.steps + 1):
        net.train()
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

        f = 0.5 * (1.0 + math.cos(math.pi * (st - 1) / args.steps)) + 0.05
        for o, bl in zip(opts, base_lr):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * f

        sp = rng.choice(names, p=weights)
        px, off, to, tk, tx, kp, _, osp, _ = trains[sp]
        short_kp = kp[np.array([len(tx[i]) <= 120 for i in kp])]
        ids = rng.choice(short_kp, size=args.bs, replace=False)
        x, w, _, _ = make_batch(ids, px, off, to, tk, H, dev, w_max=W_MAX, aug=False, old_scan_p=osp)
        B, G, D = len(ids), args.G, net.D

        with torch.no_grad():
            mem_r, mpad_r = net.encode(x, w)
            mem_bg = mem_r.unsqueeze(1).expand(B, G, -1, -1).reshape(B * G, mem_r.shape[1], D)
            mpad_bg = mpad_r.unsqueeze(1).expand(B, G, -1).reshape(B * G, -1) if mpad_r is not None else None
            seq = torch.full((B * G, 1), BOS, dtype=torch.long, device=dev)
            done = torch.zeros(B * G, dtype=torch.bool, device=dev)
            is_greedy = (torch.arange(B * G, device=dev) % G == 0)
            for _ in range(max_len):
                lg = net.decode(seq, mem_bg, mpad_bg)[:, -1, :]
                g_nxt = lg.argmax(dim=-1)
                s_nxt = torch.multinomial(F.softmax(lg / temp, dim=-1), 1).squeeze(-1)
                nxt = torch.where(is_greedy, g_nxt, s_nxt)
                nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
                seq = torch.cat([seq, nxt[:, None]], dim=1)
                done = done | (nxt == EOS)
                if done.all():
                    break

        seq_np = seq[:, 1:].cpu().numpy()
        rewards = np.zeros((B, G), dtype=np.float32)
        for b_i in range(B):
            ref = tx[ids[b_i]].replace(" ", "")
            cref = canon_latex(tx[ids[b_i]])
            rlen, crlen = max(1, len(ref)), max(1, len(cref))
            for g_i in range(G):
                hyp = detok(seq_np[b_i * G + g_i], vocab)
                e = edit(hyp.replace(" ", ""), ref)
                ce = edit(canon_latex(hyp), cref)
                rewards[b_i, g_i] = (-0.5 * (e / rlen) - 0.5 * (ce / crlen)
                                     + (0.45 if ce == 0 else 0.0) + (0.15 if e == 0 else 0.0)
                                     - (0.30 if has_loop(hyp) else 0.0))

        r_std = rewards.std(axis=1, keepdims=True)
        adv = np.where(r_std > 1e-5, (rewards - rewards.mean(axis=1, keepdims=True)) / (r_std + 1e-5), 0.0)
        adv_t = torch.from_numpy(adv.reshape(B * G)).to(dev)

        tok_in, tok_tgt = seq[:, :-1], seq[:, 1:]
        is_eos = (tok_tgt == EOS)
        ecs = is_eos.cumsum(dim=1)
        t_mask = ((ecs == 0) | ((ecs == 1) & is_eos)).float()

        mem_t, mpad_t = net.encode(x, w)
        mem_bg_t = mem_t.unsqueeze(1).expand(B, G, -1, -1).reshape(B * G, mem_t.shape[1], D)
        mpad_bg_t = mpad_t.unsqueeze(1).expand(B, G, -1).reshape(B * G, -1) if mpad_t is not None else None
        logits = net.decode(tok_in, mem_bg_t, mpad_bg_t)
        log_p = F.log_softmax(logits, dim=-1)

        with torch.no_grad():
            rmem, rmpad = ref_net.encode(x, w)
            rmem_bg = rmem.unsqueeze(1).expand(B, G, -1, -1).reshape(B * G, rmem.shape[1], D)
            rmpad_bg = rmpad.unsqueeze(1).expand(B, G, -1).reshape(B * G, -1) if rmpad is not None else None
            ref_lp = F.log_softmax(ref_net.decode(tok_in, rmem_bg, rmpad_bg), dim=-1)

        tok_lp = torch.gather(log_p, dim=-1, index=tok_tgt.unsqueeze(-1)).squeeze(-1)
        seq_lp = (tok_lp * t_mask).sum(dim=1) / t_mask.sum(dim=1).clamp_min(1.0)
        rl_loss = -(adv_t * seq_lp).mean()
        kl_loss = ((log_p.exp() * (log_p - ref_lp)).sum(dim=-1) * t_mask).sum() / t_mask.sum().clamp_min(1.0)

        # 0.15x SFT anchor on clean math_train + unimer to eliminate exposure bias without clean-val drift
        px_a, off_a, to_a, tk_a, _, kp_a, _, _, _ = trains["math" if st % 2 == 0 else "unimer"]
        a_ids = rng.choice(kp_a, size=args.bs, replace=False)
        ax, aw, ayin, ayout = make_batch(a_ids, px_a, off_a, to_a, tk_a, H, dev, w_max=W_MAX, aug=False, old_scan_p=0.0)
        sft_ce = F.cross_entropy(net(ax, ayin, aw).reshape(-1, len(vocab)), ayout.reshape(-1), ignore_index=PAD)

        loss = rl_loss + args.kl_beta * kl_loss + 0.15 * sft_ce

        for o in opts:
            o.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 100 == 0:
            thermal_guard(93, 80)

        if st % args.every == 0 or st == args.steps:
            res = evaluate_all(net, vals, H, vocab, dev)
            score = sum(r[0] for r in res.values()) / len(res)
            mark = ""
            if score < best_score:
                best_score = score
                torch.save(dict(step=st, D=net.D, L=net.L, heads=net.heads, W_max=W_MAX,
                                vocab=vocab, net={k: v.cpu() for k, v in net.state_dict().items()},
                                joint_cer=score),
                           f"{args.out_dir}/best_grpo.pt")
                mark = " [NEW BEST]"
            print(f"[GRPO @{st:3d}/{args.steps}] R={rewards.mean():+.3f} kl={kl_loss.item():.4f} joint={score*100:.2f}% | {format_eval(res)} | {time.time()-t0:.0f}s | GPU {gpu_temp()}C{mark}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sft", "grpo"], required=True)
    ap.add_argument("--ckpt", default=f"{HERE}/full/bimath_v2_grpo/best.pt")
    ap.add_argument("--ref-ckpt", default=f"{HERE}/full/bimath_v2_grpo/best.pt")
    ap.add_argument("--out-dir", default=f"{HERE}/full/bimath_v3")
    ap.add_argument("--weights", default="0.48,0.30,0.22")
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--every", type=int, default=400)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lrL", type=float, default=1.2e-3)
    ap.add_argument("--kl-anchor", type=float, default=0.15)
    ap.add_argument("--kl-beta", type=float, default=0.15)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab = [str(v) for v in ck["vocab"]]
    v2i = {t: i for i, t in enumerate(vocab)}
    D, L, heads = int(ck["D"]), int(ck["L"]), int(ck["heads"])

    net = BiMathNet(len(vocab), D=D, L=L, heads=heads).to(dev)
    net.load_state_dict(ck["net"])
    rck = torch.load(args.ref_ckpt, map_location="cpu", weights_only=False) if args.ref_ckpt != args.ckpt else ck
    ref_net = BiMathNet(len(vocab), D=D, L=L, heads=heads).to(dev)
    ref_net.load_state_dict(rck["net"])
    for p in ref_net.parameters():
        p.requires_grad_(False)
    ref_net.eval()

    wu, wv, wm = [float(x) for x in args.weights.split(",")]
    px_u, off_u, to_u, tk_u, tx_u, kp_u, H = load_math_mapped("unimer_train", v2i)
    px_vt, off_vt, to_vt, tk_vt, tx_vt, kp_vt, _ = load_math_mapped("vintage_train", v2i)
    px_mt, off_mt, to_mt, tk_mt, tx_mt, kp_mt, _ = load_math_mapped("math_train", v2i)
    trains = {
        "unimer": (px_u, off_u, to_u, tk_u, tx_u, kp_u, wu, 0.0, True),
        "vintage": (px_vt, off_vt, to_vt, tk_vt, tx_vt, kp_vt, wv, 0.85, False),
        "math": (px_mt, off_mt, to_mt, tk_mt, tx_mt, kp_mt, wm, 0.35, False),
    }

    px_uv, off_uv, to_uv, tk_uv, tx_uv, kp_uv, _ = load_math_mapped("unimer_val", v2i)
    px_vv, off_vv, to_vv, tk_vv, tx_vv, kp_vv, _ = load_math_mapped("vintage_val", v2i)
    px_mv, off_mv, to_mv, tk_mv, tx_mv, kp_mv, _ = load_math_mapped("math_val", v2i)
    vals = {
        "unimer": (px_uv, off_uv, to_uv, tk_uv, tx_uv, kp_uv, False),
        "vintage": (px_vv, off_vv, to_vv, tk_vv, tx_vv, kp_vv, True),
        "m_clean": (px_mv, off_mv, to_mv, tk_mv, tx_mv, kp_mv, False),
        "m_scan": (px_mv, off_mv, to_mv, tk_mv, tx_mv, kp_mv, True),
    }
    print(f"Loaded datasets: unimer={len(kp_u)}, vintage={len(kp_vt)}, math={len(kp_mt)}", flush=True)

    if args.stage == "sft":
        run_sft(args, net, ref_net, trains, vals, H, vocab, dev)
    else:
        run_grpo(args, net, ref_net, trains, vals, H, vocab, dev)


if __name__ == "__main__":
    main()
