"""Balanced Multi-Domain GRPO (Reinforcement Learning) for 1-bit 13-Lang OCR:
Directly optimizes exact discrete reward R = -CER + 0.30 * ExactMatch across ALL 4 domains:
  - old_scans_train (40%)  : 1910s typewriter / historical serif / scanned tables
  - mozhi_train     (25%)  : real Indic book words across 9 scripts
  - train13_v2      (25%)  : all 13 languages (prevents any forgetting)
  - fin_tables_train(10%)  : financial & dense table numbers/rows

Warm-starts from a COPY of v7_tables/best.pt with KL anchor (beta=0.08) and frozen BN stats.
Saves best joint (val13 + old_scans_val) checkpoint to research/full/retnet_13lang_d256_v7_grpo/best.pt.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/train_grpo_balanced.py --steps 1500
"""
import argparse, copy, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Cfg, Rec
from train_13lang import load13, edit, thermal_guard
from augment import mild, strong
from optim import make


def make_batch(ids, P, O, dev, aug_mode="none"):
    W = int(max(O[i + 1] - O[i] for i in ids) + 3) // 4 * 4
    x = np.full((len(ids), 32, W), 255, np.uint8)
    for n, i in enumerate(ids):
        x[n, :, :O[i + 1] - O[i]] = P[:, O[i]:O[i + 1]]
    x = 1.0 - torch.from_numpy(x).to(dev).float()[:, None] / 255.0
    w = torch.tensor([int(O[i + 1] - O[i]) for i in ids], device=dev)
    if aug_mode == "mild":
        x = mild(x)
    elif aug_mode == "strong":
        x = strong(x, w)
    return x, w


def ctc_decode_ids(seq, chars):
    out = []
    prev = 0
    for k in seq:
        if k != 0 and k != prev:
            out.append(chars[k - 1])
        prev = k
    return "".join(out)


@torch.no_grad()
def eval_full(net, px, off, texts, langs_arr, chars, dev, n_lang=13):
    net.eval()
    order = np.argsort(np.diff(off))
    err = np.zeros(n_lang)
    tot = np.zeros(n_lang)
    exact = 0
    for i in range(0, len(order), 64):
        ids = order[i:i + 64]
        x, w = make_batch(ids, px, off, dev, aug_mode="none")
        out = net(x, w)[0].argmax(-1).cpu().numpy()
        for n, j in enumerate(ids):
            hyp = ctc_decode_ids(out[n, :int(w[n]) // 4], chars)
            ref = texts[j]
            e = edit(hyp, ref)
            lg = int(langs_arr[j])
            err[lg] += e
            tot[lg] += len(ref)
            if e == 0:
                exact += 1
    valid = tot > 0
    per_lang = np.where(valid, err / np.maximum(tot, 1), 0.0)
    mean_cer = float(per_lang[valid].mean()) if valid.any() else 1.0
    net.train()
    return mean_cer, per_lang, exact / max(1, len(texts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{HERE}/full/retnet_13lang_d256_v7_tables/best.pt")
    ap.add_argument("--out-dir", default=f"{HERE}/full/retnet_13lang_d256_v7_grpo")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--kl-beta", type=float, default=0.08)
    ap.add_argument("--splits", default="old_scans_train,mozhi_train,train13_v2,fin_tables_train",
                    help="Comma-separated training splits")
    ap.add_argument("--weights", default="0.40,0.25,0.25,0.10",
                    help="Comma weights matching --splits")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    chars, langs = ck["chars"], ck["langs"]
    c = Cfg(**ck["cfg"])
    nc, nl = len(chars) + 1, len(langs)

    net = Rec(c, nc, nl).to(dev)
    net.load_state_dict(ck["net"])
    ref_net = copy.deepcopy(net).to(dev)
    for p in ref_net.parameters():
        p.requires_grad_(False)
    ref_net.eval()

    sp_names = [s.strip() for s in args.splits.split(",") if s.strip()]
    ws = [float(w) for w in args.weights.split(",")]
    assert len(ws) == len(sp_names), "--weights length must match --splits"
    splits = []
    for nm, w in zip(sp_names, ws):
        P, O, T_txt = load13(nm)[:3]
        splits.append((nm, w, P, O, T_txt, np.argsort(np.diff(O))))
    probs_sp = np.array([s[1] for s in splits], dtype=np.float64)
    probs_sp /= probs_sp.sum()

    px_ov, off_ov, txt_ov, lg_ov, _ = load13("old_scans_val")
    px_v, off_v, txt_v, lg_v, _ = load13("val13")
    has_cur = os.path.exists(f"{HERE}/data/cursive_val.npz")
    if has_cur:
        px_cv, off_cv, txt_cv, lg_cv, _ = load13("cursive_val")

    v13_0, v13_pl0, v13_em0 = eval_full(net, px_v, off_v, txt_v, lg_v, chars, dev, nl)
    os_0, _, os_em0 = eval_full(net, px_ov, off_ov, txt_ov, lg_ov, chars, dev, nl)
    cur_0, _, cur_em0 = eval_full(net, px_cv, off_cv, txt_cv, lg_cv, chars, dev, nl) if has_cur else (0.0, None, 0.0)
    best_joint = (0.40 * v13_0 + 0.30 * os_0 + 0.30 * cur_0) if has_cur else (0.5 * v13_0 + 0.5 * os_0)
    print(f"[BEFORE GRPO] val13={v13_0*100:.2f}% (en={v13_pl0[0]*100:.2f}%, EM={v13_em0*100:.1f}%) | "
          f"old_scans_val={os_0*100:.2f}% (EM={os_em0*100:.1f}%) | "
          f"cursive_val={cur_0*100:.2f}% (EM={cur_em0*100:.1f}%) | joint={best_joint*100:.2f}%", flush=True)

    opts, _ = make(net, "adam", lr=6e-5, lrL=1.2e-3)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(123)
    temp = 0.80
    t0 = time.time()

    for st in range(1, args.steps + 1):
        if st % 50 == 0:
            thermal_guard()
        net.train()
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

        f = 0.5 * (1.0 + math.cos(math.pi * (st - 1) / args.steps)) + 0.05
        for o, bl in zip(opts, base_lr):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * f

        sp_idx = int(rng.choice(len(splits), p=probs_sp))
        sp_name, _, P, O, T_txt, w_ord = splits[sp_idx]
        c_i = int(rng.integers(0, len(w_ord)))
        lo = max(0, c_i - 400)
        hi = min(len(w_ord), c_i + 400)
        ids = w_ord[rng.integers(lo, hi, size=args.bs)]
        aug = "strong" if (sp_name in ("old_scans_train", "fin_tables_train", "train13_v2") and rng.random() < 0.25) else "mild"
        x, w = make_batch(ids, P, O, dev, aug_mode=aug)
        valid_t = (w // 4).clamp_min(1)

        logits, _ = net(x, w)
        with torch.no_grad():
            ref_logits, _ = ref_net(x, w)

        log_p = F.log_softmax(logits, dim=-1)
        ref_log_p = F.log_softmax(ref_logits, dim=-1)
        probs = F.softmax(logits.detach() / temp, dim=-1)

        B, T, V = logits.shape
        G = args.G
        flat_p = probs.reshape(B * T, V)
        samp = torch.multinomial(flat_p, num_samples=G - 1, replacement=True).reshape(B, T, G - 1).permute(0, 2, 1)
        greedy = logits.detach().argmax(dim=-1, keepdim=True).transpose(1, 2)
        trajs = torch.cat([greedy, samp], dim=1)

        trajs_np = trajs.cpu().numpy()
        vt_np = valid_t.cpu().numpy()
        rewards = np.zeros((B, G), dtype=np.float32)
        for b_i in range(B):
            ref = T_txt[ids[b_i]]
            rlen = max(1, len(ref))
            tl = int(vt_np[b_i])
            for g_i in range(G):
                hyp = ctc_decode_ids(trajs_np[b_i, g_i, :tl], chars)
                e = edit(hyp, ref)
                rewards[b_i, g_i] = -(e / rlen) + (0.30 if e == 0 else 0.0)

        r_mean = rewards.mean(axis=1, keepdims=True)
        r_std = rewards.std(axis=1, keepdims=True)
        adv = np.where(r_std > 1e-5, (rewards - r_mean) / (r_std + 1e-5), 0.0)
        adv_t = torch.from_numpy(adv).to(dev)

        t_mask = (torch.arange(T, device=dev)[None, :] < valid_t[:, None]).float()
        lp_exp = log_p.unsqueeze(1).expand(B, G, T, V)
        tok_lp = torch.gather(lp_exp, dim=-1, index=trajs.unsqueeze(-1)).squeeze(-1)
        seq_lp = (tok_lp * t_mask.unsqueeze(1)).sum(dim=-1) / valid_t[:, None].float()

        rl_loss = -(adv_t * seq_lp).mean()
        kl_per_tok = (log_p.exp() * (log_p - ref_log_p)).sum(dim=-1)
        kl_loss = (kl_per_tok * t_mask).sum() / t_mask.sum().clamp_min(1.0)
        loss = rl_loss + args.kl_beta * kl_loss

        for o in opts:
            o.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % args.every == 0 or st == args.steps:
            v13_c, v13_pl, v13_em = eval_full(net, px_v, off_v, txt_v, lg_v, chars, dev, nl)
            os_c, _, os_em = eval_full(net, px_ov, off_ov, txt_ov, lg_ov, chars, dev, nl)
            cur_c, _, cur_em = eval_full(net, px_cv, off_cv, txt_cv, lg_cv, chars, dev, nl) if has_cur else (0.0, None, 0.0)
            joint = (0.40 * v13_c + 0.30 * os_c + 0.30 * cur_c) if has_cur else (0.5 * v13_c + 0.5 * os_c)
            mark = ""
            if joint < best_joint:
                best_joint = joint
                payload = copy.deepcopy(ck)
                payload["net"] = {k: v.cpu() for k, v in net.state_dict().items()}
                torch.save(payload, f"{args.out_dir}/best.pt")
                mark = " [NEW BEST]"
            print(f"  [GRPO @{st:4d}/{args.steps}] kl={kl_loss.item():.4f} | "
                  f"val13={v13_c*100:.2f}% (en={v13_pl[0]*100:.2f}%, EM={v13_em*100:.1f}%) | "
                  f"old_scans={os_c*100:.2f}% (EM={os_em*100:.1f}%) | "
                  f"cursive={cur_c*100:.2f}% (EM={cur_em*100:.1f}%) | joint={joint*100:.2f}% | {time.time()-t0:.0f}s{mark}", flush=True)


if __name__ == "__main__":
    main()
