"""Controlled GRPO (Reinforcement Learning) Pilot for 1-bit OCR on 940MX GPU (~6-8 min):
Directly optimizes exact discrete decoding reward (R = -CER + 0.25 * ExactMatch)
on top of a COPY of v7_tables/best.pt with group-normalized advantages (G=8) + KL anchor.

Key insight:
  CTC loss is a frame-level surrogate that ignores discrete collapse artifacts (e.g. DEL( ),
  1-char slips that break max_diffs=0). GRPO samples G=8 frame trajectories from ONE forward pass,
  decodes each with exact CTC collapse, scores exact -CER + ExactMatch, and updates only the
  high-advantage trajectories with a KL tether to prevent forgetting on val13!

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/pilot_grpo_ocr.py
"""
import copy, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Cfg, Rec
from train_13lang import load13, edit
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
def eval_metrics(net, px, off, texts, chars, dev):
    net.eval()
    order = np.argsort(np.diff(off))
    err = tot = exact = 0
    for i in range(0, len(order), 64):
        ids = order[i:i + 64]
        x, w = make_batch(ids, px, off, dev, aug_mode="none")
        out = net(x, w)[0].argmax(-1).cpu().numpy()
        for n, j in enumerate(ids):
            hyp = ctc_decode_ids(out[n, :int(w[n]) // 4], chars)
            ref = texts[j]
            e = edit(hyp, ref)
            err += e
            tot += len(ref)
            if e == 0:
                exact += 1
    net.train()
    return err / max(1, tot), exact / max(1, len(texts))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(f"{HERE}/full/retnet_13lang_d256_v7_tables/best.pt", map_location="cpu", weights_only=False)
    chars, langs = ck["chars"], ck["langs"]
    c = Cfg(**ck["cfg"])
    nc, nl = len(chars) + 1, len(langs)

    net = Rec(c, nc, nl).to(dev)
    net.load_state_dict(ck["net"])
    ref_net = copy.deepcopy(net).to(dev)
    for p in ref_net.parameters():
        p.requires_grad_(False)
    ref_net.eval()

    px_os, off_os, txt_os, _, _ = load13("old_scans_train")
    px_ov, off_ov, txt_ov, _, _ = load13("old_scans_val")
    px_v, off_v, txt_v, lg_v, _ = load13("val13")
    en_ids = np.where(lg_v == 0)[0]
    txt_en = [txt_v[i] for i in en_ids]

    # Build lightweight val13_en slice for fast forgetting audit
    def eval_en(m):
        m.eval()
        err = tot = exact = 0
        with torch.no_grad():
            for i in range(0, len(en_ids), 64):
                ids = en_ids[i:i + 64]
                x, w = make_batch(ids, px_v, off_v, dev, aug_mode="none")
                out = m(x, w)[0].argmax(-1).cpu().numpy()
                for n, j in enumerate(ids):
                    hyp = ctc_decode_ids(out[n, :int(w[n]) // 4], chars)
                    ref = txt_v[j]
                    e = edit(hyp, ref)
                    err += e
                    tot += len(ref)
                    if e == 0:
                        exact += 1
        m.train()
        return err / max(1, tot), exact / max(1, len(en_ids))

    cer0, em0 = eval_metrics(net, px_ov, off_ov, txt_ov, chars, dev)
    en0, enem0 = eval_en(net)
    print(f"[BEFORE GRPO] old_scans_val: CER={cer0*100:.2f}%  EM={em0*100:.1f}% | val13_en: CER={en0*100:.2f}%  EM={enem0*100:.1f}%", flush=True)

    # Gentle RL optimizer (keep BN running stats frozen so RL doesn't drift BN!)
    opts, _ = make(net, "adam", lr=8e-5, lrL=1.5e-3)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]

    steps = 600
    bs = 16
    G = 8       # group size per line (1 greedy + 7 sampled trajectories)
    temp = 0.85
    kl_beta = 0.04
    rng = np.random.default_rng(42)

    t0 = time.time()
    best_cer = cer0
    out_dir = f"{HERE}/full/pilot_grpo_v7"
    os.makedirs(out_dir, exist_ok=True)

    for st in range(1, steps + 1):
        # Keep BatchNorm in eval mode during RL (standard for RL on CNNs)
        net.train()
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

        f = 0.5 * (1.0 + math.cos(math.pi * (st - 1) / steps)) + 0.05
        for o, bl in zip(opts, base_lr):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * f

        ids = rng.integers(0, len(txt_os), size=bs)
        aug = "strong" if rng.random() < 0.30 else "mild"
        x, w = make_batch(ids, px_os, off_os, dev, aug_mode=aug)
        valid_t = (w // 4).clamp_min(1)

        logits, _ = net(x, w)  # (B, T, V)
        with torch.no_grad():
            ref_logits, _ = ref_net(x, w)

        log_p = F.log_softmax(logits, dim=-1)      # (B, T, V)
        ref_log_p = F.log_softmax(ref_logits, dim=-1)
        probs = F.softmax(logits.detach() / temp, dim=-1)  # (B, T, V)

        B, T, V = logits.shape
        # Sample G-1 trajectories + 1 greedy trajectory per item in ONE vectorized op
        flat_p = probs.reshape(B * T, V)
        samp = torch.multinomial(flat_p, num_samples=G - 1, replacement=True).reshape(B, T, G - 1).permute(0, 2, 1)  # (B, G-1, T)
        greedy = logits.detach().argmax(dim=-1, keepdim=True).transpose(1, 2)  # (B, 1, T)
        trajs = torch.cat([greedy, samp], dim=1)  # (B, G, T)

        # Compute exact discrete reward R = -CER + 0.30 * ExactMatch for each trajectory
        trajs_np = trajs.cpu().numpy()
        vt_np = valid_t.cpu().numpy()
        rewards = np.zeros((B, G), dtype=np.float32)
        for b_i in range(B):
            ref = txt_os[ids[b_i]]
            rlen = max(1, len(ref))
            tl = int(vt_np[b_i])
            for g_i in range(G):
                hyp = ctc_decode_ids(trajs_np[b_i, g_i, :tl], chars)
                e = edit(hyp, ref)
                rewards[b_i, g_i] = -(e / rlen) + (0.30 if e == 0 else 0.0)

        # Group-relative normalized advantage (GRPO)
        r_mean = rewards.mean(axis=1, keepdims=True)
        r_std = rewards.std(axis=1, keepdims=True)
        adv = np.where(r_std > 1e-5, (rewards - r_mean) / (r_std + 1e-5), 0.0)
        adv_t = torch.from_numpy(adv).to(dev)  # (B, G)

        # Frame-level sequence log-prob of each sampled trajectory (masked to valid_t)
        t_mask = (torch.arange(T, device=dev)[None, :] < valid_t[:, None]).float()  # (B, T)
        # Gather log_p at trajs: (B, G, T)
        lp_exp = log_p.unsqueeze(1).expand(B, G, T, V)
        tok_lp = torch.gather(lp_exp, dim=-1, index=trajs.unsqueeze(-1)).squeeze(-1)  # (B, G, T)
        seq_lp = (tok_lp * t_mask.unsqueeze(1)).sum(dim=-1) / valid_t[:, None].float()  # length-normed (B, G)

        # GRPO policy loss + KL tether to reference model
        rl_loss = -(adv_t * seq_lp).mean()
        kl_per_tok = (log_p.exp() * (log_p - ref_log_p)).sum(dim=-1)  # (B, T)
        kl_loss = (kl_per_tok * t_mask).sum() / t_mask.sum().clamp_min(1.0)
        loss = rl_loss + kl_beta * kl_loss

        for o in opts:
            o.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 150 == 0 or st == steps:
            cer, em = eval_metrics(net, px_ov, off_ov, txt_ov, chars, dev)
            en_c, en_em = eval_en(net)
            print(f"  [GRPO @{st:3d}/{steps}] meanR={rewards.mean():+.3f} kl={kl_loss.item():.4f} | "
                  f"old_scans_val: CER={cer*100:.2f}% (d={(cer-cer0)*100:+.2f}%) EM={em*100:.1f}% (d={(em-em0)*100:+.1f}%) | "
                  f"val13_en: CER={en_c*100:.2f}% EM={en_em*100:.1f}% | {time.time()-t0:.0f}s", flush=True)
            if cer < best_cer:
                best_cer = cer
                payload = copy.deepcopy(ck)
                payload["net"] = {k: v.cpu() for k, v in net.state_dict().items()}
                torch.save(payload, f"{out_dir}/best_grpo.pt")


if __name__ == "__main__":
    main()
