"""GRPO (Reinforcement Learning) Post-Training for 1-bit BiMathNet v2 (D=384, L=6):
Directly optimizes exact discrete LaTeX reward:
  R = -CER(detok(pred), detok(ref)) + 0.40 * ExactMatch - 0.30 * RepLoop

Eliminates autoregressive teacher-forcing exposure bias (1-token structural slips &
degenerate array/brace loops) on top of a COPY of research/full/bimath_v2/last.pt.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/train_grpo_math.py --steps 300
"""
import argparse, copy, math, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from math_net import BiMathNet
from train_13lang import edit
from optim import make


_CANON_SUBS = [
    (re.compile(r"\\(displaystyle|textstyle|scriptstyle|scriptscriptstyle)\b"), ""),
    (re.compile(r"\\(left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)\b"), ""),
    (re.compile(r"\\(limits|nolimits)\b"), ""),
    (re.compile(r"\\(,|;|!|:|quad|qquad|enspace)\b"), ""),
    (re.compile(r"\\[,;!:]"), ""),
    (re.compile(r"\\rm\b"), r"\\mathrm"),
    (re.compile(r"\\bf\b"), r"\\mathbf"),
    (re.compile(r"\\it\b"), r"\\mathit"),
    (re.compile(r"\\dots\b|\\cdots\b|\\ldots\b"), r"\\dots"),
    (re.compile(r"\\varepsilon\b"), r"\\epsilon"),
    (re.compile(r"\\varphi\b"), r"\\phi"),
    (re.compile(r"\\varrho\b"), r"\\rho"),
    (re.compile(r"\\leqslant\b"), r"\\leq"),
    (re.compile(r"\\geqslant\b"), r"\\geq"),
]


def canon_latex(s: str) -> str:
    for rx, rep in _CANON_SUBS:
        s = rx.sub(rep, s)
    return s.replace(" ", "")


def degrade_old_scan_math(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Realistic historical book / Archive.org scan degradation in ink-space x in [0, 1],
    followed by the exact same paper-to-white background normalization that math_rec.cpp runs!
    Keeps scan_val in GRPO's learnable zone (~10-40% CER instead of 220% garbage) with zero test leakage.
    """
    B, C, H, W = x.shape
    dev = x.device
    out = x.clone()
    for b in range(B):
        xi = out[b:b + 1]
        # 1. Low-DPI downscale -> bilinear upsample (defocus / low-res vintage scan)
        r_scale = float(torch.rand(1, generator=gen).item())
        if r_scale < 0.70:
            sc = 0.58 + 0.24 * float(torch.rand(1, generator=gen).item())
            nh, nw = max(16, int(H * sc)), max(16, int(W * sc))
            xi = F.interpolate(F.interpolate(xi, size=(nh, nw), mode="bilinear", align_corners=False),
                               size=(H, W), mode="bilinear", align_corners=False)
        # 2. Ink thinning (faded broken strokes) or ink bleed (thickened vintage print)
        r_morph = float(torch.rand(1, generator=gen).item())
        if r_morph < 0.35:
            er = -F.max_pool2d(-xi, kernel_size=3, stride=1, padding=1)
            alpha = 0.20 + 0.30 * float(torch.rand(1, generator=gen).item())
            xi = (1.0 - alpha) * xi + alpha * er
        elif r_morph < 0.65:
            dl = F.max_pool2d(xi, kernel_size=3, stride=1, padding=1)
            alpha = 0.15 + 0.22 * float(torch.rand(1, generator=gen).item())
            xi = (1.0 - alpha) * xi + alpha * dl
        # 3. Faded ink contrast + mild uneven residual shading + speckle noise (post-paper-norm)
        gain = 0.68 + 0.30 * float(torch.rand(1, generator=gen).item())
        noise_std = 0.015 + 0.025 * float(torch.rand(1, generator=gen).item())
        noise = torch.randn(xi.shape, generator=gen, device="cpu").to(dev) * noise_std
        xi = (xi * gain + noise).clamp(0.0, 1.0)
        # Mirror math_rec.cpp paper-to-white normalization (20th percentile in ink-space -> 0)
        bg = torch.quantile(xi.reshape(-1), 0.20)
        xi = ((xi - bg) / (1.0 - bg).clamp_min(0.25)).clamp(0.0, 1.0)
        out[b:b + 1] = xi
    return out


def load_math(split):
    z = np.load(f"{HERE}/data/math_{split}.npz", allow_pickle=True)
    H = int(z["H"])
    px = np.memmap(f"{HERE}/data/math_{split}.bin", np.uint8, "r").reshape(-1, H).T
    return px, z["off"], [str(t) for t in z["text"]], H


def detok(ids, vocab, eos_id=2):
    toks = []
    for k in ids:
        if k == eos_id:
            break
        if k > 2 and k < len(vocab):
            toks.append(vocab[k])
    out = []
    prev = ""
    for t in toks:
        if prev.startswith("\\") and len(prev) > 1 and prev[1].isalpha() and t and t[0].isalpha():
            out.append(" ")
        out.append(t)
        prev = t
    return "".join(out)


def has_loop(s):
    if "{{{" in s or "{}{}" in s or "{}&{}" in s:
        return True
    if len(s) >= 24 and (s.count("\\mathrm{") >= 8 or s.count("&") >= 18):
        return True
    return False


def make_img_batch(ids, px, off, H, dev, aug=False, old_scan_prob=0.0, gen=None):
    W = int(max(off[i + 1] - off[i] for i in ids) + 7) // 8 * 8
    W = min(384, max(32, W))
    arr = np.full((len(ids), H, W), 255, np.uint8)
    ws = []
    for n, i in enumerate(ids):
        cw = min(W, int(off[i + 1] - off[i]))
        arr[n, :, :cw] = px[:, off[i]:off[i] + cw]
        ws.append(cw)
    x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
    if old_scan_prob > 0.0:
        for b in range(len(ids)):
            r = float(torch.rand(1, generator=gen).item()) if gen is not None else float(np.random.random())
            if r < old_scan_prob:
                x[b:b + 1] = degrade_old_scan_math(x[b:b + 1], gen=gen)
    elif aug:
        # Mild scan contrast/noise aug
        x = (x * torch.empty((len(ids), 1, 1, 1), device=dev).uniform_(0.78, 1.08)).clamp(0, 1)
        x = (x + torch.randn_like(x) * 0.025).clamp(0, 1)
    return x, torch.tensor(ws, device=dev)


@torch.no_grad()
def eval_math_val(net, px, off, ltx, H, vocab, dev, n_eval=160, degraded=False):
    net.eval()
    # Evaluate on deterministic 160 short/medium equations for fast, clean tracking
    lens = np.array([len(s) for s in ltx])
    cand = np.where((lens >= 6) & (lens <= 90))[0][:n_eval]
    gen = torch.Generator().manual_seed(12345) if degraded else None
    err = tot = exact = c_err = c_tot = c_exact = loops = 0
    for i in range(0, len(cand), 16):
        ids = cand[i:i + 16]
        x, w = make_img_batch(ids, px, off, H, dev, aug=False,
                              old_scan_prob=(1.0 if degraded else 0.0), gen=gen)
        out = net.greedy_decode(x, w, bos_id=1, eos_id=2, max_len=72).cpu().numpy()
        for n, j in enumerate(ids):
            hyp = detok(out[n], vocab)
            ref = ltx[j].replace(" ", "")
            h_n = hyp.replace(" ", "")
            e = edit(h_n, ref)
            err += e
            tot += max(1, len(ref))
            if e == 0:
                exact += 1
            cr = canon_latex(ltx[j])
            ch = canon_latex(hyp)
            ce = edit(ch, cr)
            c_err += ce
            c_tot += max(1, len(cr))
            if ce == 0:
                c_exact += 1
            if has_loop(hyp):
                loops += 1
    net.train()
    return err / max(1, tot), exact / max(1, len(cand)), c_exact / max(1, len(cand)), loops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{HERE}/full/bimath_v2_grpo/best.pt")
    ap.add_argument("--out-dir", default=f"{HERE}/full/bimath_v2_grpo2")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--kl-beta", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--lrL", type=float, default=6e-5)
    ap.add_argument("--old-scan-prob", type=float, default=0.35)
    ap.add_argument("--unfreeze-enc-last", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab = ck["vocab"]
    D, L, heads = int(ck["D"]), int(ck["L"]), int(ck["heads"])
    V = len(vocab)

    net = BiMathNet(V, D=D, L=L, heads=heads).to(dev)
    net.load_state_dict(ck["net"])
    ref_net = copy.deepcopy(net).to(dev)
    for p in ref_net.parameters():
        p.requires_grad_(False)
    ref_net.eval()

    px_tr, off_tr, ltx_tr, H = load_math("train")
    px_va, off_va, ltx_va, _ = load_math("val")
    # Focus RL on non-trivial equations of length 8..95 chars (fits max_len=64 cleanly)
    tr_pool = np.where(np.array([8 <= len(s) <= 95 for s in ltx_tr]))[0]
    print(f"BiMathNet v2 Multi-Domain GRPO: D={D}, L={L}, V={V}, train_pool={len(tr_pool)}, "
          f"old_scan_p={args.old_scan_prob}, unfreeze_enc_last={args.unfreeze_enc_last}", flush=True)

    cer0, em0, cem0, lp0 = eval_math_val(net, px_va, off_va, ltx_va, H, vocab, dev, degraded=False)
    scer0, sem0, scem0, slp0 = eval_math_val(net, px_va, off_va, ltx_va, H, vocab, dev, degraded=True)
    print(f"[BEFORE GRPO] clean_val: CER={cer0*100:.2f}% EM={em0*100:.1f}% cEM={cem0*100:.1f}% loops={lp0} | "
          f"scan_val: CER={scer0*100:.2f}% EM={sem0*100:.1f}% cEM={scem0*100:.1f}%", flush=True)

    # Freeze stem + early encoder; optionally unfreeze enc[-1] so visual features adapt to degraded old_scans_math
    for p in net.stem.parameters():
        p.requires_grad_(False)
    for idx, blk in enumerate(net.enc):
        if not (args.unfreeze_enc_last and idx == len(net.enc) - 1):
            for p in blk.parameters():
                p.requires_grad_(False)
    opts, _ = make(net, "adam", lr=args.lr, lrL=args.lrL)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(19)
    best_score = 0.65 * cer0 + 0.35 * scer0
    t0 = time.time()
    max_len = 64
    temp = 0.78

    for st in range(1, args.steps + 1):
        net.train()
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

        f = 0.5 * (1.0 + math.cos(math.pi * (st - 1) / args.steps)) + 0.05
        for o, bl in zip(opts, base_lr):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * f

        ids = rng.choice(tr_pool, size=args.bs, replace=False)
        x, w = make_img_batch(ids, px_tr, off_tr, H, dev, aug=(args.old_scan_prob == 0.0 and rng.random() < 0.35),
                              old_scan_prob=args.old_scan_prob)
        B = len(ids)
        G = args.G

        # 1. Encode once, expand to B*G for parallel rollout (no grad during sampling)
        with torch.no_grad():
            mem_r, mpad_r = net.encode(x, w)
            mem_bg = mem_r.unsqueeze(1).expand(B, G, -1, -1).reshape(B * G, mem_r.shape[1], D)
            mpad_bg = mpad_r.unsqueeze(1).expand(B, G, -1).reshape(B * G, -1) if mpad_r is not None else None

            seq = torch.full((B * G, 1), 1, dtype=torch.long, device=dev)  # BOS=1
            done = torch.zeros(B * G, dtype=torch.bool, device=dev)
            is_greedy = (torch.arange(B * G, device=dev) % G == 0)
            for _ in range(max_len):
                lg = net.decode(seq, mem_bg, mpad_bg)[:, -1, :]
                g_nxt = lg.argmax(dim=-1)
                s_nxt = torch.multinomial(F.softmax(lg / temp, dim=-1), 1).squeeze(-1)
                nxt = torch.where(is_greedy, g_nxt, s_nxt)
                nxt = torch.where(done, torch.full_like(nxt, 2), nxt)  # EOS=2
                seq = torch.cat([seq, nxt[:, None]], dim=1)
                done = done | (nxt == 2)
                if done.all():
                    break

        # 2. Score arXiv-canonicalized verifiable LaTeX reward
        seq_np = seq[:, 1:].cpu().numpy()
        rewards = np.zeros((B, G), dtype=np.float32)
        for b_i in range(B):
            ref = ltx_tr[ids[b_i]].replace(" ", "")
            cref = canon_latex(ltx_tr[ids[b_i]])
            rlen = max(1, len(ref))
            crlen = max(1, len(cref))
            for g_i in range(G):
                hyp = detok(seq_np[b_i * G + g_i], vocab)
                e = edit(hyp.replace(" ", ""), ref)
                ce = edit(canon_latex(hyp), cref)
                r = (-0.5 * (e / rlen) - 0.5 * (ce / crlen)
                     + (0.45 if ce == 0 else 0.0) + (0.15 if e == 0 else 0.0)
                     - (0.30 if has_loop(hyp) else 0.0))
                rewards[b_i, g_i] = r

        r_mean = rewards.mean(axis=1, keepdims=True)
        r_std = rewards.std(axis=1, keepdims=True)
        adv = np.where(r_std > 1e-5, (rewards - r_mean) / (r_std + 1e-5), 0.0)
        adv_t = torch.from_numpy(adv.reshape(B * G)).to(dev)

        # 3. Single parallel decoder pass for exact GRPO + KL loss
        tok_in = seq[:, :-1]
        tok_tgt = seq[:, 1:]
        is_eos = (tok_tgt == 2)
        eos_cumsum = is_eos.cumsum(dim=1)
        t_mask = ((eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)).float()

        mem_t, mpad_t = net.encode(x, w)
        mem_bg_t = mem_t.unsqueeze(1).expand(B, G, -1, -1).reshape(B * G, mem_t.shape[1], D)
        mpad_bg_t = mpad_t.unsqueeze(1).expand(B, G, -1).reshape(B * G, -1) if mpad_t is not None else None
        logits = net.decode(tok_in, mem_bg_t, mpad_bg_t)
        log_p = F.log_softmax(logits, dim=-1)

        with torch.no_grad():
            rmem, rmpad = ref_net.encode(x, w)
            rmem_bg = rmem.unsqueeze(1).expand(B, G, -1, -1).reshape(B * G, rmem.shape[1], D)
            rmpad_bg = rmpad.unsqueeze(1).expand(B, G, -1).reshape(B * G, -1) if rmpad is not None else None
            ref_log_p = F.log_softmax(ref_net.decode(tok_in, rmem_bg, rmpad_bg), dim=-1)

        tok_lp = torch.gather(log_p, dim=-1, index=tok_tgt.unsqueeze(-1)).squeeze(-1)
        seq_lp = (tok_lp * t_mask).sum(dim=1) / t_mask.sum(dim=1).clamp_min(1.0)

        rl_loss = -(adv_t * seq_lp).mean()
        kl_tok = (log_p.exp() * (log_p - ref_log_p)).sum(dim=-1)
        kl_loss = (kl_tok * t_mask).sum() / t_mask.sum().clamp_min(1.0)
        loss = rl_loss + args.kl_beta * kl_loss

        for o in opts:
            o.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % args.every == 0 or st == args.steps:
            cer, em, cem, lp = eval_math_val(net, px_va, off_va, ltx_va, H, vocab, dev, degraded=False)
            scer, sem, scem, slp = eval_math_val(net, px_va, off_va, ltx_va, H, vocab, dev, degraded=True)
            score = 0.65 * cer + 0.35 * scer
            mark = ""
            if score < best_score and cer <= cer0 + 0.0015:
                best_score = score
                payload = {k: v for k, v in ck.items() if k != "opt"}
                payload["net"] = {k: v.cpu() for k, v in net.state_dict().items()}
                torch.save(payload, f"{args.out_dir}/best.pt")
                mark = " [NEW BEST]"
            print(f"  [Math-GRPO2 @{st:3d}/{args.steps}] meanR={rewards.mean():+.3f} kl={kl_loss.item():.4f} | "
                  f"clean: CER={cer*100:.2f}% ({(cer-cer0)*100:+.2f}%) cEM={cem*100:.1f}% | "
                  f"scan: CER={scer*100:.2f}% ({(scer-scer0)*100:+.2f}%) cEM={scem*100:.1f}% | {time.time()-t0:.0f}s{mark}", flush=True)


if __name__ == "__main__":
    main()
