"""Train 1-bit BiMathNet on research/data/math_{train,val}.{bin,npz} with heavy
multi-domain, multi-page-size, and scan-degradation augmentation.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/train_math.py \
      --ckpt research/full/bimath_1bit --steps 35000 --bs 24 --every 2000
"""
import argparse, math, os, subprocess, time
import numpy as np, torch, torch.nn.functional as F
from math_net import BiMathNet, estimate_packed_bytes
from prepare_math import detokenize_latex

HERE = os.path.dirname(os.path.abspath(__file__))


def load_math(split):
    z = np.load(f"{HERE}/data/{split}.npz", allow_pickle=True)
    H = int(z["H"])
    px = np.memmap(f"{HERE}/data/{split}.bin", np.uint8, "r").reshape(-1, H).T  # (H, total_W)
    vocab = [str(v) for v in z["vocab"]]
    texts = [str(t) for t in z["text"]]
    return px, z["off"], z["tok_off"], z["toks"], texts, vocab, H


def gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            timeout=3,
        ).decode().strip()
        return int(out.splitlines()[0])
    except Exception:
        return 0


def thermal_guard(hi=93, lo=80):
    t = gpu_temp()
    if t >= hi:
        print(f"[thermal] GPU {t}C >= {hi}C, cooling to {lo}C...", flush=True)
        while gpu_temp() > lo:
            time.sleep(10)
        print(f"[thermal] resumed at {gpu_temp()}C", flush=True)


def augment_math(x: torch.Tensor) -> torch.Tensor:
    """Heavy multi-type, multi-page-size, and scan-degradation augmentation on GPU.
    Input `x`: (B, 1, H, W) in [0, 1] where 0=white background, 1=black ink.
    """
    B, _, H, W = x.shape
    dev = x.device

    # 1. Page-size / DPI / aspect / margin / tilt jitter via batched affine grid (80% of samples)
    do_geo = torch.rand(B, device=dev) < 0.80
    sx = torch.where(do_geo, torch.empty(B, device=dev).uniform_(0.86, 1.28), torch.ones(B, device=dev))
    sy = torch.where(do_geo, torch.empty(B, device=dev).uniform_(0.88, 1.32), torch.ones(B, device=dev))
    ang = torch.where(do_geo, torch.empty(B, device=dev).uniform_(-0.045, 0.045), torch.zeros(B, device=dev))
    shx = torch.where(do_geo, torch.empty(B, device=dev).uniform_(-0.06, 0.06), torch.zeros(B, device=dev))
    tx = torch.where(do_geo, torch.empty(B, device=dev).uniform_(-0.08, 0.08), torch.zeros(B, device=dev))
    ty = torch.where(do_geo, torch.empty(B, device=dev).uniform_(-0.08, 0.08), torch.zeros(B, device=dev))
    ca, sa = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = sx * ca
    theta[:, 0, 1] = -sx * sa + shx
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sy * sa
    theta[:, 1, 1] = sy * ca
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # 2. Low-DPI blur / resolution degradation (40% of batches)
    if torch.rand(1).item() < 0.40:
        f = float(torch.empty(1).uniform_(0.48, 0.82).item())
        nh, nw = max(16, int(H * f)), max(16, int(W * f))
        x = F.interpolate(F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False),
                          size=(H, W), mode="bilinear", align_corners=False)

    # 3. Per-sample document/scan style:
    #    [0.00-0.20): clean born-digital arXiv
    #    [0.20-0.50): mild scan (contrast + light noise)
    #    [0.50-0.80): historical old_scans_math (erode/dilate + speckle + paper gradient)
    #    [0.80-1.00): phone scan (shadow ramp + reverse-page show-through + noise)
    style = torch.rand(B, device=dev)
    is_old = (style >= 0.50) & (style < 0.80)
    is_phone = style >= 0.80
    is_mild = (style >= 0.20) & (style < 0.50)

    # Morphological erosion (broken thin strokes/fraction bars) or dilation (ink bleed) for old scans
    if is_old.any():
        dil = F.max_pool2d(x, 3, stride=1, padding=1)
        ero = -F.max_pool2d(-x, 3, stride=1, padding=1)
        pick_ero = (torch.rand(B, 1, 1, 1, device=dev) < 0.55)
        morph = torch.where(pick_ero, 0.55 * x + 0.45 * ero, 0.50 * x + 0.50 * dil)
        x = torch.where(is_old[:, None, None, None], morph, x)

    # Reverse-page show-through ghosts for phone scans
    if is_phone.any():
        ghost = torch.flip(x, dims=[3])  # horizontally mirrored text bleed from reverse page
        g_shift = int(torch.randint(-12, 13, (1,)).item())
        ghost = torch.roll(ghost, shifts=g_shift, dims=2)
        g_alpha = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.08, 0.22)
        x_ghost = torch.maximum(x, ghost * g_alpha)
        x = torch.where(is_phone[:, None, None, None], x_ghost, x)

    # Contrast / gamma / paper background tint + uneven lighting gradient
    non_clean = (~(style < 0.20))[:, None, None, None]
    gain = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.55, 1.15)
    gamma = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.70, 1.45)
    x_c = (x.clamp(0, 1) ** gamma) * gain
    # Uneven lighting / yellowed paper ramp
    gx = torch.linspace(-1, 1, W, device=dev)[None, None, None, :]
    gy = torch.linspace(-1, 1, H, device=dev)[None, None, :, None]
    ramp = (torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.12, 0.12) * gx
            + torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.10, 0.10) * gy
            + torch.empty(B, 1, 1, 1, device=dev).uniform_(0.0, 0.14))
    noise_std = torch.where(is_old | is_phone,
                            torch.empty(B, device=dev).uniform_(0.03, 0.09),
                            torch.empty(B, device=dev).uniform_(0.01, 0.035))[:, None, None, None]
    noise = torch.randn_like(x) * noise_std
    # Sparse speckle for historical old scans
    if is_old.any():
        speck = (torch.rand_like(x) < 0.008).float() * torch.empty(B, 1, 1, 1, device=dev).uniform_(0.25, 0.65)
        noise = noise + torch.where(is_old[:, None, None, None], speck, torch.zeros_like(speck))

    x_deg = (x_c + ramp.clamp_min(0.0) + noise).clamp(0.0, 1.0)
    x = torch.where(non_clean, x_deg, x)
    return x


def edit_dist(a, b):
    r = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        d, r[0] = r[0], i
        for j, y in enumerate(b, 1):
            d, r[j] = r[j], min(d + (x != y), r[j] + 1, r[j - 1] + 1)
    return r[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=35000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--D", type=int, default=256)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = a.device

    px, off, tok_off, toks, texts, vocab, H = load_math("math_train")
    pxv, offv, tok_offv, toksv, textsv, vocabv, _ = load_math("math_val")
    assert vocab == vocabv
    V = len(vocab)
    PAD, BOS, EOS = 0, 1, 2

    net = BiMathNet(V, D=a.D, L=a.L, heads=a.heads).to(dev)
    packed_kb = estimate_packed_bytes(net) / 1024.0
    print(f"BiMathNet: train={len(texts)}, val={len(textsv)}, V={V}, D={a.D}, L={a.L}, packed~{packed_kb:.1f} KB", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)

    def make_batch(ids, P, O, TO, TK, do_aug=True):
        ws = [int(O[i + 1] - O[i]) for i in ids]
        W = ((max(ws) + 7) // 8) * 8
        img = np.full((len(ids), H, W), 255, dtype=np.uint8)
        for n, i in enumerate(ids):
            w = ws[n]
            img[n, :, :w] = P[:, O[i]:O[i + 1]]
        x = 1.0 - torch.from_numpy(img).to(dev).float()[:, None] / 255.0
        w_t = torch.tensor(ws, device=dev, dtype=torch.long)
        if do_aug:
            x = augment_math(x)
        # Target tokens: [BOS, t_0, ..., t_{k-1}, EOS]
        t_lens = [int(TO[i + 1] - TO[i]) for i in ids]
        T = max(t_lens) + 1
        y_in = np.full((len(ids), T), PAD, dtype=np.int64)
        y_out = np.full((len(ids), T), PAD, dtype=np.int64)
        for n, i in enumerate(ids):
            seq = TK[TO[i]:TO[i + 1]]
            L_s = len(seq)
            y_in[n, 0] = BOS
            y_in[n, 1:1 + L_s] = seq
            y_out[n, :L_s] = seq
            y_out[n, L_s] = EOS
        return x, w_t, torch.from_numpy(y_in).to(dev), torch.from_numpy(y_out).to(dev)

    @torch.no_grad()
    def evaluate(n_eval=160):
        net.eval()
        # 1. Val teacher-forced loss & token accuracy on first 256 val samples
        tot_loss, tot_tok, tot_ok = 0.0, 0, 0
        for i in range(0, min(len(textsv), 256), 32):
            ids = list(range(i, min(i + 32, len(textsv))))
            x, w_t, yin, yout = make_batch(ids, pxv, offv, tok_offv, toksv, do_aug=False)
            logits = net(x, yin, w_t)
            loss = F.cross_entropy(logits.reshape(-1, V), yout.reshape(-1), ignore_index=PAD, reduction="sum")
            mask = yout != PAD
            tot_loss += float(loss.item())
            tot_tok += int(mask.sum().item())
            tot_ok += int(((logits.argmax(-1) == yout) & mask).sum().item())
        val_loss = tot_loss / max(tot_tok, 1)
        tok_acc = tot_ok / max(tot_tok, 1)

        # 2. Autoregressive greedy decode on n_eval val samples (clean + degraded)
        def eval_greedy(do_aug):
            ed_sum, ref_sum, exact = 0, 0, 0
            samples = []
            for i in range(0, min(len(textsv), n_eval), 32):
                ids = list(range(i, min(i + 32, min(len(textsv), n_eval))))
                x, w_t, _, _ = make_batch(ids, pxv, offv, tok_offv, toksv, do_aug=do_aug)
                pred_ids = net.greedy_decode(x, w_t, bos_id=BOS, eos_id=EOS, max_len=145).cpu().numpy()
                for n, j in enumerate(ids):
                    pt = []
                    for tid in pred_ids[n]:
                        if tid == EOS:
                            break
                        if tid > 3:
                            pt.append(vocab[tid])
                    hyp = detokenize_latex(pt)
                    ref = textsv[j]
                    h_ns = hyp.replace(" ", "")
                    r_ns = ref.replace(" ", "")
                    d = edit_dist(h_ns, r_ns)
                    ed_sum += d
                    ref_sum += max(len(r_ns), 1)
                    if h_ns == r_ns:
                        exact += 1
                    if len(samples) < 3:
                        samples.append((ref[:75], hyp[:75]))
            cer = ed_sum / max(ref_sum, 1)
            em = exact / max(min(len(textsv), n_eval), 1)
            return cer, em, samples

        clean_cer, clean_em, samples = eval_greedy(False)
        aug_cer, aug_em, _ = eval_greedy(True)
        net.train()
        return val_loss, tok_acc, clean_cer, clean_em, aug_cer, aug_em, samples

    os.makedirs(a.ckpt, exist_ok=True)
    start = 0
    best_cer = 9.0
    last_pt = f"{a.ckpt}/last.pt"
    if os.path.exists(last_pt):
        k = torch.load(last_pt, map_location=dev, weights_only=False)
        net.load_state_dict(k["net"])
        opt.load_state_dict(k["opt"])
        start = int(k["step"])
        best_cer = float(k.get("best_cer", 9.0))
        print(f"Resumed from step {start} (best_cer={best_cer:.4f})", flush=True)

    # Sort-bucket sampling by width for ~2x faster GPU utilization (less wasted padding!)
    widths_all = np.diff(off)
    order_w = np.argsort(widths_all)
    N = len(texts)

    def save(st, fname="last.pt", cer=None, include_opt=True):
        f = f"{a.ckpt}/{fname}"
        payload = dict(step=st, net=net.state_dict(),
                       vocab=vocab, D=a.D, L=a.L, heads=a.heads, best_cer=best_cer)
        if include_opt:
            payload["opt"] = opt.state_dict()
        if cer is not None:
            payload["cer"] = float(cer)
        torch.save(payload, f + ".tmp")
        os.replace(f + ".tmp", f)

    t0 = time.time()
    run_loss = 0.0
    net.train()
    for st in range(start + 1, a.steps + 1):
        # Warmup 500 steps + cosine decay
        if st <= 500:
            lr_cur = a.lr * st / 500.0
        else:
            prog = (st - 500) / max(1, a.steps - 500)
            lr_cur = a.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr_cur

        # Sample a bucketed mini-batch (random center in sorted widths, window ±600)
        c_idx = int(rng.integers(0, N))
        lo = max(0, c_idx - 600)
        hi = min(N, c_idx + 600)
        ids = order_w[rng.integers(lo, hi, size=a.bs)]

        x, w_t, yin, yout = make_batch(ids, px, off, tok_off, toks, do_aug=True)
        logits = net(x, yin, w_t)
        loss = F.cross_entropy(logits.reshape(-1, V), yout.reshape(-1),
                               ignore_index=PAD, label_smoothing=0.05)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()

        run_loss = 0.95 * run_loss + 0.05 * float(loss.item()) if st > start + 1 else float(loss.item())

        if st % 200 == 0:
            thermal_guard(93, 80)
        if st % 500 == 0:
            dt = time.time() - t0
            sps = (st - start) / max(dt, 1e-3)
            eta_m = (a.steps - st) / max(sps, 1e-3) / 60.0
            print(f"step {st:5d}/{a.steps} | loss={run_loss:.4f} | lr={lr_cur:.2e} | {sps:.2f} st/s | ETA {eta_m:.0f}m | GPU {gpu_temp()}C", flush=True)

        if st % a.every == 0 or st == a.steps:
            vl, ta, ccer, cem, acer, aem, samples = evaluate(160)
            print(f"  [EVAL @{st}] val_loss={vl:.4f} tok_acc={ta*100:.1f}% | CLEAN CER={ccer*100:.2f}% EM={cem*100:.1f}% | AUG CER={acer*100:.2f}% EM={aem*100:.1f}%", flush=True)
            for ref, hyp in samples:
                print(f"    REF: {ref}\n    HYP: {hyp}", flush=True)
            save(st, "last.pt", cer=ccer)
            if ccer < best_cer:
                best_cer = ccer
                save(st, "best.pt", cer=ccer, include_opt=False)
                print(f"  [NEW BEST] clean CER={best_cer*100:.2f}% -> {a.ckpt}/best.pt", flush=True)


if __name__ == "__main__":
    main()
