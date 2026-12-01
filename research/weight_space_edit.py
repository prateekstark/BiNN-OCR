"""Weight-Space Programming (WiSE-FT Latent Merging + AdaBN + Direct CTC Blank-Bias Editing)
on a COPY of BiNN-OCR (`v2` + `v3` -> `wsp_best.pt` / `models/rec_retnet_13lang_d256_wsp.binn`).

Leaves original v2 and v3 checkpoints untouched so forgetting vs gains can be audited cleanly.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/weight_space_edit.py
"""
import copy, os, sys, time, unicodedata
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from model import Cfg, Rec
from train_13lang import load13, edit


def eval_split(net, px, off, text, lang, chars, dev, max_n=None, seed=1):
    net.eval()
    nl = int(max(lang)) + 1 if len(lang) else 1
    ids_all = np.arange(len(text))
    if max_n and max_n < len(ids_all):
        rng = np.random.default_rng(seed)
        ids_all = rng.choice(ids_all, size=max_n, replace=False)
    order = ids_all[np.argsort(np.diff(off)[ids_all])]
    err = np.zeros(max(nl, 13))
    tot = np.zeros(max(nl, 13))
    with torch.no_grad():
        for i in range(0, len(order), 64):
            ids = order[i:i + 64]
            W = int(max(off[j + 1] - off[j] for j in ids) + 3) // 4 * 4
            arr = np.full((len(ids), 32, W), 255, np.uint8)
            for n, j in enumerate(ids):
                arr[n, :, :off[j + 1] - off[j]] = px[:, off[j]:off[j + 1]]
            x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
            w = torch.tensor([int(off[j + 1] - off[j]) for j in ids], device=dev)
            out = net(x, w)[0].argmax(-1).cpu().numpy()
            for n, j in enumerate(ids):
                q = out[n, :int(w[n]) // 4]
                q = [k for p, k in enumerate(q) if k and (p == 0 or k != q[p - 1])]
                hyp = "".join(chars[k - 1] for k in q)
                err[lang[j]] += edit(hyp, text[j])
                tot[lang[j]] += len(text[j])
    valid = tot > 0
    per_lang = np.where(valid, err / np.maximum(tot, 1), 0.0)
    mean_cer = float(per_lang[valid].mean()) if valid.any() else 1.0
    return mean_cer, per_lang


def adabn_recalibrate(net, splits, dev, n_batches=36, bs=32):
    bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    old_mom = [m.momentum for m in bns]
    net.train()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    rng = np.random.default_rng(7)
    with torch.no_grad():
        for b in range(n_batches):
            px, off = splits[b % len(splits)]
            N = len(off) - 1
            ids = rng.integers(0, N, size=bs)
            W = int(max(off[j + 1] - off[j] for j in ids) + 3) // 4 * 4
            arr = np.full((bs, 32, W), 255, np.uint8)
            for n, j in enumerate(ids):
                arr[n, :, :off[j + 1] - off[j]] = px[:, off[j]:off[j + 1]]
            x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
            w = torch.tensor([int(off[j + 1] - off[j]) for j in ids], device=dev)
            net(x, w)
    for m, om in zip(bns, old_mom):
        m.momentum = om
    net.eval()


def merge_weights(sd_v2, chars_v2, sd_v3, chars_v3, alpha: float):
    """WiSE-FT latent weight interpolation: W = (1 - alpha) * W_v2 + alpha * W_v3.
    Shared CTC rows interpolate; 65 new math/Greek rows keep v3 weights (alpha=1.0).
    """
    out = copy.deepcopy(sd_v3)
    idx_v2 = {c: i + 1 for i, c in enumerate(chars_v2)}
    for name, p3 in sd_v3.items():
        if name not in sd_v2:
            continue
        p2 = sd_v2[name]
        if p2.shape == p3.shape and p3.is_floating_point():
            out[name] = (1.0 - alpha) * p2.float() + alpha * p3.float()
            out[name] = out[name].to(p3.dtype)
        elif name in ("head.weight", "head.bias"):
            w = p3.float().clone()
            # Blank row 0
            w[0] = (1.0 - alpha) * p2[0].float() + alpha * p3[0].float()
            for i3, ch in enumerate(chars_v3):
                i2 = idx_v2.get(ch)
                if i2 is not None:
                    w[i3 + 1] = (1.0 - alpha) * p2[i2].float() + alpha * p3[i3 + 1].float()
            out[name] = w.to(p3.dtype)
    return out


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck_v2 = torch.load(f"{HERE}/full/retnet_13lang_d256/best.pt", map_location="cpu", weights_only=False)
    ck_v3 = torch.load(f"{HERE}/full/retnet_13lang_d256_v3/final.pt", map_location="cpu", weights_only=False)

    chars_v2, chars_v3 = ck_v2["chars"], ck_v3["chars"]
    langs = ck_v3["langs"]
    c = Cfg(**ck_v3["cfg"])
    nc, nl = len(chars_v3) + 1, len(langs)

    # Load eval & AdaBN splits
    px_v, off_v, txt_v, lg_v, _ = load13("val13")
    px_t, off_t, _, _, _ = load13("train13_v2")
    px_m, off_m, txt_m, lg_m, _ = load13("inline_math")
    px_z, off_z, txt_z, lg_z, _ = load13("mozhi_train")
    adabn_splits = [(px_t, off_t), (px_t, off_t), (px_m, off_m), (px_z, off_z)]

    net = Rec(c, nc, nl).to(dev)
    print(f"=== Weight-Space Programming Audit (v2 + v3 copy, nc={nc}, D={c.D}) ===", flush=True)
    print(f"{'alpha':>6s} | {'val13 CER':>9s} | {'en CER':>7s} | {'inline_math':>11s} | {'mozhi_sub':>9s} | {'score':>7s}", flush=True)

    best_alpha = 1.0
    best_score = 999.0
    best_sd = None

    for alpha in [0.0, 0.35, 0.50, 0.65, 0.80, 1.0]:
        sd = merge_weights(ck_v2["net"], chars_v2, ck_v3["net"], chars_v3, alpha)
        net.load_state_dict(sd)
        adabn_recalibrate(net, adabn_splits, dev, n_batches=36, bs=32)
        c_val, per_l = eval_split(net, px_v, off_v, txt_v, lg_v, chars_v3, dev)
        c_math, _ = eval_split(net, px_m, off_m, txt_m, lg_m, chars_v3, dev, max_n=250, seed=11)
        c_moz, _ = eval_split(net, px_z, off_z, txt_z, lg_z, chars_v3, dev, max_n=250, seed=22)
        # Balanced Pareto objective: low val13 + low inline_math + low mozhi
        score = 0.45 * c_val + 0.25 * c_math + 0.30 * c_moz
        print(f"{alpha:6.2f} | {c_val*100:8.2f}% | {per_l[0]*100:6.2f}% | {c_math*100:10.2f}% | {c_moz*100:8.2f}% | {score*100:6.2f}%", flush=True)
        if score < best_score:
            best_score = score
            best_alpha = alpha
            best_sd = copy.deepcopy(net.state_dict())

    print(f"\nSelected Pareto-best alpha={best_alpha:.2f} (score={best_score*100:.2f}%)", flush=True)
    net.load_state_dict(best_sd)

    # Technique #2: Direct Non-Differentiable CTC Blank Bias Editing (head.bias[0])
    print("\n=== Direct CTC Blank-Bias Weight Editing (head.bias[0] delta) ===", flush=True)
    orig_b0 = float(net.head.bias.data[0].item())
    best_db = 0.0
    best_b_score = best_score
    for db in [-0.6, -0.35, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35]:
        net.head.bias.data[0] = orig_b0 + db
        c_val, per_l = eval_split(net, px_v, off_v, txt_v, lg_v, chars_v3, dev)
        c_math, _ = eval_split(net, px_m, off_m, txt_m, lg_m, chars_v3, dev, max_n=250, seed=11)
        c_moz, _ = eval_split(net, px_z, off_z, txt_z, lg_z, chars_v3, dev, max_n=250, seed=22)
        sc = 0.45 * c_val + 0.25 * c_math + 0.30 * c_moz
        print(f"  db0={db:+5.2f} | val13={c_val*100:5.2f}% (en={per_l[0]*100:4.2f}%) | math={c_math*100:5.2f}% | mozhi={c_moz*100:5.2f}% | score={sc*100:5.2f}%", flush=True)
        if sc < best_b_score:
            best_b_score = sc
            best_db = db

    net.head.bias.data[0] = orig_b0 + best_db
    print(f"\nFinal Weight-Space Edited Copy: alpha={best_alpha:.2f}, db0={best_db:+.2f} (score={best_b_score*100:.2f}%)", flush=True)

    out_dir = f"{HERE}/full/retnet_13lang_d256_wsp"
    os.makedirs(out_dir, exist_ok=True)
    out_pt = f"{out_dir}/wsp_best.pt"
    payload = copy.deepcopy(ck_v3)
    payload["net"] = {k: v.cpu() for k, v in net.state_dict().items()}
    payload["wsp_alpha"] = best_alpha
    payload["wsp_db0"] = best_db
    torch.save(payload, out_pt)
    print(f"Saved copy checkpoint -> {out_pt}", flush=True)


if __name__ == "__main__":
    main()
