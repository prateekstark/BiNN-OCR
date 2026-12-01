"""Weight-Space Programming v3 on a COPY of any trained 13-lang checkpoint:
  1. Balanced AdaBN recalibration (4x train13_v2 + 2x old_scans_train + 1x mozhi_train + 1x inline_math)
  2. Automatic CTC blank-bias sweep (head.bias[0]) jointly evaluated on val13 + old_scans_val
  3. Bounded cached-logit per-language script.bias optimization with en >= 0.0 (never degrades noisy English scans!)

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/weight_space_edit_v3.py \
      --ckpt research/full/retnet_13lang_d256_v6_balanced/best.pt \
      --out research/full/retnet_13lang_d256_v6_wsp3/wsp3_best.pt
"""
import argparse, copy, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Cfg, Rec
from train_13lang import load13
from weight_space_edit import adabn_recalibrate, eval_split


def collect_script_logits(net, px, off, lang, dev):
    net.eval()
    logits_all, labels_all = [], []
    order = np.argsort(np.diff(off))
    with torch.no_grad():
        for i in range(0, len(order), 64):
            ids = order[i:i + 64]
            W = int(max(off[j + 1] - off[j] for j in ids) + 3) // 4 * 4
            arr = np.full((len(ids), 32, W), 255, np.uint8)
            for n, j in enumerate(ids):
                arr[n, :, :off[j + 1] - off[j]] = px[:, off[j]:off[j + 1]]
            x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
            w = torch.tensor([int(off[j + 1] - off[j]) for j in ids], device=dev)
            logits_all.append(net(x, w)[1].cpu().numpy())
            labels_all.append(lang[ids])
    return np.concatenate(logits_all, axis=0), np.concatenate(labels_all, axis=0)


def script_acc_from_logits(logits, labels, delta_bias, n_lang):
    pred = (logits + delta_bias[None, :]).argmax(-1)
    ok = np.zeros(n_lang)
    tot = np.zeros(n_lang)
    for p, y in zip(pred, labels):
        tot[y] += 1
        if p == y:
            ok[y] += 1
    return ok / np.maximum(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    chars = ck["chars"]
    langs = ck["langs"]
    c = Cfg(**ck["cfg"])
    nc, nl = len(chars) + 1, len(langs)

    px_v, off_v, txt_v, lg_v, _ = load13("val13")
    px_ov, off_ov, txt_ov, lg_ov, _ = load13("old_scans_val")
    px_t, off_t, _, _, _ = load13("train13_v2")
    px_os, off_os, _, _, _ = load13("old_scans_train")
    px_m, off_m, _, _, _ = load13("inline_math")
    px_z, off_z, _, _, _ = load13("mozhi_train")

    net = Rec(c, nc, nl).to(dev)
    net.load_state_dict(ck["net"])

    # 1. Balanced AdaBN (all 13 langs + old_scans + Mozhi + inline_math)
    print("=== 1. Balanced AdaBN Recalibration ===", flush=True)
    adabn_splits = [(px_t, off_t)] * 4 + [(px_os, off_os)] * 2 + [(px_z, off_z), (px_m, off_m)]
    adabn_recalibrate(net, adabn_splits, dev, n_batches=56, bs=32)

    # 2. Joint CTC blank-bias sweep on val13 + old_scans_val
    print("=== 2. Joint CTC Blank-Bias Sweep (val13 + old_scans_val) ===", flush=True)
    b0_orig = float(net.head.bias.data[0].item())
    best_db, best_score = 0.0, 1e9
    for db in [0.0, -0.35, -0.60, -0.85, -1.10]:
        net.head.bias.data[0] = b0_orig + db
        v13_cer, _ = eval_split(net, px_v, off_v, txt_v, lg_v, chars, dev)
        os_cer, _ = eval_split(net, px_ov, off_ov, txt_ov, lg_ov, chars, dev)
        score = 0.5 * v13_cer + 0.5 * os_cer
        print(f"  db0={db:+.2f} -> val13={v13_cer*100:.2f}%  old_scans_val={os_cer*100:.2f}%  joint={score*100:.2f}%", flush=True)
        if score < best_score:
            best_score, best_db = score, db
    net.head.bias.data[0] = b0_orig + best_db
    print(f"  Selected db0={best_db:+.2f} (joint={best_score*100:.2f}%)", flush=True)

    # 3. Bounded Cached-Logit script.bias optimization (val13 + old_scans_val + mozhi_train subset, with en >= 0.0!)
    print("=== 3. Bounded Cached-Logit script.bias Optimization (val13 + old_scans_val + mozhi_train, en >= 0.0) ===", flush=True)
    logits_v, labels_v = collect_script_logits(net, px_v, off_v, lg_v, dev)
    logits_o, labels_o = collect_script_logits(net, px_ov, off_ov, lg_ov, dev)
    # Sample up to 2,500 real Mozhi training words (zero test leakage!) so real Indic book script routing is calibrated too
    px_z2, off_z2, _, lg_z2, _ = load13("mozhi_train")
    rng_z = np.random.default_rng(42)
    z_ids = rng_z.choice(len(lg_z2), size=min(2500, len(lg_z2)), replace=False)
    z_ids = np.sort(z_ids)
    # Collect logits on sampled mozhi_train indices
    net.eval()
    z_logs, z_labs = [], []
    with torch.no_grad():
        for i in range(0, len(z_ids), 64):
            ids = z_ids[i:i + 64]
            W = int(max(off_z2[j + 1] - off_z2[j] for j in ids) + 3) // 4 * 4
            arr = np.full((len(ids), 32, W), 255, np.uint8)
            for n, j in enumerate(ids):
                arr[n, :, :off_z2[j + 1] - off_z2[j]] = px_z2[:, off_z2[j]:off_z2[j + 1]]
            x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
            w = torch.tensor([int(off_z2[j + 1] - off_z2[j]) for j in ids], device=dev)
            z_logs.append(net(x, w)[1].cpu().numpy())
            z_labs.append(lg_z2[ids])
    logits = np.concatenate([logits_v, logits_o, np.concatenate(z_logs, axis=0)], axis=0)
    labels = np.concatenate([labels_v, labels_o, np.concatenate(z_labs, axis=0)], axis=0)

    delta = np.zeros(nl, dtype=np.float32)
    acc0 = script_acc_from_logits(logits, labels, delta, nl)
    print(f"  Before: mean_script_acc={acc0.mean()*100:.2f}%  " + " ".join(f"{l}:{a*100:.0f}" for l, a in zip(langs, acc0)), flush=True)
    best_ma = float(acc0.mean())
    for _ in range(3):
        for k in range(nl):
            cur = delta[k]
            best_v = cur
            lo = 0.0 if k == 0 else (-0.25 if langs[k] == "bn" else -2.5)  # protect en and bn from negative drift!
            for dv in np.linspace(-2.5, 3.5, 25):
                cand = float(np.clip(cur + dv, lo, 3.5))
                delta[k] = cand
                ma = float(script_acc_from_logits(logits, labels, delta, nl).mean())
                if ma > best_ma + 1e-6:
                    best_ma = ma
                    best_v = cand
            delta[k] = best_v
    acc1 = script_acc_from_logits(logits, labels, delta, nl)
    print(f"  After:  mean_script_acc={acc1.mean()*100:.2f}%  " + " ".join(f"{l}:{a*100:.0f}" for l, a in zip(langs, acc1)), flush=True)
    print("  delta script.bias:", " ".join(f"{l}:{d:+.2f}" for l, d in zip(langs, delta)), flush=True)
    net.script.bias.data += torch.from_numpy(delta).to(dev)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = copy.deepcopy(ck)
    payload["net"] = {k: v.cpu() for k, v in net.state_dict().items()}
    payload["wsp3_db0"] = best_db
    torch.save(payload, args.out)
    print(f"Saved WSP v3 copy -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
