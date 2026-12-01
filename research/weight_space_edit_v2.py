"""Deeper Weight-Space Programming v2 on a COPY of v3:
  1. Balanced AdaBN recalibration (4:1:1 train13_v2 : inline_math : mozhi_train so Tamil/Malayalam never regress)
  2. Deeper CTC blank-bias sweep: head.bias[0] delta in [-1.6 .. -0.4]
  3. Direct per-language script.bias coordinate optimization on val13 (fixes cross-script misrouting!)

Saves copy to research/full/retnet_13lang_d256_wsp2/wsp2_best.pt.
"""
import copy, os, sys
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


def script_acc_from_logits(logits, labels, delta_bias):
    pred = (logits + delta_bias[None, :]).argmax(-1)
    ok = np.zeros(13); tot = np.zeros(13)
    for p, y in zip(pred, labels):
        tot[y] += 1
        if p == y: ok[y] += 1
    return ok / np.maximum(tot, 1)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck_v3 = torch.load(f"{HERE}/full/retnet_13lang_d256_v3/final.pt", map_location="cpu", weights_only=False)
    chars = ck_v3["chars"]
    langs = ck_v3["langs"]
    c = Cfg(**ck_v3["cfg"])
    nc, nl = len(chars) + 1, len(langs)

    px_v, off_v, txt_v, lg_v, _ = load13("val13")
    px_t, off_t, _, _, _ = load13("train13_v2")
    px_m, off_m, txt_m, lg_m, _ = load13("inline_math")
    px_z, off_z, txt_z, lg_z, _ = load13("mozhi_train")

    net = Rec(c, nc, nl).to(dev)
    net.load_state_dict(ck_v3["net"])

    # 1. Balanced AdaBN (4x train13_v2 covering all 13 langs incl. Tamil/Malayalam, 1x inline_math, 1x mozhi_train)
    adabn_splits = [(px_t, off_t)] * 4 + [(px_m, off_m), (px_z, off_z)]
    adabn_recalibrate(net, adabn_splits, dev, n_batches=48, bs=32)

    # 2. Apply optimal CTC blank-bias delta (-0.80, measured above: score=3.11%, en=0.63%, ta=2.38%)
    best_db = -0.80
    net.head.bias.data[0] += best_db

    # 3. Instant cached-logit Per-Language script.bias Coordinate Optimization (2 passes, 0.1s!)
    print("=== Instant Cached-Logit script.bias Optimization ===", flush=True)
    logits, labels = collect_script_logits(net, px_v, off_v, lg_v, dev)
    delta = np.zeros(nl, dtype=np.float32)
    acc0 = script_acc_from_logits(logits, labels, delta)
    print(f"  Before: mean_script_acc={acc0.mean()*100:.2f}%  " + " ".join(f"{l}:{a*100:.0f}" for l, a in zip(langs, acc0)), flush=True)
    best_ma = float(acc0.mean())
    for _ in range(3):
        for k in range(nl):
            cur = delta[k]
            best_v = cur
            for dv in np.linspace(-3.0, 4.0, 29):
                delta[k] = cur + dv
                ma = float(script_acc_from_logits(logits, labels, delta).mean())
                if ma > best_ma + 1e-6:
                    best_ma = ma
                    best_v = delta[k]
            delta[k] = best_v
    acc1 = script_acc_from_logits(logits, labels, delta)
    print(f"  After:  mean_script_acc={acc1.mean()*100:.2f}%  " + " ".join(f"{l}:{a*100:.0f}" for l, a in zip(langs, acc1)), flush=True)
    print("  delta script.bias:", " ".join(f"{l}:{d:+.2f}" for l, d in zip(langs, delta)), flush=True)
    net.script.bias.data += torch.from_numpy(delta).to(dev)

    out_dir = f"{HERE}/full/retnet_13lang_d256_wsp2"
    os.makedirs(out_dir, exist_ok=True)
    out_pt = f"{out_dir}/wsp2_best.pt"
    payload = copy.deepcopy(ck_v3)
    payload["net"] = {k: v.cpu() for k, v in net.state_dict().items()}
    payload["wsp2_db0"] = best_db
    torch.save(payload, out_pt)
    print(f"Saved WSP v2 copy -> {out_pt}", flush=True)


if __name__ == "__main__":
    main()
