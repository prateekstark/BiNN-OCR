"""Train BiPageUNet-Multi: Shared 1-bit Page Backbone with 8 Multi-Output Heads (~180 KB packed).

Output channels (at H/2 x W/2 = 352 x 256):
  0: line_core       1: line_full       2: heading         3: header_footer
  4: table_region    5: table_grid      6: display_math    7: column_gutter

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/train_pagenet_multi.py \
      --ckpt research/full/pagenet_multi --steps 4000 --bs 4 --base 32
"""
import argparse, math, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/stark/Projects/bayesbinn2.0")
from bayesbinn2.ste import STEBinaryConv2d
from page_net import BiBlock, model_size_bytes

CH_NAMES = ["core", "line", "head", "hf", "tbl", "tgrid", "math", "gutter"]


class BiPageUNetMulti(nn.Module):
    """Shared 1-bit U-Net page backbone driving 8 multi-task semantic/structure output heads."""
    def __init__(self, base=32, n_ch=8):
        super().__init__()
        self.base = base
        self.n_ch = n_ch
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 6
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.PReLU(c1),
        )
        self.e1 = nn.Sequential(BiBlock(c1, c1), BiBlock(c1, c1))
        self.e2 = nn.Sequential(BiBlock(c1, c2, stride=2), BiBlock(c2, c2))
        self.e3 = nn.Sequential(BiBlock(c2, c3, stride=2), BiBlock(c3, c3))
        self.e4 = nn.Sequential(BiBlock(c3, c4, stride=2), BiBlock(c4, c4))

        self.u3 = BiBlock(c4 + c3, c3)
        self.u2 = BiBlock(c3 + c2, c2)
        self.u1 = BiBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, n_ch, 1)

    def forward(self, x):
        s1 = self.e1(self.stem(x))
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        d3 = self.u3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], 1))
        d2 = self.u2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        d1 = self.u1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        return self.head(d1)


def multi_head_loss(logits, target):
    # Weighted BCE (boost sparse structural classes slightly) + per-channel Dice
    pos_w = torch.tensor([2.0, 1.5, 4.0, 5.0, 3.0, 5.0, 5.0, 3.0], device=logits.device).view(1, -1, 1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_w)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(0, 2, 3))
    denom = p.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3)) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    return bce + dice.mean()


def gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], timeout=3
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="research/data/pages_multi_train.npz")
    ap.add_argument("--val", default="research/data/pages_multi_val.npz")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lrL", type=float, default=5e-2)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    tr = np.load(a.data)
    va = np.load(a.val)
    tr_img, tr_msk = tr["img"], tr["mask"]
    va_img, va_msk = va["img"], va["mask"]
    n_ch = tr_msk.shape[1]

    net = BiPageUNetMulti(a.base, n_ch).to(a.device)
    print(f"BiPageUNet-Multi(base={a.base}, ch={n_ch}): ~{model_size_bytes(net)/1024:.1f} KB packed, train={len(tr_img)}, val={len(va_img)}", flush=True)

    lat = [p for p in net.parameters() if getattr(p, "_ste", False)]
    lat_ids = set(map(id, lat))
    real = [p for p in net.parameters() if id(p) not in lat_ids]
    opt = torch.optim.AdamW([
        {"params": real, "lr": a.lr, "weight_decay": 1e-2},
        {"params": lat, "lr": a.lrL, "weight_decay": 0.0},
    ])

    rng = np.random.default_rng(0)
    os.makedirs(a.ckpt, exist_ok=True)
    best_miou = 0.0
    start = 0
    last_pt = os.path.join(a.ckpt, "last.pt")
    if os.path.exists(last_pt):
        ck = torch.load(last_pt, map_location=a.device, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        best_miou = float(ck.get("best_miou", 0.0))
        print(f"Resumed BiPageUNet-Multi from step {start} (best_miou={best_miou:.4f})", flush=True)
    t0 = time.time()
    run_loss = 0.0

    for st in range(start + 1, a.steps + 1):
        f = min(1.0, st / 150.0) * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / a.steps)) + 1e-3
        opt.param_groups[0]["lr"] = a.lr * f
        opt.param_groups[1]["lr"] = a.lrL * f

        ids = rng.integers(0, len(tr_img), size=a.bs)
        x = 1.0 - torch.from_numpy(tr_img[ids]).to(a.device).float()[:, None] / 255.0
        y = torch.from_numpy(tr_msk[ids]).to(a.device).float()
        # Mild brightness/contrast/noise jitter
        x = (x * rng.uniform(0.82, 1.18) + rng.uniform(-0.08, 0.08) + torch.randn_like(x) * 0.015).clamp(0.0, 1.0)

        logits = net(x)
        loss = multi_head_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        with torch.no_grad():
            for p in lat:
                p.clamp_(-1.0, 1.0)
        run_loss = float(loss.item()) if st == 1 else 0.96 * run_loss + 0.04 * float(loss.item())

        if st % 250 == 0:
            thermal_guard(93, 80)

        if st % a.every == 0 or st == a.steps:
            net.eval()
            inter, union = np.zeros(n_ch), np.zeros(n_ch)
            with torch.no_grad():
                for i in range(0, len(va_img), a.bs):
                    xv = 1.0 - torch.from_numpy(va_img[i:i + a.bs]).to(a.device).float()[:, None] / 255.0
                    yv = va_msk[i:i + a.bs]
                    pv = (torch.sigmoid(net(xv)) > 0.5).cpu().numpy()
                    for c in range(n_ch):
                        inter[c] += np.logical_and(pv[:, c], yv[:, c]).sum()
                        union[c] += np.logical_or(pv[:, c], yv[:, c]).sum()
            ious = inter / np.maximum(union, 1.0)
            miou = float(ious.mean())
            sps = (st - start) / max(time.time() - t0, 1e-3)
            eta_m = (a.steps - st) / max(sps, 1e-3) / 60.0
            iou_str = " ".join(f"{CH_NAMES[c]}={ious[c]:.3f}" for c in range(n_ch))
            print(f"step {st:4d}/{a.steps} | loss={run_loss:.4f} | mIoU={miou:.4f} | {iou_str} | {sps:.2f} st/s | ETA {eta_m:.0f}m | GPU {gpu_temp()}C", flush=True)
            torch.save(dict(step=st, base=a.base, n_ch=n_ch, ch_names=CH_NAMES,
                            net=net.state_dict(), opt=opt.state_dict(), best_miou=max(best_miou, miou)),
                       last_pt)
            if miou > best_miou:
                best_miou = miou
                torch.save(dict(step=st, base=a.base, n_ch=n_ch, ch_names=CH_NAMES,
                                net=net.state_dict(), ious=ious.tolist(), miou=miou),
                           os.path.join(a.ckpt, "best.pt"))
                print(f"  [NEW BEST] mIoU={best_miou:.4f} -> {a.ckpt}/best.pt", flush=True)
            net.train()


if __name__ == "__main__":
    main()
