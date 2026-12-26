"""M5: Ultra-lightweight 1-bit BiUNet Page & Line Detector (~65 KB packed .binn).

Predicts 3 per-pixel channels at 1/2 input resolution (H/2 x W/2):
  ch 0: text-line core (shrunk vertically so dense lines never touch!)
  ch 1: full text-line mask (for tight bounding box expansion)
  ch 2: heading / table / non-body mask

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/page_net.py --data research/data/pages_train.npz \
      --val research/data/pages_val.npz --steps 3000 --ckpt research/full/pagenet_1bit
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bitorch_backend import STEBinaryConv2d


class BiBlock(nn.Module):
    """Bi-Real 1-bit 3x3 residual block (no depthwise convs; AVX2 friendly)."""
    def __init__(self, ic, oc, stride=1):
        super().__init__()
        self.conv = STEBinaryConv2d(ic, oc, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(oc)
        self.act = nn.PReLU(oc)
        self.stride = stride
        self.ic, self.oc = ic, oc

    def forward(self, x):
        h = F.avg_pool2d(x, self.stride) if self.stride > 1 else x
        if self.oc > self.ic:
            rep = (self.oc + self.ic - 1) // self.ic
            h = h.repeat(1, rep, 1, 1)[:, :self.oc]
        elif self.oc < self.ic:
            h = h[:, :self.oc]
        return self.act(self.bn(self.conv(x)) + h)


class BiPageUNet(nn.Module):
    """~400k 1-bit params (~65 KB packed) page line + region detector."""
    def __init__(self, base=24):
        super().__init__()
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
        self.head = nn.Conv2d(c1, 3, 1)

    def forward(self, x):
        s1 = self.e1(self.stem(x))               # H/2, W/2
        s2 = self.e2(s1)                         # H/4, W/4
        s3 = self.e3(s2)                         # H/8, W/8
        s4 = self.e4(s3)                         # H/16, W/16

        d3 = self.u3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], 1))
        d2 = self.u2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        d1 = self.u1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        return self.head(d1)


def dice_bce_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(2, 3))
    denom = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    return bce + dice.mean()


def model_size_bytes(net):
    total = 0.0
    for m in net.modules():
        for n, p in m.named_parameters(recurse=False):
            is_bin = isinstance(m, STEBinaryConv2d) and n == "weight"
            total += p.numel() * (1 / 8 if is_bin else 2)
    return int(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lrL", type=float, default=5e-2)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    tr = np.load(a.data)
    va = np.load(a.val)
    tr_img, tr_msk = tr["img"], tr["mask"]  # (N, H, W) u8, (N, 3, H/2, W/2) u8 (0/1)
    va_img, va_msk = va["img"], va["mask"]

    net = BiPageUNet(a.base).to(a.device)
    print(f"BiPageUNet(base={a.base}): ~{model_size_bytes(net)/1024:.1f} KB packed, train={len(tr_img)}, val={len(va_img)}", flush=True)

    lat = [p for p in net.parameters() if getattr(p, "_ste", False)]
    lat_ids = set(map(id, lat))
    real = [p for p in net.parameters() if id(p) not in lat_ids]
    opt = torch.optim.AdamW([
        {"params": real, "lr": a.lr, "weight_decay": 1e-2},
        {"params": lat, "lr": a.lrL, "weight_decay": 0.0},
    ])

    rng = np.random.default_rng(0)
    os.makedirs(a.ckpt, exist_ok=True)
    best_iou = 0.0
    t0 = time.time()
    run_loss = 0.0

    for st in range(a.steps):
        f = min(1.0, (st + 1) / 100.0) * 0.5 * (1.0 + math.cos(math.pi * st / a.steps)) + 1e-3
        opt.param_groups[0]["lr"] = a.lr * f
        opt.param_groups[1]["lr"] = a.lrL * f

        ids = rng.integers(0, len(tr_img), size=a.bs)
        x = 1.0 - torch.from_numpy(tr_img[ids]).to(a.device).float()[:, None] / 255.0
        y = torch.from_numpy(tr_msk[ids]).to(a.device).float()
        # Mild brightness/contrast jitter
        x = (x * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08)).clamp(0.0, 1.0)

        logits = net(x)
        loss = dice_bce_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        with torch.no_grad():
            for p in lat:
                p.clamp_(-1.0, 1.0)
        run_loss = loss.item() if st == 0 else 0.96 * run_loss + 0.04 * loss.item()

        if (st + 1) % 250 == 0 or st == 0:
            net.eval()
            inter, union = np.zeros(3), np.zeros(3)
            with torch.no_grad():
                for i in range(0, len(va_img), a.bs):
                    xv = 1.0 - torch.from_numpy(va_img[i:i + a.bs]).to(a.device).float()[:, None] / 255.0
                    yv = va_msk[i:i + a.bs]
                    pv = (torch.sigmoid(net(xv)) > 0.5).cpu().numpy()
                    for c in range(3):
                        inter[c] += np.logical_and(pv[:, c], yv[:, c]).sum()
                        union[c] += np.logical_or(pv[:, c], yv[:, c]).sum()
            ious = inter / np.maximum(union, 1.0)
            mean_iou = float(ious[:2].mean())
            print(f"step {st+1:4d} loss={run_loss:.4f} core_IoU={ious[0]:.4f} line_IoU={ious[1]:.4f} reg_IoU={ious[2]:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if mean_iou > best_iou:
                best_iou = mean_iou
                torch.save({"net": net.state_dict(), "base": a.base, "iou": mean_iou, "step": st + 1},
                           f"{a.ckpt}/best.pt")
            net.train()


if __name__ == "__main__":
    main()
