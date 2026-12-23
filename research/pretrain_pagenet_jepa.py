"""Block-JEPA self-supervised pretraining for the PageNet-Multi 1-bit encoder (stem -> e4).

Idea (I-JEPA adapted to document layout):
  * Context view  : the page with whole layout blocks / partial blocks / ink-bearing rectangles blanked
                    out IN PIXEL SPACE (so no conv receptive field can peek at the hidden content).
  * Target        : EMA-teacher e4 features (1/16 res, 44 x 32 grid for 704 x 512 pages) of the full page,
                    LayerNorm'ed over channels, read only at the hidden grid cells.
  * Predictor     : small full-precision dilated-conv net over the student e4 grid (mask token + 2D pos
                    embedding at hidden cells). Discarded after pretraining.
  * Anti-collapse : EMA teacher + VICReg variance/covariance term on student context features.

Masks are label-free: layout blocks are connected components of the ink-occupancy map on the 16-px grid,
so any page source works (DocLayNet / synthetic images are used for their pixels only, never their labels;
--img-dir accepts raw scans or rendered PDF pages).

A linear probe (frozen teacher e4 -> 1x1 conv) on DocLayNet {heading, header/footer, table, display_math}
is run every --probe-every steps as a cheap read-out of layout semantics; it trains on a train subset
and reports IoU on doclaynet_val. Step 0 gives the baseline for the chosen init.

Output: <ckpt>/init_for_finetune.pt holds a full BiPageUNetMulti state_dict (encoder from JEPA, decoder
from --init or random), loadable unchanged by train_pagenet_multi.py --init.

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/pretrain_pagenet_jepa.py \
      --ckpt research/full/pagenet_jepa --steps 6000 --bs 8
  ~/anaconda3/envs/starkml/bin/python -u research/train_pagenet_multi.py \
      --init research/full/pagenet_jepa/init_for_finetune.pt --ckpt research/full/pagenet_multi_v5_jepa \
      --doclaynet research/data/doclaynet_train.npz --doclaynet-val research/data/doclaynet_val.npz
"""
import argparse, copy, glob, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_pagenet_multi import BiPageUNetMulti, CH_NAMES, gpu_temp, thermal_guard

ENC = ("stem", "e1", "e2", "e3", "e4")
GRID = 16                    # e4 stride
H_IN, W_IN = 704, 512
PROBE_CH = [2, 3, 4, 6]      # DocLayNet-annotated channels: head, hf, tbl, math


def encode(net, x):
    return net.e4(net.e3(net.e2(net.e1(net.stem(x)))))


def enc_params(net):
    return [p for n in ENC for p in getattr(net, n).parameters()]


# ----------------------------------------------------------------------------------------------- data
def load_pages(a):
    srcs = []
    for path in [p for p in a.pages.split(",") if p]:
        d = np.load(path)
        img = d["img"]  # only the image array is read from the npz; masks/labels are never touched
        if a.max_per_source and len(img) > a.max_per_source:
            img = img[np.random.default_rng(1).choice(len(img), a.max_per_source, replace=False)]
        assert img.shape[1:] == (H_IN, W_IN), f"{path}: expected (N,{H_IN},{W_IN}), got {img.shape}"
        srcs.append(img)
        print(f"Loaded {len(img)} unlabelled pages from {path}", flush=True)
    files = []
    if a.img_dir:
        for ext in ("png", "jpg", "jpeg", "tif", "tiff"):
            files += glob.glob(os.path.join(a.img_dir, "**", f"*.{ext}"), recursive=True)
        files.sort()
        print(f"Found {len(files)} raw page images under {a.img_dir} (loaded lazily)", flush=True)
    return srcs, files


def read_image(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L").resize((W_IN, H_IN), Image.BILINEAR), np.uint8)


def sample_batch(srcs, files, bs, rng):
    n_arr = sum(len(s) for s in srcs)
    out = np.empty((bs, H_IN, W_IN), np.uint8)
    for b in range(bs):
        k = int(rng.integers(0, n_arr + len(files)))
        if k >= n_arr:
            out[b] = read_image(files[k - n_arr])
            continue
        for s in srcs:
            if k < len(s):
                out[b] = s[k]
                break
            k -= len(s)
    return out


# ---------------------------------------------------------------------------------------------- masks
def ink_grid(img, thr=160, occ=0.012):
    """(H,W) uint8 page -> (Hg,Wg) ink density and occupancy on the 16-px e4 grid."""
    hg, wg = img.shape[0] // GRID, img.shape[1] // GRID
    ink = (img[:hg * GRID, :wg * GRID] < thr).reshape(hg, GRID, wg, GRID).mean(axis=(1, 3))
    return ink, ink > occ


def layout_blocks(occ):
    lab, n = ndimage.label(occ)
    return [(sl[0].start, sl[0].stop, sl[1].start, sl[1].stop) for sl in ndimage.find_objects(lab)][:n]


def sample_targets(img, rng, n_targets=4, max_frac=0.55, p_block=0.40, p_part=0.30):
    """Layout-aware target cells on the e4 grid. Returns bool (Hg, Wg); True = hidden from student."""
    dens, occ = ink_grid(img)
    hg, wg = occ.shape
    N = hg * wg
    blocks = layout_blocks(occ)
    whole = [b for b in blocks if 6 <= (b[1] - b[0]) * (b[3] - b[2]) <= 0.30 * N]
    large = [b for b in blocks if (b[1] - b[0]) * (b[3] - b[2]) >= 12 and (b[1] - b[0]) >= 2 and (b[3] - b[2]) >= 2]
    m = np.zeros((hg, wg), bool)
    for _ in range(n_targets):
        r = rng.random()
        box = None
        if r < p_block and whole:
            box = whole[int(rng.integers(len(whole)))]
        elif r < p_block + p_part and large:
            y0, y1, x0, x1 = large[int(rng.integers(len(large)))]
            f = rng.uniform(0.3, 0.6)
            if rng.random() < 0.5:   # split columns: e.g. hide right part of a table
                c = x0 + max(1, int(round((x1 - x0) * f)))
                box = (y0, y1, c, x1) if rng.random() < 0.5 else (y0, y1, x0, c)
            else:                    # split rows: hide lower/upper part of a block
                c = y0 + max(1, int(round((y1 - y0) * f)))
                box = (c, y1, x0, x1) if rng.random() < 0.5 else (y0, c, x0, x1)
        if box is None:              # fallback: I-JEPA-style rectangle that covers some ink
            for _try in range(6):
                area = rng.uniform(0.05, 0.15) * N
                ar = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
                h = int(np.clip(round(math.sqrt(area * ar)), 2, hg - 1))
                w = int(np.clip(round(math.sqrt(area / ar)), 2, wg - 1))
                y0, x0 = int(rng.integers(0, hg - h + 1)), int(rng.integers(0, wg - w + 1))
                box = (y0, y0 + h, x0, x0 + w)
                if dens[box[0]:box[1], box[2]:box[3]].mean() > 0.02:
                    break
        cand = m.copy()
        cand[box[0]:box[1], box[2]:box[3]] = True
        if cand.mean() <= max_frac:
            m = cand
    if not m.any():                  # always hide something
        y0, x0 = int(rng.integers(0, hg - 4)), int(rng.integers(0, wg - 4))
        m[y0:y0 + 4, x0:x0 + 4] = True
    return m


def jitter(x, rng, noise=0.018):
    gx = torch.linspace(-1, 1, x.shape[-1], device=x.device)[None, None, None, :]
    return (x * rng.uniform(0.75, 1.20) + rng.uniform(-0.09, 0.12) * gx + torch.randn_like(x) * noise).clamp(0.0, 1.0)


# ------------------------------------------------------------------------------------------ predictor
class Predictor(nn.Module):
    """Full-precision dilated-conv predictor on the e4 grid (discarded after pretraining)."""
    def __init__(self, c_in, width=128, grid=(H_IN // GRID, W_IN // GRID), dil=(1, 2, 4, 8, 4, 2, 1)):
        super().__init__()
        self.inp = nn.Conv2d(c_in, width, 1)
        self.mask_tok = nn.Parameter(torch.zeros(1, width, 1, 1))
        self.pos = nn.Parameter(torch.zeros(1, width, *grid))
        nn.init.normal_(self.mask_tok, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.GroupNorm(8, width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=d, dilation=d)) for d in dil)
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.Conv2d(width, c_in, 1))

    def forward(self, z, m):
        h = self.inp(z)
        h = torch.where(m[:, None], self.mask_tok.expand_as(h), h)
        pos = self.pos if self.pos.shape[-2:] == h.shape[-2:] else F.interpolate(self.pos, size=h.shape[-2:], mode="bilinear", align_corners=False)
        h = h + pos
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)


def ln_c(z):
    """LayerNorm over channels of an NCHW map (no affine): the I-JEPA target normalisation."""
    return F.layer_norm(z.permute(0, 2, 3, 1), z.shape[1:2]).permute(0, 3, 1, 2)


def vicreg(tok, eps=1e-4):
    """tok: (n, D). Variance hinge (std >= 1 per channel) + off-diagonal CORRELATION penalty.
    Correlation instead of VICReg's raw covariance: e4 features are not unit-scale, and raw covariance
    (~800 at init) would swamp the prediction loss."""
    tok = tok - tok.mean(0)
    std = torch.sqrt(tok.var(0) + eps)
    var_l = F.relu(1.0 - std).mean()
    z = tok / std
    corr = (z.T @ z) / max(tok.shape[0] - 1, 1)
    off = corr - torch.diag(torch.diag(corr))
    return var_l, off.pow(2).sum() / tok.shape[1]


@torch.no_grad()
def feat_stats(z, n=2048):
    tok = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
    tok = tok[torch.randperm(tok.shape[0], device=tok.device)[:n]].float()
    std = tok.std(0).mean().item()
    s = torch.linalg.svdvals(tok - tok.mean(0))
    p = s / s.sum().clamp_min(1e-8)
    erank = math.exp(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
    return std, erank


# ----------------------------------------------------------------------------------------- lin probe
class LinearProbe:
    """Frozen e4 features -> 1x1 conv for DocLayNet {head, hf, tbl, math} at 1/16 resolution."""
    def __init__(self, dl_train, dl_val, n_tr, n_va, dev, bs):
        self.dev, self.bs = dev, bs
        rng = np.random.default_rng(7)
        self.tr = self._load(dl_train, n_tr, rng)
        self.va = self._load(dl_val, n_va, rng)
        print(f"Linear probe: {len(self.tr[0])} train / {len(self.va[0])} val DocLayNet pages", flush=True)

    @staticmethod
    def _load(path, n, rng):
        d = np.load(path)
        img = d["img"]
        ids = np.sort(rng.choice(len(img), min(n, len(img)), replace=False))
        if "mask_pk" in d:   # unpack only the selected pages (all of DocLayNet train would be ~3.4 GB)
            msk = np.unpackbits(d["mask_pk"][ids][:, PROBE_CH], axis=-1)[..., :W_IN // 2]
        else:
            msk = d["mask"][ids][:, PROBE_CH]
        y = torch.from_numpy(msk.astype(np.float32))                                # (n,4,352,256) at 1/2 res
        y = (F.avg_pool2d(y, GRID // 2) > 0.25).float()                            # -> (n,4,44,32)
        return img[ids], y

    @torch.no_grad()
    def _feats(self, enc_net, img):
        out = []
        for i in range(0, len(img), self.bs):
            x = 1.0 - torch.from_numpy(img[i:i + self.bs]).to(self.dev).float()[:, None] / 255.0
            out.append(encode(enc_net, x).float())
        return torch.cat(out)

    def run(self, enc_net, steps=300):
        was = enc_net.training
        enc_net.eval()
        ftr, fva = self._feats(enc_net, self.tr[0]), self._feats(enc_net, self.va[0])
        mu = ftr.mean(dim=(0, 2, 3), keepdim=True)
        sd = ftr.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
        ftr, fva = (ftr - mu) / sd, (fva - mu) / sd
        ytr, yva = self.tr[1].to(self.dev), self.va[1].to(self.dev)
        probe = nn.Conv2d(ftr.shape[1], len(PROBE_CH), 1).to(self.dev)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-3)
        pw = torch.tensor([4.0, 5.0, 3.0, 5.0], device=self.dev).view(1, -1, 1, 1)
        with torch.enable_grad():
            for _ in range(steps):
                loss = F.binary_cross_entropy_with_logits(probe(ftr), ytr, pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            p = probe(fva) > 0
            t = yva > 0.5
            inter = (p & t).sum(dim=(0, 2, 3)).float()
            union = (p | t).sum(dim=(0, 2, 3)).float().clamp_min(1.0)
            ious = (inter / union).cpu().numpy()
        enc_net.train(was)
        return ious


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="research/data/doclaynet_train.npz,research/data/pages_multi_v3_train.npz",
                    help="comma-separated npz files with an 'img' (N,704,512) uint8 array; labels are ignored")
    ap.add_argument("--img-dir", default="", help="optional folder of raw page images (scans / rendered PDFs)")
    ap.add_argument("--max-per-source", type=int, default=0)
    ap.add_argument("--probe-train", default="research/data/doclaynet_train.npz")
    ap.add_argument("--probe-val", default="research/data/doclaynet_val.npz")
    ap.add_argument("--probe-n-train", type=int, default=192)
    ap.add_argument("--probe-n-val", type=int, default=128)
    ap.add_argument("--probe-every", type=int, default=1000)
    ap.add_argument("--init", default="", help="optional full PageNet-Multi ckpt (e.g. v4 best.pt) to start from")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--n-ch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--lrL", type=float, default=2.0e-2)
    ap.add_argument("--ema0", type=float, default=0.996)
    ap.add_argument("--ema1", type=float, default=1.0)
    ap.add_argument("--n-targets", type=int, default=4)
    ap.add_argument("--max-mask", type=float, default=0.55)
    ap.add_argument("--vic", type=float, default=0.1, help="weight of VICReg variance term (correlation term x0.04)")
    ap.add_argument("--pred-width", type=int, default=128)
    ap.add_argument("--export", choices=("teacher", "student"), default="teacher")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = a.device
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    probe = None   # built before load_pages: it reads full npz arrays transiently and keeps only a subset (peak RAM)
    if a.probe_every > 0 and os.path.exists(a.probe_train) and os.path.exists(a.probe_val):
        probe = LinearProbe(a.probe_train, a.probe_val, a.probe_n_train, a.probe_n_val, dev, a.bs)
    srcs, files = load_pages(a)
    assert sum(len(s) for s in srcs) + len(files) > 0, "no pages"

    net = BiPageUNetMulti(a.base, a.n_ch).to(dev)
    if a.init:
        ck0 = torch.load(a.init, map_location=dev, weights_only=False)
        net.load_state_dict(ck0["net"])
        print(f"Init from {a.init} (miou={ck0.get('miou', 0.0):.4f})", flush=True)
    teacher = copy.deepcopy(net)
    for p in teacher.parameters():
        p.requires_grad_(False)
    c4 = a.base * 6
    pred = Predictor(c4, a.pred_width).to(dev)

    enc = enc_params(net)
    lat = [p for p in enc if getattr(p, "_ste", False)]
    lat_ids = set(map(id, lat))
    real = [p for p in enc if id(p) not in lat_ids] + list(pred.parameters())
    opt = torch.optim.AdamW([
        {"params": real, "lr": a.lr, "weight_decay": 1e-2},
        {"params": lat, "lr": a.lrL, "weight_decay": 0.0},
    ])
    t_enc = enc_params(teacher)
    s_bufs = [b for n in ENC for b in getattr(net, n).buffers()]
    t_bufs = [b for n in ENC for b in getattr(teacher, n).buffers()]

    os.makedirs(a.ckpt, exist_ok=True)
    last_pt = os.path.join(a.ckpt, "last.pt")
    start = 0
    if os.path.exists(last_pt):
        ck = torch.load(last_pt, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"])
        teacher.load_state_dict(ck["teacher"])
        pred.load_state_dict(ck["pred"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        rng = np.random.default_rng(a.seed + start)
        print(f"Resumed Block-JEPA from step {start}", flush=True)

    if probe is not None:
        if start == 0:
            ious = probe.run(teacher)
            print(f"[probe] step 0 | mIoU={ious.mean():.4f} (hd={ious[0]:.3f} hf={ious[1]:.3f} tbl={ious[2]:.3f} math={ious[3]:.3f})", flush=True)

    def export(step):
        src = teacher if a.export == "teacher" else net
        full = copy.deepcopy(net.state_dict())          # decoder from --init (or random)
        for k, v in src.state_dict().items():
            if k.split(".")[0] in ENC:
                full[k] = v.detach().clone()
        torch.save(dict(step=step, base=a.base, n_ch=a.n_ch, ch_names=CH_NAMES, net=full, miou=0.0,
                        jepa=dict(steps=a.steps, export=a.export, init=a.init)),
                   os.path.join(a.ckpt, "init_for_finetune.pt"))

    print(f"Block-JEPA: base={a.base} e4={c4}ch grid={H_IN // GRID}x{W_IN // GRID} bs={a.bs} steps={a.steps} "
          f"pred={sum(p.numel() for p in pred.parameters()) / 1e6:.2f}M params", flush=True)
    net.train(); teacher.train(); pred.train()
    t0, run = time.time(), None
    for st in range(start + 1, a.steps + 1):
        f = min(1.0, st / 300.0) * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / a.steps)) + 1e-3
        opt.param_groups[0]["lr"] = a.lr * f
        opt.param_groups[1]["lr"] = a.lrL * f
        mom = a.ema1 - (a.ema1 - a.ema0) * 0.5 * (1.0 + math.cos(math.pi * st / a.steps))

        imgs = sample_batch(srcs, files, a.bs, rng)
        m_np = np.stack([sample_targets(im, rng, a.n_targets, a.max_mask) for im in imgs])
        m = torch.from_numpy(m_np).to(dev)                                            # (B, Hg, Wg)
        x = 1.0 - torch.from_numpy(imgs).to(dev).float()[:, None] / 255.0
        x_t = jitter(x, rng, noise=0.010)
        m_px = m[:, None].float().repeat_interleave(GRID, 2).repeat_interleave(GRID, 3)
        x_s = jitter(x, rng) * (1.0 - m_px) + m_px * (torch.rand_like(x) * 0.03)       # blank paper in pixel space

        with torch.no_grad():
            z_t = ln_c(encode(teacher, x_t))
        z_s = encode(net, x_s)
        z_p = pred(z_s, m)

        sel = m[:, None].expand_as(z_p)
        l_pred = F.mse_loss(z_p[sel], z_t[sel])
        tok = z_s.permute(0, 2, 3, 1)[(~m)]
        tok = tok[torch.randperm(tok.shape[0], device=dev)[:2048]]
        l_var, l_cov = vicreg(tok)
        loss = l_pred + a.vic * (l_var + 0.04 * l_cov)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc + list(pred.parameters()), 5.0)
        opt.step()
        with torch.no_grad():
            for p in lat:
                p.clamp_(-1.0, 1.0)
            for pt, ps in zip(t_enc, enc):
                pt.mul_(mom).add_(ps.detach(), alpha=1.0 - mom)
            for bt, bs_ in zip(t_bufs, s_bufs):
                bt.copy_(bs_)

        cur = np.array([loss.item(), l_pred.item(), l_var.item(), l_cov.item(), m_np.mean()])
        run = cur if run is None else 0.96 * run + 0.04 * cur
        if st % 200 == 0 and dev.startswith("cuda"):
            thermal_guard(93, 80)

        if st % a.every == 0 or st == a.steps:
            std, erank = feat_stats(z_t)
            sps = (st - start) / max(time.time() - t0, 1e-3)
            print(f"step {st:5d}/{a.steps} | loss={run[0]:.4f} pred={run[1]:.4f} var={run[2]:.3f} cov={run[3]:.3f} "
                  f"| mask={run[4]*100:.0f}% | tgt std={std:.3f} erank={erank:.1f}/{c4} | ema={mom:.4f} "
                  f"| {sps:.2f} st/s | ETA {(a.steps - st) / max(sps, 1e-3) / 60:.0f}m | GPU {gpu_temp()}C", flush=True)
            torch.save(dict(step=st, net=net.state_dict(), teacher=teacher.state_dict(), pred=pred.state_dict(),
                            opt=opt.state_dict()), last_pt)
            export(st)
            net.train(); teacher.train()
        if probe is not None and (st % a.probe_every == 0 or st == a.steps):
            ious = probe.run(teacher)
            print(f"[probe] step {st} | mIoU={ious.mean():.4f} (hd={ious[0]:.3f} hf={ious[1]:.3f} tbl={ious[2]:.3f} math={ious[3]:.3f})", flush=True)
            teacher.train()

    print(f"Done. Fine-tune init: {os.path.join(a.ckpt, 'init_for_finetune.pt')} ({a.export} encoder)", flush=True)


if __name__ == "__main__":
    main()
