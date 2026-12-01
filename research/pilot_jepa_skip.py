"""Controlled 3-Arm A/B/C Scientific Pilot on 940MX GPU (~12 min total):
  Testing Strip-JEPA + Gated High-Res Skip for 1-bit RetNet OCR on old_scans_train -> old_scans_val!

  Arm A: Baseline 1-bit Rec (D=128, C2=32, C3=64, L=4, RetNet) — 2,500 supervised CTC steps
  Arm B: + Gated High-Res Skip (from b2, 8x1 stroke proj)       — 2,500 supervised CTC steps
  Arm C: Strip-JEPA (1,500 unlabelled steps, EMA teacher) + Gated High-Res Skip — 2,500 CTC steps

Usage:
  ~/anaconda3/envs/starkml/bin/python -u research/pilot_jepa_skip.py
"""
import copy, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Cfg, Rec
from train_13lang import load13, edit
from augment import mild, strong
from optim import make


class RecSkip(Rec):
    """1-bit Rec with an optional Gated High-Res Skip connection from b2 (1/4 width, 8 vertical rows)."""
    def __init__(self, c, n_cls, n_lang, use_skip=True):
        super().__init__(c, n_cls, n_lang)
        self.use_skip = use_skip
        if use_skip:
            self.skip_proj = nn.Sequential(
                nn.Conv2d(c.C2, c.D, (8, 1), bias=False),
                nn.BatchNorm2d(c.D),
                nn.PReLU(c.D),
            )
            self.skip_gate = nn.Linear(2 * c.D, c.D)
            nn.init.constant_(self.skip_gate.bias, 1.5)  # start leaning ~82% deep, ~18% shallow skip

    def encode_features(self, x, w, mask_spans=None, mask_tok=None):
        h2 = self.b2(self.stem(x))  # (B, C2, 8, T)
        h = self.bn(self.down(self.ad(self.b3(h2)))).squeeze(2).transpose(1, 2)  # (B, T, D)
        m = (torch.arange(h.shape[1], device=x.device)[None] < (w // 4)[:, None]).float()[..., None]
        h = h * m
        if mask_spans is not None and mask_tok is not None:
            # Replace masked horizontal strips with learnable [MASK] token before RetNet
            ms = mask_spans.unsqueeze(-1).float()  # (B, T, 1)
            h = h * (1.0 - ms) + mask_tok.view(1, 1, -1) * ms
            h = h * m
        sc = self.script(h.sum(1) / m.sum(1).clamp_min(1.0))
        r = sc.argmax(1)
        for b in self.mix:
            h = b(h, m, r)
        h_deep = self.norm(h)
        return h_deep, h2, m, sc

    def forward(self, x, w):
        h_deep, h2, m, sc = self.encode_features(x, w)
        if self.use_skip:
            h_skip = self.skip_proj(h2).squeeze(2).transpose(1, 2) * m
            g = torch.sigmoid(self.skip_gate(torch.cat([h_deep, h_skip], dim=-1)))
            h_out = g * h_deep + (1.0 - g) * h_skip
        else:
            h_out = h_deep
        return self.head(h_out), sc


def make_batch(ids, P, O, dev, aug_mode="mild"):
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


def sample_strip_mask(B, T, valid_t, dev, mask_ratio=0.35, span_len=4):
    """Mask contiguous horizontal 4-frame strips (16px = ~1-2 chars) inside valid_t."""
    mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
    for b in range(B):
        vt = int(valid_t[b].item())
        if vt <= span_len + 2:
            continue
        n_spans = max(1, int(round(vt * mask_ratio / span_len)))
        for _ in range(n_spans):
            s = int(torch.randint(0, max(1, vt - span_len), (1,)).item())
            mask[b, s:min(vt, s + span_len)] = True
    return mask


@torch.no_grad()
def eval_cer(net, px, off, texts, chars, dev):
    net.eval()
    order = np.argsort(np.diff(off))
    err = tot = 0
    for i in range(0, len(order), 64):
        ids = order[i:i + 64]
        x, w = make_batch(ids, px, off, dev, aug_mode="none")
        out = net(x, w)[0].argmax(-1).cpu().numpy()
        for n, j in enumerate(ids):
            q = out[n, :int(w[n]) // 4]
            q = [k for p, k in enumerate(q) if k and (p == 0 or k != q[p - 1])]
            hyp = "".join(chars[k - 1] for k in q)
            err += edit(hyp, texts[j])
            tot += len(texts[j])
    net.train()
    return err / max(1, tot)


def run_jepa_pretrain(net, px, off, dev, steps=1500, bs=32, seed=0):
    print(f"\n=== Strip-JEPA Pretraining ({steps} unlabelled steps, EMA teacher) ===", flush=True)
    rng = np.random.default_rng(seed)
    teacher = copy.deepcopy(net).to(dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    D = net.c.D
    mask_tok = nn.Parameter(torch.zeros(D, device=dev))
    nn.init.normal_(mask_tok, std=0.02)
    predictor = nn.Sequential(
        nn.Linear(D, D),
        nn.GELU(),
        nn.Linear(D, D),
    ).to(dev)

    # Optimize student backbone + mask_tok + predictor (skip disconnected during JEPA!)
    opts, _ = make(net, "adam", lr=1.5e-3, lrL=4e-2)
    opt_p = torch.optim.AdamW([mask_tok] + list(predictor.parameters()), lr=1.5e-3, weight_decay=1e-2)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]

    t0 = time.time()
    ema_loss = 0.0
    for st in range(1, steps + 1):
        f = min(1.0, st / 150.0) * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / steps)) + 1e-3
        for o, bl in zip(opts, base_lr):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * f
        opt_p.param_groups[0]["lr"] = 1.5e-3 * f

        ids = rng.integers(0, len(off) - 1, size=bs)
        aug = "strong" if rng.random() < 0.35 else "mild"
        x, w = make_batch(ids, px, off, dev, aug_mode=aug)
        T = x.shape[-1] // 4
        m_span = sample_strip_mask(bs, T, w // 4, dev, mask_ratio=0.35, span_len=4)

        with torch.no_grad():
            z_tgt, _, _, _ = teacher.encode_features(x, w)
            z_tgt = F.layer_norm(z_tgt, (D,))

        h_stu, _, _, _ = net.encode_features(x, w, mask_spans=m_span, mask_tok=mask_tok)
        z_pred = predictor(h_stu)

        # Compute cosine + SmoothL1 loss strictly on masked strips
        if m_span.any():
            zp = z_pred[m_span]
            zt = z_tgt[m_span]
            loss = F.smooth_l1_loss(zp, zt) + (1.0 - F.cosine_similarity(zp, zt, dim=-1).mean())
        else:
            loss = z_pred.sum() * 0.0

        for o in opts:
            o.zero_grad()
        opt_p.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        for o in opts:
            o.step()
        opt_p.step()

        # EMA update teacher
        mom = 0.990 + 0.008 * (st / steps)
        with torch.no_grad():
            for pt, ps in zip(teacher.parameters(), net.parameters()):
                pt.data.mul_(mom).add_(ps.data, alpha=1.0 - mom)
            for bt, bs_buf in zip(teacher.buffers(), net.buffers()):
                bt.copy_(bs_buf)

        ema_loss = 0.95 * ema_loss + 0.05 * float(loss.item()) if st > 1 else float(loss.item())
        if st % 500 == 0:
            print(f"  [JEPA] step {st:4d}/{steps} | loss={ema_loss:.4f} | {time.time()-t0:.1f}s", flush=True)


def run_supervised(label, net, px_tr, off_tr, txt_tr, px_va, off_va, txt_va, chars, idx, dev, steps=2500, bs=32, seed=0):
    print(f"\n=== {label} ({steps} supervised CTC steps) ===", flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opts, _ = make(net, "adam", lr=1.5e-3, lrL=4e-2)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]
    t0 = time.time()
    hist = {}
    for st in range(1, steps + 1):
        f = min(1.0, st / 150.0) * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / steps)) + 1e-3
        for o, bl in zip(opts, base_lr):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * f

        ids = rng.integers(0, len(txt_tr), size=bs)
        aug = "strong" if rng.random() < 0.30 else "mild"
        x, w = make_batch(ids, px_tr, off_tr, dev, aug_mode=aug)
        tgt = [torch.tensor([idx[ch] for ch in txt_tr[i] if ch in idx], dtype=torch.long) for i in ids]
        tl = torch.tensor([len(t) for t in tgt], dtype=torch.long)
        y = torch.cat(tgt).to(dev)

        logits, _ = net(x, w)
        lp = logits.log_softmax(-1).transpose(0, 1)
        il = (w // 4).clamp_min(1).cpu()
        loss = F.ctc_loss(lp, y, il, tl, blank=0, zero_infinity=True)

        for o in opts:
            o.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        for o in opts:
            o.step()

        if st % 500 == 0:
            cer = eval_cer(net, px_va, off_va, txt_va, chars, dev)
            hist[st] = cer
            gate_info = ""
            if getattr(net, "use_skip", False):
                g_val = float(torch.sigmoid(net.skip_gate.bias).mean().item())
                gate_info = f" | gate_deep={g_val:.2f}"
            print(f"  [{label}] step {st:4d}/{steps} | loss={float(loss.item()):.3f} | old_scans_val CER={cer*100:.2f}%{gate_info} | {time.time()-t0:.1f}s", flush=True)
    return hist


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    px_tr, off_tr, txt_tr, _, langs = load13("old_scans_train")
    px_va, off_va, txt_va, _, _ = load13("old_scans_val")
    chars = sorted(set("".join(txt_tr)) | set("".join(txt_va)))
    idx = {ch: i + 1 for i, ch in enumerate(chars)}
    nc, nl = len(chars) + 1, len(langs)

    c = Cfg(w="ste", mixer="retnet", abits=8, C2=32, C3=64, D=128, L=4, heads=4)
    print(f"Pilot config: D={c.D}, C2={c.C2}, C3={c.C3}, L={c.L}, chars={len(chars)}, train={len(txt_tr)}, val={len(txt_va)}", flush=True)

    # Arm A: Baseline (no skip, no JEPA)
    torch.manual_seed(0)
    net_a = RecSkip(c, nc, nl, use_skip=False).to(dev)
    hist_a = run_supervised("Arm A (Baseline)", net_a, px_tr, off_tr, txt_tr, px_va, off_va, txt_va, chars, idx, dev)

    # Arm B: + Gated High-Res Skip (no JEPA)
    torch.manual_seed(0)
    net_b = RecSkip(c, nc, nl, use_skip=True).to(dev)
    hist_b = run_supervised("Arm B (+Gated Skip)", net_b, px_tr, off_tr, txt_tr, px_va, off_va, txt_va, chars, idx, dev)

    # Arm C: Strip-JEPA Pretrained + Gated High-Res Skip
    torch.manual_seed(0)
    net_c = RecSkip(c, nc, nl, use_skip=True).to(dev)
    run_jepa_pretrain(net_c, px_tr, off_tr, dev, steps=1500, bs=32, seed=0)
    hist_c = run_supervised("Arm C (JEPA + Skip)", net_c, px_tr, off_tr, txt_tr, px_va, off_va, txt_va, chars, idx, dev)

    print("\n=== CONTROLLED 3-ARM PILOT SUMMARY (old_scans_val CER %, lower is better) ===", flush=True)
    print("  Step | Arm A (Base) | Arm B (+Skip) | Arm C (JEPA+Skip) | Delta C vs A", flush=True)
    for st in sorted(hist_a.keys()):
        a, b, cc = hist_a[st] * 100, hist_b[st] * 100, hist_c[st] * 100
        print(f"  {st:4d} |    {a:6.2f}%   |    {b:6.2f}%    |      {cc:6.2f}%      |   {cc - a:+6.2f}%", flush=True)


if __name__ == "__main__":
    main()
