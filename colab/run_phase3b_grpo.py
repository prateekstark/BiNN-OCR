import json, math, os, struct, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class STEBinaryConv2d(nn.Conv2d):
    def __init__(self, in_c, out_c, k, stride=1, padding=0, dilation=1, bias=False):
        super().__init__(in_c, out_c, k, stride=stride, padding=padding, dilation=dilation, bias=bias)
        self.alpha = nn.Parameter(torch.ones(out_c) * 0.1)
        self.weight._ste = True
    def forward(self, x):
        w = self.weight
        wb = w + (torch.where(w >= 0, 1.0, -1.0) - w).detach()
        wb = wb * self.alpha.view(-1, 1, 1, 1)
        return self._conv_forward(x, wb, self.bias)

class STEBinaryLinear(nn.Linear):
    def __init__(self, in_f, out_f, bias=False):
        super().__init__(in_f, out_f, bias=bias)
        self.alpha = nn.Parameter(torch.ones(out_f) * 0.1)
        self.weight._ste = True
    def forward(self, x):
        w = self.weight
        wb = w + (torch.where(w >= 0, 1.0, -1.0) - w).detach()
        wb = wb * self.alpha.view(-1, 1)
        return F.linear(x, wb, self.bias)

def fq8(w):
    s = w.detach().flatten(1).abs().amax(1).clamp_min(1e-8) / 127.0
    s = s.view(-1, *[1] * (w.dim() - 1))
    return w + ((w / s).round().clamp(-127, 127) * s - w).detach()

class Int8Conv2d(nn.Conv2d):
    def forward(self, x): return self._conv_forward(x, fq8(self.weight), self.bias)

class Int8Linear(nn.Linear):
    def forward(self, x): return F.linear(x, fq8(self.weight), self.bias)

DTYPE_F32, DTYPE_F16, DTYPE_I8, DTYPE_U8, DTYPE_BIT1, DTYPE_UTF8 = 0, 1, 2, 3, 4, 5

def pack_bit1(w_tensor):
    w = w_tensor.detach().cpu().float()
    m = w.shape[0]; flat = w.reshape(m, -1); n = flat.shape[1]
    bits = (flat >= 0).numpy().astype(np.uint8)
    return [m, n], np.packbits(bits, axis=1, bitorder="little").tobytes()

def fuse_bn(alpha, bn):
    g, b = bn.weight.detach().cpu().float(), bn.bias.detach().cpu().float()
    mean, var = bn.running_mean.detach().cpu().float(), bn.running_var.detach().cpu().float()
    inv = torch.rsqrt(var + bn.eps)
    sc = g * inv * (alpha.detach().cpu().float() if alpha is not None else 1.0)
    return sc.numpy().astype(np.float32), (b - mean * g * inv).numpy().astype(np.float32)

def quant_i8_per_channel(w_tensor):
    w = w_tensor.detach().cpu().float().numpy()
    s = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0
    return np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8), s.astype(np.float32)

class BinnWriter:
    def __init__(self): self.entries = []
    def add_f32(self, name, arr):
        a = np.ascontiguousarray(arr.detach().cpu().numpy() if torch.is_tensor(arr) else arr, dtype=np.float32)
        self.entries.append((name, DTYPE_F32, list(a.shape), a.tobytes()))
    def add_i8(self, name, arr):
        a = np.ascontiguousarray(arr, dtype=np.int8)
        self.entries.append((name, DTYPE_I8, list(a.shape), a.tobytes()))
    def add_bit1(self, name, w_tensor):
        sh, raw = pack_bit1(w_tensor)
        self.entries.append((name, DTYPE_BIT1, sh, raw))
    def add_utf8(self, name, text):
        raw = text.encode("utf-8")
        self.entries.append((name, DTYPE_UTF8, [len(raw)], raw))
    def write(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        dir_parts, payload_parts, rel = [], [], 0
        for name, dtype, shape, raw in self.entries:
            pad = (8 - (rel % 8)) % 8
            if pad: payload_parts.append(b"\x00" * pad); rel += pad
            nb = name.encode("utf-8")
            dir_parts.append(struct.pack("<HBB", len(nb), dtype, len(shape)) + nb +
                             struct.pack(f"<{len(shape)}I", *shape) + struct.pack("<QQ", rel, len(raw)))
            payload_parts.append(raw); rel += len(raw)
        dir_bytes = b"".join(dir_parts)
        pad0 = (8 - ((20 + len(dir_bytes)) % 8)) % 8
        body = dir_bytes + b"\x00" * pad0 + b"".join(payload_parts)
        crc = zlib.crc32(body) & 0xFFFFFFFF
        hdr = struct.pack("<IIIII", 0x4E4E4942, 1, len(self.entries), 20 + len(dir_bytes) + pad0, crc)
        with open(path, "wb") as f: f.write(hdr + body)
        return len(hdr) + len(body)
print("Shared 1-bit STE & .binn exporter ready! CUDA:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")


# 1. Load Phase 3 checkpoint vocab & stream 40,000 disjoint train + 200 held-out val equations (~2 min)
import copy, re, time
from datasets import load_dataset
from PIL import Image

INIT_CKPT = "/content/init.pt"
assert os.path.exists(INIT_CKPT), f"Missing Phase 3 checkpoint: {INIT_CKPT}"
ck0 = torch.load(INIT_CKPT, map_location="cpu", weights_only=False)
vocab = [str(v) for v in ck0["vocab"]]
v2i = {t: i for i, t in enumerate(vocab)}
D, L, HEADS, V = int(ck0["D"]), int(ck0["L"]), int(ck0["heads"]), len(vocab)
print(f"Loaded Phase 3 checkpoint: step={ck0.get('step')}, D={D}, L={L}, heads={HEADS}, V={V}")

H_T, W_MAX, MAX_T = 64, 384, 72
LATEX_RE = re.compile(r"\\[a-zA-Z]+|\\[^a-zA-Z\s]|[^\s]")
CACHE = "/content/math_grpo_40k"
os.makedirs(CACHE, exist_ok=True)

def prep_eq(im):
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA")).convert("L")
    else:
        im = im.convert("L")
    a = np.asarray(im, np.uint8); ink = a < 245
    if not ink.any(): return None
    ys, xs = np.where(ink)
    crop = Image.fromarray(a[max(0,ys.min()-4):ys.max()+5, max(0,xs.min()-4):xs.max()+5], "L")
    cw, ch = crop.size
    if cw < 4 or ch < 4: return None
    sc = 56.0 / ch; nw, nh = max(8, int(round(cw * sc))), 56
    if nw > W_MAX - 8: sc = (W_MAX - 8) / cw; nw = W_MAX - 8; nh = max(12, int(round(ch * sc)))
    W = max(32, min(W_MAX, ((nw + 8 + 7) // 8) * 8))
    c = np.full((H_T, W), 255, np.uint8)
    c[(H_T - nh)//2:(H_T - nh)//2 + nh, (W - nw)//2:(W - nw)//2 + nw] = np.asarray(crop.resize((nw, nh), Image.BILINEAR), np.uint8)
    return c

if not os.path.exists(f"{CACHE}/data.npz"):
    imgs, tlists, raw_txts = [], [], []
    t0 = time.time()
    for ds_name, cfg, lim in [("OleehyO/latex-formulas", "cleaned_formulas", 28000), ("linxy/LaTeX_OCR", "default", 12200)]:
        ds = load_dataset(ds_name, cfg, split="train", streaming=True)
        k = 0
        for ex in ds:
            tx = (ex.get("latex_formula") or ex.get("text") or "").strip()
            if not (8 <= len(tx) <= 105): continue
            toks = LATEX_RE.findall(tx)
            if not (4 <= len(toks) <= MAX_T) or not all(t in v2i for t in toks): continue
            arr = prep_eq(ex["image"])
            if arr is None: continue
            imgs.append(arr); tlists.append([v2i[t] for t in toks]); raw_txts.append(tx); k += 1
            if k % 5000 == 0: print(f"  [{ds_name}] {k}/{lim} ({time.time()-t0:.0f}s)", flush=True)
            if k >= lim: break
    off = np.zeros(len(imgs) + 1, np.int64)
    for i, im in enumerate(imgs): off[i+1] = off[i] + im.shape[1]
    mm = np.memmap(f"{CACHE}/data.bin", np.uint8, "w+", shape=(int(off[-1]), H_T))
    for i, im in enumerate(imgs): mm[off[i]:off[i+1]] = im.T
    mm.flush(); del mm
    toff = np.zeros(len(tlists) + 1, np.int64); flat = []
    for i, ids in enumerate(tlists): flat.extend(ids); toff[i+1] = toff[i] + len(ids)
    np.savez_compressed(f"{CACHE}/data.npz", off=off, tok_off=toff, toks=np.asarray(flat, np.int16),
                        text=np.asarray(raw_txts, object))
    print(f"Packed {len(imgs)} equations in {time.time()-t0:.0f}s!")


# 2. Multi-Domain Math-GRPO + 0.15x SFT Anchor on Colab T4 (2,500 steps, bs=8, G=8)
class BinBlock2d(nn.Module):
    def __init__(self, ci, co, stride=(1, 1)):
        super().__init__()
        self.c = STEBinaryConv2d(ci, co, 3, stride=stride, padding=1, bias=False)
        self.b = nn.BatchNorm2d(co); self.p = nn.PReLU(co)
        self.stride, self.co, self.rep = stride, co, (co + ci - 1) // ci
    def forward(self, x):
        h = F.avg_pool2d(x, self.stride) if self.stride != (1, 1) else x
        if h.shape[1] != self.co: h = h.repeat(1, self.rep, 1, 1)[:, :self.co]
        return self.p(self.b(self.c(x)) + h)

def sin_pos_1d(L, D, dev):
    p = torch.arange(L, device=dev).float()[:, None]
    div = torch.exp(torch.arange(0, D, 2, device=dev).float() * (-math.log(10000.0) / D))
    pe = torch.zeros(L, D, device=dev); pe[:, 0::2] = torch.sin(p * div); pe[:, 1::2] = torch.cos(p * div)
    return pe

def sin_pos_2d(H, W, D, dev):
    h = D // 2
    return torch.cat([sin_pos_1d(H, h, dev)[:, None, :].expand(H, W, h),
                      sin_pos_1d(W, h, dev)[None, :, :].expand(H, W, h)], -1).reshape(H * W, D)

class BitDecBlock(nn.Module):
    def __init__(self, D=384, heads=6):
        super().__init__()
        self.D, self.H, self.hd = D, heads, D // heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.sqkv, self.so = STEBinaryLinear(D, 3 * D), STEBinaryLinear(D, D)
        self.cq, self.ckv, self.co = STEBinaryLinear(D, D), STEBinaryLinear(D, 2 * D), STEBinaryLinear(D, D)
        self.f1, self.f2 = STEBinaryLinear(D, 2 * D), STEBinaryLinear(2 * D, D)
    def _mha(self, q, k, v, mask=None, kpad=None):
        B, Tq, _ = q.shape; Tk = k.shape[1]
        q = q.view(B, Tq, self.H, self.hd).transpose(1, 2)
        k = k.view(B, Tk, self.H, self.hd).transpose(1, 2)
        v = v.view(B, Tk, self.H, self.hd).transpose(1, 2)
        sc = (q @ k.transpose(-2, -1)) * (self.hd ** -0.5)
        if mask is not None: sc = sc.masked_fill(mask, -1e4)
        if kpad is not None: sc = sc.masked_fill(kpad[:, None, None, :], -1e4)
        return (F.softmax(sc, -1) @ v).transpose(1, 2).contiguous().view(B, Tq, self.D)
    def forward(self, x, mem, cmask, mpad):
        q, k, v = self.sqkv(self.n1(x)).chunk(3, -1)
        x = x + self.so(self._mha(q, k, v, mask=cmask))
        q = self.cq(self.n2(x)); k, v = self.ckv(mem).chunk(2, -1)
        x = x + self.co(self._mha(q, k, v, kpad=mpad))
        return x + self.f2(F.relu(self.f1(self.n3(x))))

class BiMathNetV2(nn.Module):
    def __init__(self, V, D=384, L=6, heads=6):
        super().__init__()
        self.D, self.L, self.heads = D, L, heads
        self.stem = nn.Sequential(Int8Conv2d(1, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.PReLU(32))
        self.enc = nn.Sequential(BinBlock2d(32, 64, (2, 2)), BinBlock2d(64, 64),
                                 BinBlock2d(64, 128, (2, 2)), BinBlock2d(128, 128),
                                 BinBlock2d(128, D, (2, 1)), BinBlock2d(D, D))
        self.enc_norm = nn.LayerNorm(D)
        self.tok_emb = nn.Embedding(V, D)
        self.dec = nn.ModuleList([BitDecBlock(D, heads) for _ in range(L)])
        self.dec_norm = nn.LayerNorm(D)
        self.head = Int8Linear(D, V, bias=True)
    def encode(self, img, widths):
        f = self.enc(self.stem(img)); B, D, H, W = f.shape
        mem = self.enc_norm(f.permute(0, 2, 3, 1).reshape(B, H * W, D) + sin_pos_2d(H, W, D, img.device)[None])
        col = torch.arange(W, device=img.device)[None, :] >= ((widths + 7) // 8)[:, None]
        mpad = col[:, None, :].expand(B, H, W).reshape(B, H * W)
        return mem, mpad
    def decode(self, yin, mem, mpad):
        T = yin.shape[1]
        x = self.tok_emb(yin) + sin_pos_1d(T, self.D, yin.device)[None]
        cmask = torch.triu(torch.ones(T, T, device=yin.device, dtype=torch.bool), 1)
        for blk in self.dec: x = blk(x, mem, cmask, mpad)
        return self.head(self.dec_norm(x))
    @torch.no_grad()
    def greedy_decode(self, img, widths, bos_id=1, eos_id=2, max_len=72):
        mem, mpad = self.encode(img, widths)
        B = img.shape[0]
        seq = torch.full((B, 1), bos_id, dtype=torch.long, device=img.device)
        done = torch.zeros(B, dtype=torch.bool, device=img.device)
        for _ in range(max_len):
            nxt = self.decode(seq, mem, mpad)[:, -1, :].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            done = done | (nxt == eos_id)
            if done.all(): break
        return seq[:, 1:]

def edit_dist(a: str, b: str) -> int:
    if a == b: return 0
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb))
        prev = cur
    return prev[-1]

_CANON_SUBS = [
    (re.compile(r"\\(displaystyle|textstyle|scriptstyle|scriptscriptstyle)\b"), ""),
    (re.compile(r"\\(left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)\b"), ""),
    (re.compile(r"\\(limits|nolimits)\b"), ""),
    (re.compile(r"\\(,|;|!|:|quad|qquad|enspace)\b"), ""),
    (re.compile(r"\\[,;!:]"), ""),
    (re.compile(r"\\rm\b"), r"\\mathrm"), (re.compile(r"\\bf\b"), r"\\mathbf"), (re.compile(r"\\it\b"), r"\\mathit"),
    (re.compile(r"\\dots\b|\\cdots\b|\\ldots\b"), r"\\dots"),
    (re.compile(r"\\varepsilon\b"), r"\\epsilon"), (re.compile(r"\\varphi\b"), r"\\phi"),
    (re.compile(r"\\leqslant\b"), r"\\leq"), (re.compile(r"\\geqslant\b"), r"\\geq"),
]
def canon_latex(s: str) -> str:
    for rx, rep in _CANON_SUBS: s = rx.sub(rep, s)
    return s.replace(" ", "")

def detok(ids, vocab, eos_id=2):
    toks = []
    for k in ids:
        if k == eos_id: break
        if 2 < k < len(vocab): toks.append(vocab[k])
    out, prev = [], ""
    for t in toks:
        if prev.startswith("\\") and len(prev) > 1 and prev[1].isalpha() and t and t[0].isalpha(): out.append(" ")
        out.append(t); prev = t
    return "".join(out)

def has_loop(s: str) -> bool:
    return ("{{{" in s or "{}{}" in s or "{}&{}" in s or "IIII" in s or
            (len(s) >= 24 and (s.count("\\mathrm{") >= 8 or s.count("&") >= 18)))

def degrade_old_scan_math(x: torch.Tensor, gen=None) -> torch.Tensor:
    """Calibrated historical book / Archive.org scan degradation mirroring math_rec.cpp paper normalization."""
    B, C, H, W = x.shape; dev = x.device; out = x.clone()
    for b in range(B):
        xi = out[b:b+1]
        if float(torch.rand(1, generator=gen).item()) < 0.72:
            sc = 0.56 + 0.26 * float(torch.rand(1, generator=gen).item())
            nh, nw = max(16, int(H * sc)), max(16, int(W * sc))
            xi = F.interpolate(F.interpolate(xi, size=(nh, nw), mode="bilinear", align_corners=False),
                               size=(H, W), mode="bilinear", align_corners=False)
        rm = float(torch.rand(1, generator=gen).item())
        if rm < 0.35:
            er = -F.max_pool2d(-xi, 3, 1, 1); a = 0.20 + 0.30 * float(torch.rand(1, generator=gen).item())
            xi = (1 - a) * xi + a * er
        elif rm < 0.65:
            dl = F.max_pool2d(xi, 3, 1, 1); a = 0.15 + 0.22 * float(torch.rand(1, generator=gen).item())
            xi = (1 - a) * xi + a * dl
        gain = 0.65 + 0.32 * float(torch.rand(1, generator=gen).item())
        nstd = 0.015 + 0.028 * float(torch.rand(1, generator=gen).item())
        noise = torch.randn(xi.shape, generator=gen).to(dev) * nstd
        xi = (xi * gain + noise).clamp(0.0, 1.0)
        bg = torch.quantile(xi.reshape(-1), 0.20)
        out[b:b+1] = ((xi - bg) / (1.0 - bg).clamp_min(0.25)).clamp(0.0, 1.0)
    return out

z = np.load(f"{CACHE}/data.npz", allow_pickle=True)
px = np.memmap(f"{CACHE}/data.bin", np.uint8, "r").reshape(-1, 64).T
off, toff, toks, ltx = z["off"], z["tok_off"], z["toks"], [str(t) for t in z["text"]]
N_ALL = len(ltx)
val_ids = np.arange(N_ALL - 200, N_ALL)
tr_ids = np.arange(0, N_ALL - 200)

def make_batch(ids, dev, old_scan_prob=0.0, gen=None):
    W = min(384, max(32, (int(max(off[i+1]-off[i] for i in ids)) + 7) // 8 * 8))
    arr = np.full((len(ids), 64, W), 255, np.uint8); ws = []
    for n, i in enumerate(ids):
        cw = min(W, int(off[i+1] - off[i])); arr[n, :, :cw] = px[:, off[i]:off[i]+cw]; ws.append(cw)
    x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
    if old_scan_prob > 0.0:
        for b in range(len(ids)):
            r = float(torch.rand(1, generator=gen).item()) if gen is not None else float(np.random.random())
            if r < old_scan_prob: x[b:b+1] = degrade_old_scan_math(x[b:b+1], gen=gen)
    return x, torch.tensor(ws, device=dev)

@torch.no_grad()
def eval_val(net, dev, degraded=False):
    net.eval(); gen = torch.Generator().manual_seed(12345) if degraded else None
    err = tot = cem = loops = 0
    for i in range(0, len(val_ids), 32):
        ids = val_ids[i:i+32]
        x, w = make_batch(ids, dev, old_scan_prob=(1.0 if degraded else 0.0), gen=gen)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = net.greedy_decode(x, w, max_len=72).cpu().numpy()
        for n, j in enumerate(ids):
            hyp = detok(out[n], vocab); ref = ltx[j].replace(" ", "")
            err += edit_dist(hyp.replace(" ", ""), ref); tot += max(1, len(ref))
            if canon_latex(hyp) == canon_latex(ltx[j]): cem += 1
            if has_loop(hyp): loops += 1
    net.train()
    return err / max(1, tot), cem / len(val_ids), loops

dev = "cuda"
net = BiMathNetV2(V, D, L, HEADS).to(dev)
net.load_state_dict(ck0["net"])
ref_net = copy.deepcopy(net).to(dev).eval()
for p in ref_net.parameters(): p.requires_grad_(False)

# Freeze stem + enc[0..4]; unfreeze enc[5] + enc_norm + decoder + head (safe with 0.15x SFT anchor!)
for p in net.stem.parameters(): p.requires_grad_(False)
for idx in range(len(net.enc) - 1):
    for p in net.enc[idx].parameters(): p.requires_grad_(False)

# Separate gentle LRs for 1-bit STE weights vs FP32 norms/embeddings
bin_params, fp_params = [], []
for n, p in net.named_parameters():
    if not p.requires_grad: continue
    if n.endswith(".weight") and any(k in n for k in ("enc.", "sqkv", "so", "cq", "ckv", "co", "f1", "f2")):
        bin_params.append(p)
    else:
        fp_params.append(p)
opt = torch.optim.AdamW([{"params": fp_params, "lr": 1.2e-5}, {"params": bin_params, "lr": 6.0e-5}], weight_decay=0.0)
base_lrs = [1.2e-5, 6.0e-5]

OUT_DIR = "/content/out"
os.makedirs(OUT_DIR, exist_ok=True)

cer0, cem0, lp0 = eval_val(net, dev, degraded=False)
scer0, scem0, _ = eval_val(net, dev, degraded=True)
print(f"[BEFORE GRPO] clean: CER={cer0*100:.2f}% cEM={cem0*100:.1f}% loops={lp0} | scan: CER={scer0*100:.2f}% cEM={scem0*100:.1f}%", flush=True)

STEPS, EVERY, BS, G = 2500, 250, 8, 8
KL_BETA, SFT_W, OLD_SCAN_P, MAX_LEN, TEMP = 0.12, 0.15, 0.30, 68, 0.78
best_score = 0.60 * cer0 + 0.40 * scer0
rng = np.random.default_rng(2026); t0 = time.time()

for st in range(1, STEPS + 1):
    net.train()
    for m in net.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm): m.eval()
    f = 0.5 * (1.0 + math.cos(math.pi * (st - 1) / STEPS)) + 0.05
    for g_opt, blr in zip(opt.param_groups, base_lrs): g_opt["lr"] = blr * f

    ids = rng.choice(tr_ids, size=BS, replace=False)
    x, w = make_batch(ids, dev, old_scan_prob=OLD_SCAN_P)

    # 1. Fast fp16 parallel rollouts (BS * G = 64 equations in parallel!)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        mem_r, mpad_r = net.encode(x, w)
        mem_bg = mem_r.unsqueeze(1).expand(BS, G, -1, -1).reshape(BS * G, mem_r.shape[1], D)
        mpad_bg = mpad_r.unsqueeze(1).expand(BS, G, -1).reshape(BS * G, -1)
        seq = torch.full((BS * G, 1), 1, dtype=torch.long, device=dev)
        done = torch.zeros(BS * G, dtype=torch.bool, device=dev)
        is_greedy = (torch.arange(BS * G, device=dev) % G == 0)
        for _ in range(MAX_LEN):
            lg = net.decode(seq, mem_bg, mpad_bg)[:, -1, :].float()
            g_nxt = lg.argmax(-1)
            s_nxt = torch.multinomial(F.softmax(lg / TEMP, dim=-1), 1).squeeze(-1)
            nxt = torch.where(is_greedy, g_nxt, s_nxt)
            nxt = torch.where(done, torch.full_like(nxt, 2), nxt)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            done = done | (nxt == 2)
            if done.all(): break

    # 2. Verifiable arXiv-canonicalized LaTeX reward
    seq_np = seq[:, 1:].cpu().numpy()
    rewards = np.zeros((BS, G), dtype=np.float32)
    for bi in range(BS):
        ref_raw = ltx[ids[bi]].replace(" ", ""); cref = canon_latex(ltx[ids[bi]])
        rl, crl = max(1, len(ref_raw)), max(1, len(cref))
        for gi in range(G):
            hyp = detok(seq_np[bi * G + gi], vocab)
            e = edit_dist(hyp.replace(" ", ""), ref_raw)
            ce = edit_dist(canon_latex(hyp), cref)
            rewards[bi, gi] = (-0.5*(e/rl) - 0.5*(ce/crl) + (0.45 if ce == 0 else 0.0)
                               + (0.15 if e == 0 else 0.0) - (0.30 if has_loop(hyp) else 0.0))
    rm, rs = rewards.mean(1, keepdims=True), rewards.std(1, keepdims=True)
    adv_t = torch.from_numpy(np.where(rs > 1e-5, (rewards - rm) / (rs + 1e-5), 0.0).reshape(BS * G)).to(dev)

    # 3. Single parallel decoder pass: GRPO + KL + 0.15x SFT Anchor (protects clean math!)
    tok_in, tok_tgt = seq[:, :-1], seq[:, 1:]
    is_eos = (tok_tgt == 2); ec = is_eos.cumsum(1)
    t_mask = ((ec == 0) | ((ec == 1) & is_eos)).float()

    mem_t, mpad_t = net.encode(x, w)
    mem_bg_t = mem_t.unsqueeze(1).expand(BS, G, -1, -1).reshape(BS * G, mem_t.shape[1], D)
    mpad_bg_t = mpad_t.unsqueeze(1).expand(BS, G, -1).reshape(BS * G, -1)
    log_p = F.log_softmax(net.decode(tok_in, mem_bg_t, mpad_bg_t), dim=-1)

    with torch.no_grad():
        rmem, rmpad = ref_net.encode(x, w)
        ref_log_p = F.log_softmax(ref_net.decode(
            tok_in, rmem.unsqueeze(1).expand(BS, G, -1, -1).reshape(BS * G, rmem.shape[1], D),
            rmpad.unsqueeze(1).expand(BS, G, -1).reshape(BS * G, -1)), dim=-1)

    tok_lp = torch.gather(log_p, -1, tok_tgt.unsqueeze(-1)).squeeze(-1)
    seq_lp = (tok_lp * t_mask).sum(1) / t_mask.sum(1).clamp_min(1.0)
    rl_loss = -(adv_t * seq_lp).mean()
    kl_loss = ((log_p.exp() * (log_p - ref_log_p)).sum(-1) * t_mask).sum() / t_mask.sum().clamp_min(1.0)

    # Light SFT Anchor on ground-truth tokens (same encoded mem_t, zero extra CNN cost!)
    tl = [int(toff[i+1] - toff[i]) for i in ids]; T_gt = max(tl) + 1
    yi = np.zeros((BS, T_gt), np.int64); yo = np.zeros((BS, T_gt), np.int64)
    for n, i in enumerate(ids):
        s_gt = toks[toff[i]:toff[i+1]]; yi[n, 0] = 1; yi[n, 1:1+len(s_gt)] = s_gt; yo[n, :len(s_gt)] = s_gt; yo[n, len(s_gt)] = 2
    sft_lg = net.decode(torch.from_numpy(yi).to(dev), mem_t, mpad_t)
    sft_loss = F.cross_entropy(sft_lg.reshape(-1, V), torch.from_numpy(yo).to(dev).reshape(-1), ignore_index=0, label_smoothing=0.02)

    loss = rl_loss + KL_BETA * kl_loss + SFT_W * sft_loss
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()

    if st % EVERY == 0 or st == STEPS:
        cer, cem, lp = eval_val(net, dev, degraded=False)
        scer, scem, _ = eval_val(net, dev, degraded=True)
        score = 0.60 * cer + 0.40 * scer
        mark = ""
        if score < best_score and cer <= cer0 + 0.0020:
            best_score = score
            torch.save(dict(step=st, net={k: v.cpu() for k, v in net.state_dict().items()},
                            vocab=vocab, D=D, L=L, heads=HEADS), f"{OUT_DIR}/best.pt")
            mark = " [NEW BEST]"
        print(f"  [@{st:4d}/{STEPS}] R={rewards.mean():+.3f} kl={kl_loss.item():.4f} sft={sft_loss.item():.3f} | "
              f"clean: CER={cer*100:.2f}% ({(cer-cer0)*100:+.2f}%) cEM={cem*100:.1f}% | "
              f"scan: CER={scer*100:.2f}% ({(scer-scer0)*100:+.2f}%) cEM={scem*100:.1f}% | {(time.time()-t0)/60:.1f}m{mark}", flush=True)

# 3. Export winning checkpoint directly to Drive .binn!
best_p = f"{OUT_DIR}/best.pt"
assert os.path.exists(best_p), "No new best saved; check logs."
ck = torch.load(best_p, map_location="cpu", weights_only=False)
net = BiMathNetV2(len(ck["vocab"]), ck["D"], ck["L"], ck["heads"]).eval(); net.load_state_dict(ck["net"])
w = BinnWriter()
w.add_utf8("meta.json", json.dumps(dict(arch="bimath_v1", D=ck["D"], L=ck["L"], heads=ck["heads"], V=len(ck["vocab"]), H=64, W_max=384, bos_id=1, eos_id=2, pad_id=0), separators=(",", ":")))
w.add_utf8("vocab.json", json.dumps(ck["vocab"], ensure_ascii=False, separators=(",", ":")))
sc, bi = fuse_bn(None, net.stem[1])
w.add_f32("stem.w", net.stem[0].weight.detach().float().numpy() * sc[:, None, None, None])
w.add_f32("stem.b", bi); w.add_f32("stem.prelu", net.stem[2].weight)
for i, blk in enumerate(net.enc):
    w.add_bit1(f"enc.{i}.w", blk.c.weight)
    s, b = fuse_bn(blk.c.alpha, blk.b)
    w.add_f32(f"enc.{i}.scale", s); w.add_f32(f"enc.{i}.bias", b); w.add_f32(f"enc.{i}.prelu", blk.p.weight)
w.add_f32("enc_norm.w", net.enc_norm.weight); w.add_f32("enc_norm.b", net.enc_norm.bias)
eq, es = quant_i8_per_channel(net.tok_emb.weight); w.add_i8("tok_emb.w", eq); w.add_f32("tok_emb.scale", es)
for i, blk in enumerate(net.dec):
    p = f"dec.{i}"
    for ln_n, ln in [("n1", blk.n1), ("n2", blk.n2), ("n3", blk.n3)]:
        w.add_f32(f"{p}.{ln_n}.w", ln.weight); w.add_f32(f"{p}.{ln_n}.b", ln.bias)
    for lin_n, lin in [("sqkv", blk.sqkv), ("so", blk.so), ("cq", blk.cq), ("ckv", blk.ckv), ("co", blk.co), ("f1", blk.f1), ("f2", blk.f2)]:
        w.add_bit1(f"{p}.{lin_n}.w", lin.weight); w.add_f32(f"{p}.{lin_n}.alpha", lin.alpha)
w.add_f32("dec_norm.w", net.dec_norm.weight); w.add_f32("dec_norm.b", net.dec_norm.bias)
hq, hs = quant_i8_per_channel(net.head.weight); w.add_i8("head.w", hq); w.add_f32("head.scale", hs); w.add_f32("head.b", net.head.bias)
out_p = "/content/math_v2_grpo_t4_1bit.binn"
nb = w.write(out_p)
print(f"EXPORTED -> {out_p} ({nb/1024:.1f} KB)!")

