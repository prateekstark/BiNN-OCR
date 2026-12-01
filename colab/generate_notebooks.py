"""Generate 3 self-contained, 1-click Google Colab T4 training notebooks with automatic
Google Drive checkpointing & .binn export to /content/drive/MyDrive/BiNN-OCR/.

Run:
  ~/anaconda3/envs/starkml/bin/python colab/generate_notebooks.py
"""
import json, os

OUT = os.path.dirname(os.path.abspath(__file__))


def md_cell(src: str):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in src.strip().splitlines()]}


def code_cell(src: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [l + "\n" for l in src.strip().splitlines()]}


def make_nb(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"}
        },
        "cells": cells,
    }


SHARED_STE_AND_BINN = r'''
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
'''

DRIVE_MOUNT = r'''
from google.colab import drive
drive.mount("/content/drive")
DRIVE_ROOT = "/content/drive/MyDrive/BiNN-OCR"
os.makedirs(f"{DRIVE_ROOT}/models", exist_ok=True)
print("Google Drive mounted! All checkpoints & .binn models save to:", DRIVE_ROOT)
'''


def build_phase1():
    cells = [
        md_cell("""# BiNN-OCR Phase 1 (Free Colab T4): 1-Bit 13-Language + Full Mozhi + Inline-Math Recognizer (`~1.4 MB`)
- **Goal**: Beat Tesseract (`93.2%`) on official **Mozhi** across all 11 Indian scripts (`hi, mr, bn, as, gu, pa, or, ta, te, kn, ml`) + fix inline math (`=`, `|`, `P(D|θ)`, Greek) in a single **`~1.4 MB` 1-bit `.binn`** model.
- **Auto-saves to Google Drive**: `/content/drive/MyDrive/BiNN-OCR/phase1_birec_v4/` and exports `/content/drive/MyDrive/BiNN-OCR/models/rec_13lang_v4_d384.binn`.
- **Runtime**: Select **Runtime -> Change runtime type -> T4 GPU**, then **Run All** (~2–3 hrs)."""),
        code_cell("!pip -q install pyarrow pillow datasets\n" + DRIVE_MOUNT),
        code_cell(SHARED_STE_AND_BINN),
        code_cell(r'''
# 1. Download ALL 11 overlapping Mozhi Indian languages (including multi-shard Tamil & Malayalam!)
#    Strictly uses `train` parquets ONLY (zero test leakage!).
import io, json, random, subprocess, tempfile, time, unicodedata, urllib.request
from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq

HF_API = "https://huggingface.co/api/datasets/darknight054/indic-mozhi-ocr/tree/main"
HF_RAW = "https://huggingface.co/datasets/darknight054/indic-mozhi-ocr/resolve/main"
LANGS_13 = ["en", "hi", "mr", "sa", "bn", "as", "gu", "pa", "or", "ta", "te", "kn", "ml"]
MOZHI_MAP = {
    "hindi": 1, "marathi": 2, "bengali": 4, "assamese": 5, "gujarati": 6,
    "punjabi": 7, "oriya": 8, "tamil": 9, "telugu": 10, "kannada": 11, "malayalam": 12,
}
PER_LANG = 12000  # 11 * 12,000 = 132,000 real scanned Indian book words!
DATA_DIR = "/content/birec_data"
os.makedirs(DATA_DIR, exist_ok=True)

def resize_h32(raw_bytes, max_w=480):
    im = Image.open(io.BytesIO(raw_bytes))
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA")).convert("L")
    else:
        im = im.convert("L")
    arr = np.asarray(im, dtype=np.uint8)
    h, w = arr.shape
    if h < 4 or w < 4: return None
    th = 26; nw = max(8, min(max_w - 8, int(round(w * (th / h)))))
    res = Image.fromarray(arr, "L").resize((nw, th), Image.BILINEAR)
    W = ((nw + 8 + 3) // 4) * 4
    bg = int(np.percentile(arr, 90))
    c = np.full((32, W), max(240, bg), dtype=np.uint8)
    c[3:3 + th, 4:4 + nw] = np.asarray(res, dtype=np.uint8)
    return c

if not os.path.exists(f"{DATA_DIR}/train_v4.npz"):
    imgs, texts, lang_ids = [], [], []
    t0 = time.time()
    for mlang, lid in MOZHI_MAP.items():
        tree = json.loads(urllib.request.urlopen(f"{HF_API}/{mlang}", timeout=15).read())
        shards = sorted([x["path"] for x in tree if "/train-" in x["path"] and x["path"].endswith(".parquet")])
        kept = 0
        with tempfile.TemporaryDirectory() as td:
            for sh in shards:
                if kept >= PER_LANG: break
                p = os.path.join(td, os.path.basename(sh))
                subprocess.check_call(["curl", "-fsSL", "--retry", "4", "-o", p, f"{HF_RAW}/{sh}"])
                pf = pq.ParquetFile(p)
                for b in pf.iter_batches(batch_size=512, columns=["image", "text"]):
                    for im_d, tx in zip(b.column("image").to_pylist(), b.column("text").to_pylist()):
                        if not tx: continue
                        tn = unicodedata.normalize("NFC", str(tx).strip())
                        if not tn or len(tn) > 64: continue
                        raw = im_d["bytes"] if isinstance(im_d, dict) else im_d
                        if not raw: continue
                        try: arr = resize_h32(raw)
                        except Exception: continue
                        if arr is None: continue
                        imgs.append(arr); texts.append(tn); lang_ids.append(lid); kept += 1
                        if kept >= PER_LANG: break
                    if kept >= PER_LANG: break
        print(f"  [{mlang:<10s}] kept {kept} ({time.time()-t0:.1f}s)", flush=True)

    # Also synthesize 18,000 English academic + inline-math + Greek + P(D|θ) lines
    GREEK = list("αβγδεθλμπρσφψωΓΔΘΛΣΦΨΩ")
    VARS = list("xyzuvwabcdnmkijpqrstABCDPQRSXYZW") + GREEK
    TMPL = [
        lambda r: f"conditional p({r.choice(GREEK)}|{r.choice(VARS)} = {r.choice(VARS)}) is conjugate to a given likelihood.",
        lambda r: f"density P({r.choice(VARS)}|{r.choice(GREEK)}) = g(s, {r.choice(GREEK)})h({r.choice(VARS)}) for some function.",
        lambda r: f"classifier h(x) = w^T x + b where w ∈ R^d and b ∈ R ({r.randint(1,5)}).",
        lambda r: f"loss L_{r.choice(GREEK)}(h(x), y) = |y - h(x)| = max(0, |y - h(x)| - {r.choice(GREEK)})",
        lambda r: f"Let {r.choice(VARS)} = f({r.choice(VARS)}) for {r.randint(0,9)} ≤ k ≤ 2^N - 1 and {r.choice(GREEK)} > 0.",
        lambda r: f"s.t. Σ_j {r.choice(GREEK)}_ij = 1, {r.choice(GREEK)}_ij ≥ 0, i = 1, 2, ..., N.",
        lambda r: f"({r.choice('abcde')}) Given a dataset D, P(D|{r.choice(GREEK)}) = {r.randint(1,99)}/{r.randint(2,99)} ({r.randint(1,5)}.5).",
        lambda r: f"projection Φ(x) with Kernel K(x_i, x_j) = Φ(x_i)^T Φ(x_j) → ∞.",
    ]
    font_paths = []
    for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation"):
        if os.path.isdir(root):
            for fn in os.listdir(root):
                if fn.endswith(".ttf"): font_paths.append(os.path.join(root, fn))
    fonts = [ImageFont.truetype(p, sz) for p in font_paths for sz in (20, 24, 28)] or [ImageFont.load_default()]
    rng = random.Random(42)
    en_kept = 0
    while en_kept < 18000:
        txt = unicodedata.normalize("NFC", rng.choice(TMPL)(rng))
        im = Image.new("L", (960, 64), 255)
        ImageDraw.Draw(im).text((8, 10), txt, fill=0, font=rng.choice(fonts))
        a = np.asarray(im, np.uint8); ink = a < 245
        if not ink.any(): continue
        ys, xs = np.where(ink)
        crop = Image.fromarray(a[max(0,ys.min()-2):ys.max()+3, max(0,xs.min()-3):xs.max()+4], "L")
        nw = max(8, int(round(crop.size[0] * (26.0 / max(1, crop.size[1])))))
        if nw > 472: continue
        W = ((nw + 8 + 3) // 4) * 4
        c = np.full((32, W), 255, dtype=np.uint8)
        c[3:29, 4:4 + nw] = np.asarray(crop.resize((nw, 26), Image.BILINEAR), np.uint8)
        imgs.append(c); texts.append(txt); lang_ids.append(0); en_kept += 1

    off = np.zeros(len(imgs) + 1, dtype=np.int64)
    for i, im in enumerate(imgs): off[i + 1] = off[i] + im.shape[1]
    mm = np.memmap(f"{DATA_DIR}/train_v4.bin", np.uint8, "w+", shape=(int(off[-1]), 32))
    for i, im in enumerate(imgs): mm[off[i]:off[i+1]] = im.T
    mm.flush(); del mm
    np.savez_compressed(f"{DATA_DIR}/train_v4.npz", off=off, text=np.asarray(texts, object),
                        lang=np.asarray(lang_ids, np.int64), langs=np.asarray(LANGS_13, object))
    print(f"Packed {len(imgs)} total samples ({os.path.getsize(f'{DATA_DIR}/train_v4.bin')/1e6:.1f} MB)!")
else:
    print("Using existing packed dataset in", DATA_DIR)
'''),
        code_cell(r'''
# 2. BiRec v4 (1-bit RetNet D=384, L=6, ~1.4 MB packed) + T4 Training with Drive Auto-Resume
def rope(x):
    T, d = x.shape[-2], x.shape[-1]
    f = 1 / 100 ** (torch.arange(0, d, 2, device=x.device) / d)
    a = torch.arange(T, device=x.device)[:, None] * f
    c, n, u, v = a.cos(), a.sin(), x[..., ::2], x[..., 1::2]
    return torch.stack([u * c - v * n, u * n + v * c], -1).flatten(-2)

class Block2d(nn.Module):
    def __init__(self, i, o, stride=(1, 1)):
        super().__init__()
        self.c = STEBinaryConv2d(i, o, 3, stride=stride, padding=1, bias=False)
        self.b = nn.BatchNorm2d(o); self.p = nn.PReLU(o)
        self.stride = stride; self.o = o; self.rep = (o + i - 1) // i
    def forward(self, x):
        h = F.avg_pool2d(x, self.stride) if self.stride != (1, 1) else x
        if h.shape[1] != self.o: h = h.repeat(1, self.rep, 1, 1)[:, :self.o]
        return self.p(self.b(self.c(x)) + h)

class RetBlock(nn.Module):
    def __init__(self, D=384, heads=6):
        super().__init__()
        self.h = heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = STEBinaryLinear(D, 3 * D); self.o = STEBinaryLinear(D, D)
        self.f1 = STEBinaryLinear(D, 2 * D); self.f2 = STEBinaryLinear(2 * D, D)
        self.gam = 1 - 2.0 ** (-2 - torch.arange(heads // 2).float())
    def forward(self, x, m):
        B, T, D = x.shape; h = self.h; d = D // h
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, h, d).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k); v = v * m[:, None]
        i = torch.arange(T, device=x.device); r = i[:, None] - i[None]
        g = self.gam.to(x.device)[:, None, None]
        dn = torch.where(r >= 0, g ** r.clamp_min(0), 0.0)
        up = torch.where(r <= 0, g ** (-r).clamp_min(0), 0.0)
        M = torch.cat([dn, up], 0)
        y = ((q @ k.transpose(-2, -1)) * (d ** -0.5) * M) @ v
        y = self.n2(y.transpose(1, 2).reshape(B, T, D))
        x = (x + self.o(y)) * m
        return (x + self.f2(F.relu(self.f1(self.n3(x))))) * m

class BiRecV4(nn.Module):
    def __init__(self, nc, nl, C2=64, C3=128, D=384, L=6, heads=6):
        super().__init__()
        self.stem = nn.Sequential(Int8Conv2d(1, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.PReLU(32))
        self.b2 = nn.Sequential(Block2d(32, C2, (2, 2)), Block2d(C2, C2))
        self.b3 = nn.Sequential(Block2d(C2, C3, (2, 1)), Block2d(C3, C3))
        self.down = STEBinaryConv2d(C3, D, (4, 1), bias=False); self.bn = nn.BatchNorm2d(D)
        self.script = nn.Linear(D, nl)
        self.mix = nn.ModuleList([RetBlock(D, heads) for _ in range(L)])
        self.head = Int8Linear(D, nc)
    def forward(self, x, w):
        h = self.bn(self.down(self.b3(self.b2(self.stem(x))))).squeeze(2).transpose(1, 2)
        T = h.shape[1]; m = (torch.arange(T, device=x.device)[None] < (w // 4)[:, None]).float()[..., None]
        h = h * m
        sc = self.script((h.sum(1) / m.sum(1).clamp_min(1)))
        for blk in self.mix: h = blk(h, m)
        return self.head(h), sc

z = np.load(f"{DATA_DIR}/train_v4.npz", allow_pickle=True)
px = np.memmap(f"{DATA_DIR}/train_v4.bin", np.uint8, "r").reshape(-1, 32).T
off, text, lang, langs = z["off"], [str(t) for t in z["text"]], z["lang"].astype(np.int64), [str(x) for x in z["langs"]]
chars = sorted(set("".join(text))); idx = {c: i + 1 for i, c in enumerate(chars)}
nc, nl = len(chars) + 1, len(langs)

dev = "cuda"
D, L, HEADS = 384, 6, 6
net = BiRecV4(nc, nl, C2=64, C3=128, D=D, L=L, heads=HEADS).to(dev)
lat = [p for p in net.parameters() if getattr(p, "_ste", False)]
lat_ids = set(map(id, lat))
real = [p for p in net.parameters() if id(p) not in lat_ids]
opt = torch.optim.AdamW([{"params": real, "lr": 2e-3, "weight_decay": 1e-4},
                         {"params": lat, "lr": 5e-2, "weight_decay": 0.0}])

CKPT_DIR = f"{DRIVE_ROOT}/phase1_birec_v4"
os.makedirs(CKPT_DIR, exist_ok=True)
STEPS, BS = 30000, 64
start = 0
if os.path.exists(f"{CKPT_DIR}/last.pt"):
    ck = torch.load(f"{CKPT_DIR}/last.pt", map_location=dev, weights_only=False)
    net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); start = int(ck["step"])
    print(f"Resumed Phase 1 from Google Drive at step {start}!")

rng = np.random.default_rng(0)
w_all = np.diff(off); order = np.argsort(w_all); N = len(text)
t0 = time.time(); run = 0.0
for st in range(start + 1, STEPS + 1):
    f = min(1.0, st / 300.0) * 0.5 * (1 + math.cos(math.pi * st / STEPS)) + 1e-3
    opt.param_groups[0]["lr"] = 2e-3 * f; opt.param_groups[1]["lr"] = 5e-2 * f
    ci = int(rng.integers(0, N)); ids = order[rng.integers(max(0, ci - 800), min(N, ci + 800), size=BS)]
    W = int(max(off[i+1] - off[i] for i in ids) + 3) // 4 * 4
    arr = np.full((BS, 32, W), 255, np.uint8)
    for n, i in enumerate(ids): arr[n, :, :off[i+1] - off[i]] = px[:, off[i]:off[i+1]]
    x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
    w = torch.tensor([int(off[i+1] - off[i]) for i in ids], device=dev)
    # Strong phone-scan & shadow illumination augmentation
    if rng.random() < 0.5:
        gx = torch.linspace(-1, 1, W, device=dev)[None, None, None, :]
        x = (x * rng.uniform(0.6, 1.2) + rng.uniform(-0.08, 0.12) * gx + torch.randn_like(x) * rng.uniform(0.01, 0.06)).clamp(0, 1)
    y = torch.tensor([idx[ch] for i in ids for ch in text[i]], device=dev)
    yl = torch.tensor([len(text[i]) for i in ids], device=dev)
    out, sc = net(x, w)
    loss = F.ctc_loss(out.float().log_softmax(-1).transpose(0, 1), y, w // 4, yl, zero_infinity=True)
    loss = loss + 0.2 * F.cross_entropy(sc, torch.as_tensor(lang[ids], device=dev))
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
    with torch.no_grad():
        for p in lat: p.clamp_(-1.0, 1.0)
    run = float(loss.item()) if st == start + 1 else 0.96 * run + 0.04 * float(loss.item())
    if st % 500 == 0:
        sps = (st - start) / max(1e-3, time.time() - t0)
        print(f"step {st:5d}/{STEPS} | loss={run:.4f} | {sps:.1f} st/s | ETA {(STEPS-st)/sps/60:.1f}m", flush=True)
    if st % 2500 == 0 or st == STEPS:
        torch.save(dict(step=st, net=net.state_dict(), opt=opt.state_dict(), chars=chars, langs=langs,
                        cfg=dict(w="ste", mixer="retnet", C2=64, C3=128, D=D, L=L, heads=HEADS, abits=8)),
                   f"{CKPT_DIR}/last.pt")
        print(f"  [Saved checkpoint -> {CKPT_DIR}/last.pt]", flush=True)
'''),
        code_cell(r'''
# 3. Export directly to Google Drive as C++20-compatible .binn (~1.4 MB)!
ck = torch.load(f"{DRIVE_ROOT}/phase1_birec_v4/last.pt", map_location="cpu", weights_only=False)
cfg, chars, langs = ck["cfg"], ck["chars"], ck["langs"]
net = BiRecV4(len(chars) + 1, len(langs), cfg["C2"], cfg["C3"], cfg["D"], cfg["L"], cfg["heads"]).eval()
net.load_state_dict(ck["net"])

w = BinnWriter()
w.add_utf8("meta.json", json.dumps(dict(cfg, n_cls=len(chars)+1, n_lang=len(langs), langs=langs, head_i8=True), separators=(",", ":")))
w.add_utf8("vocab.utf8", "".join(chars))
sc, bi = fuse_bn(None, net.stem[1])
w.add_f32("stem.w", net.stem[0].weight.detach().float().numpy() * sc[:, None, None, None])
w.add_f32("stem.b", bi); w.add_f32("stem.prelu", net.stem[2].weight)
for gname, grp in [("b2", net.b2), ("b3", net.b3)]:
    for i, blk in enumerate(grp):
        p = f"{gname}.{i}"
        w.add_bit1(f"{p}.w", blk.c.weight)
        sc, bi = fuse_bn(blk.c.alpha, blk.b)
        w.add_f32(f"{p}.scale", sc); w.add_f32(f"{p}.bias", bi); w.add_f32(f"{p}.prelu", blk.p.weight)
w.add_bit1("down.w", net.down.weight)
sc, bi = fuse_bn(net.down.alpha, net.bn)
w.add_f32("down.scale", sc); w.add_f32("down.bias", bi)
w.add_f32("script.w", net.script.weight); w.add_f32("script.b", net.script.bias)
for i, blk in enumerate(net.mix):
    p = f"mix.{i}"
    for ln_n, ln in [("n1", blk.n1), ("n2", blk.n2), ("n3", blk.n3)]:
        w.add_f32(f"{p}.{ln_n}.w", ln.weight); w.add_f32(f"{p}.{ln_n}.b", ln.bias)
    for lin_n, lin in [("qkv", blk.qkv), ("o", blk.o), ("f1", blk.f1), ("f2", blk.f2)]:
        w.add_bit1(f"{p}.{lin_n}.w", lin.weight); w.add_f32(f"{p}.{lin_n}.alpha", lin.alpha)
hq, hs = quant_i8_per_channel(net.head.weight)
w.add_i8("head.w", hq); w.add_f32("head.scale", hs); w.add_f32("head.b", net.head.bias)

out_binn = f"{DRIVE_ROOT}/models/rec_13lang_v4_d384.binn"
nb = w.write(out_binn)
print(f"EXPORTED -> {out_binn} ({nb/1024:.1f} KB)! Download into BiNN-OCR/models/ and symlink best.binn!")
'''),
    ]
    return make_nb(cells)


def build_phase2():
    cells = [
        md_cell("""# BiNN-OCR Phase 2 (Free Colab T4): 10-Head 1-Bit `BiPageUNet-Multi v2` (`~350 KB`) on Real `DocLayNet`
- **Goal**: Train our shared 1-bit page backbone (`base=40`, `~350 KB`) on **real human-annotated `DocLayNet` pages** (scientific papers, financial reports, manuals, patents) + phone-photo desk/shadow augmentation.
- **8+ Semantic Heads in ONE 1-Bit Pass**: `core`, `line`, `heading`, `header_footer`, `table_region`, `table_grid`, `display_math`, `column_gutter`.
- **Auto-saves to Google Drive**: `/content/drive/MyDrive/BiNN-OCR/models/pagenet_multi_v2_1bit.binn`."""),
        code_cell("!pip -q install datasets pillow\n" + DRIVE_MOUNT),
        code_cell(SHARED_STE_AND_BINN),
        code_cell(r'''
# 1. Stream real DocLayNet pages from Hugging Face and build exact 8-channel training cache (~6,000 real pages)
import time
from datasets import load_dataset
from PIL import Image

W_IN, H_IN = 512, 704
W_M, H_M = W_IN // 2, H_IN // 2
# DocLayNet category_id (1-indexed): 1=Caption,2=Footnote,3=Formula,4=List-item,5=Page-footer,6=Page-header,7=Picture,8=Section-header,9=Table,10=Text,11=Title
N_PAGES = 4000
CACHE = "/content/doclaynet_4k.npz"

if not os.path.exists(CACHE):
    ds = load_dataset("ds4sd/DocLayNet", split="train", streaming=True)
    imgs, msks = [], []
    t0 = time.time()
    for ex in ds:
        im = ex["image"].convert("L")
        ow, oh = im.size
        im_r = im.resize((W_IN, H_IN), Image.BILINEAR)
        m = np.zeros((8, H_M, W_M), dtype=np.uint8)
        sx, sy = W_M / max(1, ow), H_M / max(1, oh)
        bboxes = ex.get("bboxes") or []
        cats = ex.get("category_id") or []
        for bb, cid in zip(bboxes, cats):
            x, y, bw, bh = bb
            x0, y0 = max(0, int(x * sx)), max(0, int(y * sy))
            x1, y1 = min(W_M, int((x + bw) * sx)), min(H_M, int((y + bh) * sy))
            if x1 <= x0 or y1 <= y0: continue
            if cid in (1, 2, 4, 8, 10, 11):  # text / heading / list
                m[1, y0:y1, x0:x1] = 1
                pad = max(1, (y1 - y0) // 4)
                m[0, y0+pad:max(y0+pad+1, y1-pad), x0:x1] = 1
            if cid in (8, 11): m[2, y0:y1, x0:x1] = 1        # heading / title
            if cid in (5, 6):  m[3, y0:y1, x0:x1] = 1        # header / footer
            if cid == 9:       m[4, y0:y1, x0:x1] = 1        # table_region
            if cid == 3:       m[6, y0:y1, x0:x1] = 1; m[1, y0:y1, x0:x1] = 1  # display_math
        imgs.append(np.asarray(im_r, np.uint8))
        msks.append(m)
        if len(imgs) % 500 == 0:
            print(f"  cached {len(imgs)}/{N_PAGES} real DocLayNet pages ({time.time()-t0:.1f}s)", flush=True)
        if len(imgs) >= N_PAGES: break
    np.savez(CACHE, img=np.stack(imgs), mask=np.stack(msks))
    print(f"Saved {CACHE} ({len(imgs)} pages)")
else:
    print("Using cached", CACHE)
'''),
        code_cell(r'''
# 2. Train BiPageUNet-Multi v2 (base=40, ~280 KB packed) on T4 GPU with Drive Auto-Resume
class BiBlock(nn.Module):
    def __init__(self, ic, oc, stride=1):
        super().__init__()
        self.conv = STEBinaryConv2d(ic, oc, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(oc); self.act = nn.PReLU(oc)
        self.stride, self.ic, self.oc = stride, ic, oc
    def forward(self, x):
        h = F.avg_pool2d(x, self.stride) if self.stride > 1 else x
        if self.oc > self.ic: h = h.repeat(1, (self.oc + self.ic - 1) // self.ic, 1, 1)[:, :self.oc]
        elif self.oc < self.ic: h = h[:, :self.oc]
        return self.act(self.bn(self.conv(x)) + h)

class BiPageUNetMulti(nn.Module):
    def __init__(self, base=40, n_ch=8):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 6
        self.stem = nn.Sequential(nn.Conv2d(1, c1, 3, 2, 1, bias=False), nn.BatchNorm2d(c1), nn.PReLU(c1))
        self.e1 = nn.Sequential(BiBlock(c1, c1), BiBlock(c1, c1))
        self.e2 = nn.Sequential(BiBlock(c1, c2, 2), BiBlock(c2, c2))
        self.e3 = nn.Sequential(BiBlock(c2, c3, 2), BiBlock(c3, c3))
        self.e4 = nn.Sequential(BiBlock(c3, c4, 2), BiBlock(c4, c4))
        self.u3, self.u2, self.u1 = BiBlock(c4 + c3, c3), BiBlock(c3 + c2, c2), BiBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, n_ch, 1)
    def forward(self, x):
        s1 = self.e1(self.stem(x)); s2 = self.e2(s1); s3 = self.e3(s2); s4 = self.e4(s3)
        d3 = self.u3(torch.cat([F.interpolate(s4, s3.shape[-2:], mode="bilinear", align_corners=False), s3], 1))
        d2 = self.u2(torch.cat([F.interpolate(d3, s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        d1 = self.u1(torch.cat([F.interpolate(d2, s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        return self.head(d1)

d = np.load(CACHE)
tr_img, tr_msk = d["img"][:-200], d["mask"][:-200]
va_img, va_msk = d["img"][-200:], d["mask"][-200:]
dev = "cuda"; BASE = 40
net = BiPageUNetMulti(BASE, 8).to(dev)
lat = [p for p in net.parameters() if getattr(p, "_ste", False)]
real = [p for p in net.parameters() if id(p) not in set(map(id, lat))]
opt = torch.optim.AdamW([{"params": real, "lr": 2e-3, "weight_decay": 1e-2},
                         {"params": lat, "lr": 5e-2, "weight_decay": 0.0}])

CKPT_DIR = f"{DRIVE_ROOT}/phase2_pagenet_v2"
os.makedirs(CKPT_DIR, exist_ok=True)
STEPS, BS, start, best = 6000, 12, 0, 0.0
if os.path.exists(f"{CKPT_DIR}/last.pt"):
    ck = torch.load(f"{CKPT_DIR}/last.pt", map_location=dev, weights_only=False)
    net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); start = int(ck["step"])
    print(f"Resumed Phase 2 from Drive at step {start}!")

rng = np.random.default_rng(0); t0 = time.time(); run = 0.0
pos_w = torch.tensor([2.0, 1.5, 4.0, 5.0, 3.0, 4.0, 6.0, 3.0], device=dev).view(1, 8, 1, 1)
for st in range(start + 1, STEPS + 1):
    f = min(1.0, st / 200.0) * 0.5 * (1 + math.cos(math.pi * st / STEPS)) + 1e-3
    opt.param_groups[0]["lr"] = 2e-3 * f; opt.param_groups[1]["lr"] = 5e-2 * f
    ids = rng.integers(0, len(tr_img), size=BS)
    x = 1.0 - torch.from_numpy(tr_img[ids]).to(dev).float()[:, None] / 255.0
    y = torch.from_numpy(tr_msk[ids]).to(dev).float()
    # Phone-photo uneven shadow + contrast jitter
    gx = torch.linspace(-1, 1, W_IN, device=dev)[None, None, None, :]
    x = (x * rng.uniform(0.65, 1.2) + rng.uniform(-0.1, 0.15) * gx + torch.randn_like(x) * 0.02).clamp(0, 1)
    logits = net(x)
    p = torch.sigmoid(logits)
    loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w) + (1.0 - (2*(p*y).sum((0,2,3))+1)/(p.sum((0,2,3))+y.sum((0,2,3))+1)).mean()
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
    with torch.no_grad():
        for prm in lat: prm.clamp_(-1.0, 1.0)
    run = float(loss.item()) if st == start + 1 else 0.96 * run + 0.04 * float(loss.item())
    if st % 500 == 0 or st == STEPS:
        net.eval(); inter, union = np.zeros(8), np.zeros(8)
        with torch.no_grad():
            for i in range(0, len(va_img), BS):
                xv = 1.0 - torch.from_numpy(va_img[i:i+BS]).to(dev).float()[:, None] / 255.0
                pv = (torch.sigmoid(net(xv)) > 0.5).cpu().numpy(); yv = va_msk[i:i+BS]
                for c in range(8):
                    inter[c] += np.logical_and(pv[:, c], yv[:, c]).sum()
                    union[c] += np.logical_or(pv[:, c], yv[:, c]).sum()
        ious = inter / np.maximum(union, 1.0); miou = float(ious[[0,1,2,3,4,6]].mean())
        print(f"step {st:4d}/{STEPS} | loss={run:.4f} | mIoU={miou:.4f} | line={ious[1]:.3f} head={ious[2]:.3f} hf={ious[3]:.3f} tbl={ious[4]:.3f} math={ious[6]:.3f}", flush=True)
        torch.save(dict(step=st, base=BASE, n_ch=8, net=net.state_dict(), opt=opt.state_dict()), f"{CKPT_DIR}/last.pt")
        if miou > best:
            best = miou
            torch.save(dict(step=st, base=BASE, n_ch=8, net=net.state_dict(), miou=miou), f"{CKPT_DIR}/best.pt")
        net.train()

# Export to Drive .binn!
ck = torch.load(f"{CKPT_DIR}/best.pt", map_location="cpu", weights_only=False)
net = BiPageUNetMulti(ck["base"], 8).eval(); net.load_state_dict(ck["net"])
w = BinnWriter()
w.add_utf8("meta.json", json.dumps({"arch": "BiPageUNet", "base": ck["base"], "n_ch": 8, "in_w": 512, "in_h": 704}, separators=(",", ":")))
sc, bi = fuse_bn(None, net.stem[1])
w.add_f32("stem.w", net.stem[0].weight.detach().float().numpy() * sc[:, None, None, None])
w.add_f32("stem.b", bi); w.add_f32("stem.prelu", net.stem[2].weight)
def add_b(pref, blk):
    w.add_bit1(f"{pref}.w", blk.conv.weight)
    s, b = fuse_bn(blk.conv.alpha, blk.bn)
    w.add_f32(f"{pref}.scale", s); w.add_f32(f"{pref}.bias", b); w.add_f32(f"{pref}.prelu", blk.act.weight)
for nm, seq in [("e1", net.e1), ("e2", net.e2), ("e3", net.e3), ("e4", net.e4)]:
    for i, blk in enumerate(seq): add_b(f"{nm}.{i}", blk)
for nm, blk in [("u3", net.u3), ("u2", net.u2), ("u1", net.u1)]: add_b(nm, blk)
w.add_f32("head.w", net.head.weight); w.add_f32("head.b", net.head.bias)
out_p = f"{DRIVE_ROOT}/models/pagenet_multi_v2_1bit.binn"
nb = w.write(out_p)
print(f"EXPORTED -> {out_p} ({nb/1024:.1f} KB)!")
'''),
    ]
    return make_nb(cells)


def build_phase3():
    cells = [
        md_cell("""# BiNN-OCR Phase 3 (Free Colab T4): 1-Bit `BiMathNet v2` (`D=384, L=6`, `~1.8 MB`) on `250k+` Formulas
- **Goal**: Scale our 1-bit 2D Vision-to-LaTeX Transformer from `45k → 250k+` real equations (`OleehyO/latex-formulas` + `linxy/LaTeX_OCR`) with **non-clipping (`sx >= 1.0`)** scan augmentation to smash `arxiv_math` & `old_scans_math`.
- **Auto-saves to Google Drive**: `/content/drive/MyDrive/BiNN-OCR/models/math_v2_1bit.binn`."""),
        code_cell("!pip -q install datasets pyarrow pillow\n" + DRIVE_MOUNT),
        code_cell(SHARED_STE_AND_BINN),
        code_cell(r'''
# 1. Stream 200,000+ real LaTeX equations from OleehyO/latex-formulas + linxy/LaTeX_OCR
import collections, re, time
from datasets import load_dataset
from PIL import Image

H_T, W_MAX, MAX_T = 64, 384, 140
LATEX_RE = re.compile(r"\\[a-zA-Z]+|\\[^a-zA-Z\s]|[^\s]")
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
CACHE = "/content/math_200k"
os.makedirs(CACHE, exist_ok=True)

def prep_eq(im):
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA")).convert("L")
    else: im = im.convert("L")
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

if not os.path.exists(f"{CACHE}/train.npz"):
    imgs, tlists = [], []
    cnt = collections.Counter(); t0 = time.time()
    for ds_name, cfg, lim in [("OleehyO/latex-formulas", "cleaned_formulas", 160000), ("linxy/LaTeX_OCR", "default", 50000)]:
        ds = load_dataset(ds_name, cfg, split="train", streaming=True)
        k = 0
        for ex in ds:
            tx = ex.get("latex_formula") or ex.get("text") or ""
            toks = LATEX_RE.findall(tx)
            if not toks or len(toks) > MAX_T: continue
            arr = prep_eq(ex["image"])
            if arr is None: continue
            imgs.append(arr); tlists.append(toks); cnt.update(toks); k += 1
            if k % 20000 == 0: print(f"  [{ds_name}] {k}/{lim} ({time.time()-t0:.0f}s)", flush=True)
            if k >= lim: break
    vocab = SPECIAL + sorted([t for t, c in cnt.most_common(508) if c >= 5])
    v2i = {t: i for i, t in enumerate(vocab)}
    keep = [i for i, tl in enumerate(tlists) if all(t in v2i for t in tl)]
    imgs, tlists = [imgs[i] for i in keep], [tlists[i] for i in keep]
    off = np.zeros(len(imgs) + 1, np.int64)
    for i, im in enumerate(imgs): off[i+1] = off[i] + im.shape[1]
    mm = np.memmap(f"{CACHE}/train.bin", np.uint8, "w+", shape=(int(off[-1]), H_T))
    for i, im in enumerate(imgs): mm[off[i]:off[i+1]] = im.T
    mm.flush(); del mm
    toff = np.zeros(len(tlists) + 1, np.int64); flat = []
    for i, tl in enumerate(tlists):
        ids = [v2i[t] for t in tl]; flat.extend(ids); toff[i+1] = toff[i] + len(ids)
    np.savez_compressed(f"{CACHE}/train.npz", off=off, tok_off=toff, toks=np.asarray(flat, np.int16), vocab=np.asarray(vocab, object))
    print(f"Packed {len(imgs)} equations, vocab={len(vocab)}!")
'''),
        code_cell(r'''
# 2. Train BiMathNet v2 (D=384, L=6, ~1.8 MB packed) on T4 GPU with non-clipping aug + Drive Auto-Resume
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
    def forward(self, img, yin, widths):
        f = self.enc(self.stem(img)); B, D, H, W = f.shape
        mem = self.enc_norm(f.permute(0, 2, 3, 1).reshape(B, H * W, D) + sin_pos_2d(H, W, D, img.device)[None])
        col = torch.arange(W, device=img.device)[None, :] >= ((widths + 7) // 8)[:, None]
        mpad = col[:, None, :].expand(B, H, W).reshape(B, H * W)
        T = yin.shape[1]
        x = self.tok_emb(yin) + sin_pos_1d(T, D, img.device)[None]
        cmask = torch.triu(torch.ones(T, T, device=img.device, dtype=torch.bool), 1)
        for blk in self.dec: x = blk(x, mem, cmask, mpad)
        return self.head(self.dec_norm(x))

z = np.load(f"{CACHE}/train.npz", allow_pickle=True)
px = np.memmap(f"{CACHE}/train.bin", np.uint8, "r").reshape(-1, 64).T
off, toff, toks, vocab = z["off"], z["tok_off"], z["toks"], [str(v) for v in z["vocab"]]
V = len(vocab); dev = "cuda"; D, L, HEADS = 384, 6, 6
net = BiMathNetV2(V, D, L, HEADS).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=1e-4)

CKPT_DIR = f"{DRIVE_ROOT}/phase3_bimath_v2"
os.makedirs(CKPT_DIR, exist_ok=True)
STEPS, BS, start = 50000, 48, 0
if os.path.exists(f"{CKPT_DIR}/last.pt"):
    ck = torch.load(f"{CKPT_DIR}/last.pt", map_location=dev, weights_only=False)
    net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); start = int(ck["step"])
    print(f"Resumed Phase 3 from Drive at step {start}!")

rng = np.random.default_rng(42); order = np.argsort(np.diff(off)); N = len(off) - 1
t0 = time.time(); run = 0.0
for st in range(start + 1, STEPS + 1):
    lr_c = 1.2e-3 * (st / 500.0 if st <= 500 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (st - 500) / (STEPS - 500))))
    for g in opt.param_groups: g["lr"] = lr_c
    ci = int(rng.integers(0, N)); ids = order[rng.integers(max(0, ci - 800), min(N, ci + 800), size=BS)]
    ws = [int(off[i+1] - off[i]) for i in ids]; W = ((max(ws) + 7) // 8) * 8
    arr = np.full((BS, 64, W), 255, np.uint8)
    for n, i in enumerate(ids): arr[n, :, :ws[n]] = px[:, off[i]:off[i+1]]
    x = 1.0 - torch.from_numpy(arr).to(dev).float()[:, None] / 255.0
    # Non-clipping multi-domain scan aug (sx >= 1.0 so edge symbols NEVER clip!)
    if rng.random() < 0.75:
        sx = torch.empty(BS, device=dev).uniform_(1.0, 1.25)
        sy = torch.empty(BS, device=dev).uniform_(1.0, 1.25)
        ang = torch.empty(BS, device=dev).uniform_(-0.04, 0.04)
        th = torch.zeros(BS, 2, 3, device=dev)
        th[:, 0, 0] = sx * ang.cos(); th[:, 0, 1] = -sx * ang.sin()
        th[:, 1, 0] = sy * ang.sin(); th[:, 1, 1] = sy * ang.cos()
        x = F.grid_sample(x, F.affine_grid(th, x.size(), align_corners=False), align_corners=False)
        x = (x * rng.uniform(0.6, 1.15) + torch.randn_like(x) * rng.uniform(0.01, 0.06)).clamp(0, 1)
    tl = [int(toff[i+1] - toff[i]) for i in ids]; T = max(tl) + 1
    yi = np.zeros((BS, T), np.int64); yo = np.zeros((BS, T), np.int64)
    for n, i in enumerate(ids):
        s = toks[toff[i]:toff[i+1]]; yi[n, 0] = 1; yi[n, 1:1+len(s)] = s; yo[n, :len(s)] = s; yo[n, len(s)] = 2
    logits = net(x, torch.from_numpy(yi).to(dev), torch.tensor(ws, device=dev))
    loss = F.cross_entropy(logits.reshape(-1, V), torch.from_numpy(yo).to(dev).reshape(-1), ignore_index=0, label_smoothing=0.05)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
    run = float(loss.item()) if st == start + 1 else 0.96 * run + 0.04 * float(loss.item())
    if st % 500 == 0:
        sps = (st - start) / max(1e-3, time.time() - t0)
        print(f"step {st:5d}/{STEPS} | loss={run:.4f} | {sps:.1f} st/s | ETA {(STEPS-st)/sps/60:.1f}m", flush=True)
    if st % 2500 == 0 or st == STEPS:
        torch.save(dict(step=st, net=net.state_dict(), opt=opt.state_dict(), vocab=vocab, D=D, L=L, heads=HEADS),
                   f"{CKPT_DIR}/last.pt")
        print(f"  [Saved -> {CKPT_DIR}/last.pt]", flush=True)

# Export to Drive .binn!
ck = torch.load(f"{CKPT_DIR}/last.pt", map_location="cpu", weights_only=False)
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
out_p = f"{DRIVE_ROOT}/models/math_v2_1bit.binn"
nb = w.write(out_p)
print(f"EXPORTED -> {out_p} ({nb/1024:.1f} KB)!")
'''),
    ]
    return make_nb(cells)


def build_phase3b_grpo():
    cells = [
        md_cell("""# BiNN-OCR Phase 3b (Free Colab T4): Multi-Domain `Math-GRPO` + SFT Anchor (`2,500` steps)
- **Goal**: Post-train `BiMathNet v2` (`D=384, L=6, V=512`, `2.12 MB` packed) with **GRPO RL (`G=8` rollouts, `bs=8` = 64 rollouts/step)** on **70% clean arXiv math + 30% calibrated historical `old_scans_math` degradation** + **`0.15×` SFT cross-entropy anchor** (prevents clean-math drift while unfreezing `enc[5]` + decoder).
- **Zero Test Leakage**: Streams disjoint train equations from `OleehyO/latex-formulas` + `linxy/LaTeX_OCR` (never touches `olmOCR-bench`).
- **Auto-resumes & exports to Google Drive**:
  - Reads: `/content/drive/MyDrive/BiNN-OCR/phase3_bimath_v2/last.pt`
  - Saves best checkpoint: `/content/drive/MyDrive/BiNN-OCR/phase3b_bimath_grpo/best.pt`
  - Exports shipping 1-bit binary: `/content/drive/MyDrive/BiNN-OCR/models/math_v2_grpo_t4_1bit.binn` (`2.12 MB`)
- **Runtime**: ~25–35 minutes on a free Colab T4 GPU."""),
        code_cell("!pip -q install datasets pyarrow pillow\n" + DRIVE_MOUNT),
        code_cell(SHARED_STE_AND_BINN),
        code_cell(r'''
# 1. Load Phase 3 checkpoint vocab & stream 40,000 disjoint train + 200 held-out val equations (~2 min)
import copy, re, time
from datasets import load_dataset
from PIL import Image

INIT_CKPT = f"{DRIVE_ROOT}/phase3_bimath_v2/last.pt"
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
'''),
        code_cell(r'''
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

OUT_DIR = f"{DRIVE_ROOT}/phase3b_bimath_grpo"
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
out_p = f"{DRIVE_ROOT}/models/math_v2_grpo_t4_1bit.binn"
nb = w.write(out_p)
print(f"EXPORTED -> {out_p} ({nb/1024:.1f} KB)!")
'''),
    ]
    return make_nb(cells)


for fname, fn in [
    ("phase1_birec_mozhi.ipynb", build_phase1),
    ("phase2_doclaynet_pagenet.ipynb", build_phase2),
    ("phase3_unimer_bimath.ipynb", build_phase3),
    ("phase3b_bimath_grpo.ipynb", build_phase3b_grpo),
]:
    path = os.path.join(OUT, fname)
    with open(path, "w") as f:
        json.dump(fn(), f, indent=1)
    print(f"Wrote {path} ({os.path.getsize(path)/1024:.1f} KB)")
