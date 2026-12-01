"""Export a BiNN-OCR PyTorch recognizer checkpoint (.pt) to the flat binary .binn format.

Usage:
  python train/export_rec.py research/full/retnet_w1a8/final.pt models/rec_retnet_w1a8.binn \
      [--verify-out /tmp/verify_rec.bin]
"""
import argparse, json, os, struct, sys, zlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
from model import Cfg, Rec

DTYPE_F32, DTYPE_F16, DTYPE_I8, DTYPE_U8, DTYPE_BIT1, DTYPE_UTF8 = 0, 1, 2, 3, 4, 5


def pack_bit1(w_tensor: torch.Tensor) -> tuple[list[int], bytes]:
    """Pack binary weights (>= 0 -> 1, < 0 -> 0) LSB-first, row-aligned to whole bytes."""
    w = w_tensor.detach().cpu().float()
    m = w.shape[0]
    flat = w.reshape(m, -1)
    n = flat.shape[1]
    bits = (flat >= 0).numpy().astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    return [m, n], packed.tobytes()


def fuse_bn(alpha: torch.Tensor | None, bn: torch.nn.modules.batchnorm._BatchNorm):
    """Fuse optional per-channel alpha with BatchNorm into (scale, bias)."""
    g = bn.weight.detach().cpu().float()
    b = bn.bias.detach().cpu().float()
    mean = bn.running_mean.detach().cpu().float()
    var = bn.running_var.detach().cpu().float()
    inv_std = torch.rsqrt(var + bn.eps)
    scale = g * inv_std
    if alpha is not None:
        scale = scale * alpha.detach().cpu().float()
    bias = b - mean * g * inv_std
    return scale.numpy().astype(np.float32), bias.numpy().astype(np.float32)


def quant_i8_per_channel(w_tensor: torch.Tensor):
    w = w_tensor.detach().cpu().float().numpy()
    s = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0
    q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


class BinnWriter:
    def __init__(self):
        self.entries = []  # (name, dtype, shape, bytes)

    def add_f32(self, name: str, arr):
        a = np.ascontiguousarray(arr.detach().cpu().numpy() if torch.is_tensor(arr) else arr, dtype=np.float32)
        self.entries.append((name, DTYPE_F32, list(a.shape), a.tobytes()))

    def add_i8(self, name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.int8)
        self.entries.append((name, DTYPE_I8, list(a.shape), a.tobytes()))

    def add_bit1(self, name: str, w_tensor: torch.Tensor):
        shape, raw = pack_bit1(w_tensor)
        self.entries.append((name, DTYPE_BIT1, shape, raw))

    def add_utf8(self, name: str, text: str):
        raw = text.encode("utf-8")
        self.entries.append((name, DTYPE_UTF8, [len(raw)], raw))

    def write(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # Compute directory bytes and aligned payload offsets (8-byte alignment for F32)
        dir_parts = []
        payload_parts = []
        rel_off = 0
        for name, dtype, shape, raw in self.entries:
            pad = (8 - (rel_off % 8)) % 8
            if pad:
                payload_parts.append(b"\x00" * pad)
                rel_off += pad
            nb = name.encode("utf-8")
            hdr = struct.pack("<HBB", len(nb), dtype, len(shape)) + nb
            hdr += struct.pack(f"<{len(shape)}I", *shape)
            hdr += struct.pack("<QQ", rel_off, len(raw))
            dir_parts.append(hdr)
            payload_parts.append(raw)
            rel_off += len(raw)

        dir_blob = b"".join(dir_parts)
        payload_off = 20 + len(dir_blob)
        pad_hdr = (8 - (payload_off % 8)) % 8
        dir_blob += b"\x00" * pad_hdr
        payload_off += pad_hdr

        body = dir_blob + b"".join(payload_parts)
        crc = zlib.crc32(body) & 0xFFFFFFFF
        header = struct.pack("<IIIII", 0x4E4E4942, 1, len(self.entries), payload_off, crc)
        with open(path, "wb") as f:
            f.write(header)
            f.write(body)
        return len(header) + len(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="Path to PyTorch .pt checkpoint")
    ap.add_argument("out", help="Output .binn path")
    ap.add_argument("--langs", default="en,hi,bn,ta", help="Comma-separated language codes")
    ap.add_argument("--head-f32", action="store_true", help="Store CTC head in F32 instead of I8")
    ap.add_argument("--verify-out", help="Optional path to save a parity test fixture (.bin)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg_dict = ck["cfg"]
    chars = ck["chars"]
    assert all(len(c) == 1 for c in chars), "every vocab item must be a single Unicode code point"
    langs = ck["langs"] if "langs" in ck else [x.strip() for x in args.langs.split(",") if x.strip()]
    n_cls = len(chars) + 1
    n_lang = len(langs)

    c = Cfg(**cfg_dict)
    assert c.mixer in ("retnet", "conv"), f"exporter supports retnet/conv, got {c.mixer}"
    assert c.w == "ste", f"exporter expects STE binary weights, got {c.w}"
    net = Rec(c, n_cls, n_lang).eval()
    net.load_state_dict(ck["net"])

    w = BinnWriter()
    meta = dict(cfg_dict, n_cls=n_cls, n_lang=n_lang, langs=langs, head_i8=not args.head_f32)
    w.add_utf8("meta.json", json.dumps(meta, separators=(",", ":")))
    w.add_utf8("vocab.utf8", "".join(chars))

    # Stem: Conv2d(1, 32, 3, 2, 1, bias=False) + BN(32) + PReLU(32)
    s_scale, s_bias = fuse_bn(None, net.stem[1])
    stem_w = net.stem[0].weight.detach().cpu().float().numpy() * s_scale[:, None, None, None]
    w.add_f32("stem.w", stem_w)
    w.add_f32("stem.b", s_bias)
    w.add_f32("stem.prelu", net.stem[2].weight)

    # 2D blocks
    for group_name, group in [("b2", net.b2), ("b3", net.b3)]:
        for i, blk in enumerate(group):
            p = f"{group_name}.{i}"
            if c.abits == 1:
                w.add_f32(f"{p}.act_shift", blk.a[0].shift)
            w.add_bit1(f"{p}.w", blk.c.weight)
            sc, bi = fuse_bn(blk.c.alpha, blk.b)
            w.add_f32(f"{p}.scale", sc)
            w.add_f32(f"{p}.bias", bi)
            w.add_f32(f"{p}.prelu", blk.p.weight)

    # Down: (4, 1) binary conv + BN
    if c.abits == 1:
        w.add_f32("down.act_shift", net.ad.shift)
    w.add_bit1("down.w", net.down.weight)
    dsc, dbi = fuse_bn(net.down.alpha, net.bn)
    w.add_f32("down.scale", dsc)
    w.add_f32("down.bias", dbi)

    # Script head
    w.add_f32("script.w", net.script.weight)
    w.add_f32("script.b", net.script.bias)

    # Sequence mixer
    for i, blk in enumerate(net.mix):
        p = f"mix.{i}"
        if c.mixer == "retnet":
            for ln in ("n1", "n2", "n3"):
                mod = getattr(blk, ln)
                w.add_f32(f"{p}.{ln}.w", mod.weight)
                w.add_f32(f"{p}.{ln}.b", mod.bias)
            if c.abits == 1:
                for an in ("ai", "ao", "af", "ag"):
                    w.add_f32(f"{p}.{an}.shift", getattr(blk, an).shift)
                w.add_f32(f"{p}.n4.w", blk.n4.weight)
                w.add_f32(f"{p}.n4.b", blk.n4.bias)
            for lin_name in ("qkv", "o", "f1", "f2"):
                mod = getattr(blk, lin_name)
                w.add_bit1(f"{p}.{lin_name}.w", mod.weight)
                w.add_f32(f"{p}.{lin_name}.alpha", mod.alpha)
        elif c.mixer == "conv":
            if c.abits == 1:
                w.add_f32(f"{p}.act_shift", blk.a.shift)
            w.add_bit1(f"{p}.w", blk.c.weight)
            sc, bi = fuse_bn(blk.c.alpha, blk.b)
            w.add_f32(f"{p}.scale", sc)
            w.add_f32(f"{p}.bias", bi)
            w.add_f32(f"{p}.prelu", blk.p.weight)

    # Final norm & head
    w.add_f32("norm.w", net.norm.weight)
    w.add_f32("norm.b", net.norm.bias)
    if args.head_f32:
        w.add_f32("head.w", net.head.weight)
    else:
        hq, hs = quant_i8_per_channel(net.head.weight)
        w.add_i8("head.w", hq)
        w.add_f32("head.scale", hs)
    w.add_f32("head.b", net.head.bias)

    total = w.write(args.out)
    print(f"Exported {args.ckpt} -> {args.out} ({total:,} bytes = {total/1024:.1f} KB, {len(w.entries)} tensors)")

    if args.verify_out:
        rng = np.random.default_rng(42)
        W = 128
        img = rng.integers(0, 256, size=(32, W), dtype=np.uint8)
        x = 1.0 - torch.from_numpy(img).float()[None, None] / 255.0
        with torch.no_grad():
            logits, sc = net(x, torch.tensor([W]))
        logits_np = logits[0].numpy().astype(np.float32)  # (T, n_cls)
        sc_np = sc[0].numpy().astype(np.float32)          # (n_lang,)
        with open(args.verify_out, "wb") as f:
            f.write(struct.pack("<IIII", 32, W, logits_np.shape[0], logits_np.shape[1]))
            f.write(struct.pack("<I", len(sc_np)))
            f.write(img.tobytes())
            f.write(logits_np.tobytes())
            f.write(sc_np.tobytes())
        print(f"Wrote parity fixture {args.verify_out} (W={W}, T={logits_np.shape[0]}, C={logits_np.shape[1]})")


if __name__ == "__main__":
    main()
