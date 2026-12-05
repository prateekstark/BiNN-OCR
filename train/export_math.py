"""Export a BiMathNet PyTorch checkpoint (.pt) to the flat binary .binn format.

Usage:
  ~/anaconda3/envs/starkml/bin/python train/export_math.py \
      research/full/bimath_1bit/best.pt models/math_1bit.binn
"""
import argparse, json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from math_net import BiMathNet
from export_rec import BinnWriter, fuse_bn, quant_i8_per_channel


def export_bit_linear(w: BinnWriter, prefix: str, lin):
    w.add_bit1(f"{prefix}.w", lin.weight)
    w.add_f32(f"{prefix}.alpha", lin.alpha)


def export_ln(w: BinnWriter, prefix: str, ln):
    w.add_f32(f"{prefix}.w", ln.weight)
    w.add_f32(f"{prefix}.b", ln.bias)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="Path to BiMathNet .pt checkpoint")
    ap.add_argument("out", help="Output .binn path")
    ap.add_argument("--W-max", type=int, default=384, help="Max image width at H=64")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab = ck["vocab"]
    D = int(ck["D"])
    L = int(ck["L"])
    heads = int(ck["heads"])
    V = len(vocab)
    w_max = int(ck.get("W_max", args.W_max))

    net = BiMathNet(V, D=D, L=L, heads=heads).eval()
    net.load_state_dict(ck["net"])

    w = BinnWriter()
    meta = dict(arch="bimath_v1", D=D, L=L, heads=heads, V=V, H=64, W_max=w_max,
                bos_id=1, eos_id=2, pad_id=0, step=int(ck.get("step", 0)))
    w.add_utf8("meta.json", json.dumps(meta, separators=(",", ":")))
    w.add_utf8("vocab.json", json.dumps(vocab, ensure_ascii=False, separators=(",", ":")))

    # Stem: Int8Conv2d(1, 32, 3, 2, 1) + BN + PReLU (fused to F32 for tiny 32*9=288 params)
    s_scale, s_bias = fuse_bn(None, net.stem[1])
    stem_w = net.stem[0].weight.detach().cpu().float().numpy() * s_scale[:, None, None, None]
    w.add_f32("stem.w", stem_w)
    w.add_f32("stem.b", s_bias)
    w.add_f32("stem.prelu", net.stem[2].weight)

    # 2D 1-bit Encoder blocks
    for i, blk in enumerate(net.enc):
        p = f"enc.{i}"
        w.add_bit1(f"{p}.w", blk.c.weight)
        sc, bi = fuse_bn(blk.c.alpha, blk.b)
        w.add_f32(f"{p}.scale", sc)
        w.add_f32(f"{p}.bias", bi)
        w.add_f32(f"{p}.prelu", blk.p.weight)
    export_ln(w, "enc_norm", net.enc_norm)

    # Token embedding (per-row INT8)
    emb_q, emb_s = quant_i8_per_channel(net.tok_emb.weight)
    w.add_i8("tok_emb.w", emb_q)
    w.add_f32("tok_emb.scale", emb_s)

    # 1-bit Decoder blocks
    for i, blk in enumerate(net.dec):
        p = f"dec.{i}"
        export_ln(w, f"{p}.n1", blk.n1)
        export_bit_linear(w, f"{p}.sqkv", blk.sqkv)
        export_bit_linear(w, f"{p}.so", blk.so)
        export_ln(w, f"{p}.n2", blk.n2)
        export_bit_linear(w, f"{p}.cq", blk.cq)
        export_bit_linear(w, f"{p}.ckv", blk.ckv)
        export_bit_linear(w, f"{p}.co", blk.co)
        export_ln(w, f"{p}.n3", blk.n3)
        export_bit_linear(w, f"{p}.f1", blk.f1)
        export_bit_linear(w, f"{p}.f2", blk.f2)

    export_ln(w, "dec_norm", net.dec_norm)

    # LM head (per-row INT8)
    hq, hs = quant_i8_per_channel(net.head.weight)
    w.add_i8("head.w", hq)
    w.add_f32("head.scale", hs)
    w.add_f32("head.b", net.head.bias)

    nbytes = w.write(args.out)
    print(f"Exported BiMathNet -> {args.out} ({nbytes/1024:.1f} KB, V={V}, D={D}, L={L})")


if __name__ == "__main__":
    main()
