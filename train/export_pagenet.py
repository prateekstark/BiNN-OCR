"""Export a trained 1-bit BiPageUNet checkpoint (.pt) to the flat binary .binn format (~65 KB).

Usage:
  ~/anaconda3/envs/starkml/bin/python train/export_pagenet.py \
      research/full/pagenet_1bit/best.pt models/pagenet_1bit.binn
"""
import argparse, json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from page_net import BiPageUNet
from train_pagenet_multi import BiPageUNetMulti
from export_rec import BinnWriter, fuse_bn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base = int(ck.get("base", 24))
    n_ch = int(ck.get("n_ch", 3))
    ch_names = ck.get("ch_names", ["core", "line", "nonbody"])
    net = (BiPageUNetMulti(base, n_ch) if n_ch != 3 else BiPageUNet(base)).eval()
    net.load_state_dict(ck["net"])

    w = BinnWriter()
    w.add_utf8("meta.json", json.dumps(
        {"arch": "BiPageUNet", "base": base, "n_ch": n_ch, "ch_names": ch_names, "in_w": 512, "in_h": 704},
        separators=(",", ":")))

    # Stem: Conv2d + BN + PReLU
    sc, bi = fuse_bn(None, net.stem[1])
    w.add_f32("stem.w", net.stem[0].weight.detach().cpu().float().numpy() * sc[:, None, None, None])
    w.add_f32("stem.b", bi)
    w.add_f32("stem.prelu", net.stem[2].weight)

    def add_biblock(prefix, blk):
        w.add_bit1(f"{prefix}.w", blk.conv.weight)
        sc, bi = fuse_bn(blk.conv.alpha, blk.bn)
        w.add_f32(f"{prefix}.scale", sc)
        w.add_f32(f"{prefix}.bias", bi)
        w.add_f32(f"{prefix}.prelu", blk.act.weight)

    for name, seq in [("e1", net.e1), ("e2", net.e2), ("e3", net.e3), ("e4", net.e4)]:
        for i, blk in enumerate(seq):
            add_biblock(f"{name}.{i}", blk)
    for name, blk in [("u3", net.u3), ("u2", net.u2), ("u1", net.u1)]:
        add_biblock(name, blk)

    w.add_f32("head.w", net.head.weight)
    w.add_f32("head.b", net.head.bias)

    total = w.write(args.out)
    print(f"Exported {args.ckpt} -> {args.out} ({total:,} bytes = {total/1024:.1f} KB, {len(w.entries)} tensors)")


if __name__ == "__main__":
    main()
