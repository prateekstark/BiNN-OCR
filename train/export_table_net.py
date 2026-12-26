"""Writes a W1A8 checkpoint of research/table_net.py for src/structure/table_net.cpp: python train/export_table_net.py best.pt models/table_1bit.bin

Large layers: one bit for every weight, a scale and a bias for every output. Small layers: 8-bit rows with a scale each. Norms: 16-bit floats.
"""
import sys, numpy as np, torch

z = torch.load(sys.argv[1], map_location="cpu"); assert z.get("w1a8"), "not a W1A8 checkpoint"
s = {k: v.float().numpy() for k, v in z["net"].items()}; o = [b"BTN1", np.asarray([z["d"], z["layers"]], "<i4").tobytes()]
half = lambda v: o.append(np.asarray(v).astype("<f2").tobytes())


def rows(v): c = np.maximum(np.abs(v).max(1), 1e-8) / 127; c = c.astype("<f2").astype(np.float32); c = np.maximum(c, 6e-8); half(c); o.append(np.clip(np.rint(v / c[:, None]), -127, 127).astype(np.int8).tobytes())
def lin(k): rows(s[k + ".weight"]); half(s[k + ".bias"])
def signs(v): o.append(np.packbits(v >= 0, axis=1, bitorder="little").tobytes())
def bits(k): signs(s[k + ".weight"]); half(s[k + ".alpha"]); half(s[k + ".bias"])


for k in ("word", "bin", "line", "xs"): lin(k)
signs(s["emb.weight"]); half(s["emb.alpha"]); rows(s["pos.weight"]); rows(s["kind.weight"])
for i in range(z["layers"]):
    p = f"enc.b.{i}."
    for k in ("n1", "n2", "n3", "n4"): half(s[p + k + ".weight"]); half(s[p + k + ".bias"])
    for k in ("qkv", "out", "up", "down"): bits(p + k)
half(s["norm.weight"]); half(s["norm.bias"])
for k in ("col", "new", "ask", "at", "up", "top"): lin(k)
b = b"".join(o); open(sys.argv[2], "wb").write(b); print("step", z["step"], len(b), "bytes")
