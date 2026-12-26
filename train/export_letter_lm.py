"""Small letter models for the Indic scripts: which letters follow each other, up to four in a row.

The recognizer uses them for lines that it doubts. One model per script, made from the training texts: Witten-Bell smoothing, groups of
letters seen at least twice, logarithms in steps of 1/16.

    python train/export_letter_lm.py research/data/mozhi_full.npz research/data/train13_v2.npz --out models/indic_letters.bin
"""
import argparse, collections, math, struct, unicodedata
import numpy as np

EDGE, ORDER = 0x64, 4  # code of the word edge (the danda, which is no letter); letters are their place in the block of 128


def words(files):
    W = collections.defaultdict(list)
    for f in files:
        z = np.load(f, allow_pickle=True)
        for t in z["text"]:
            for w in unicodedata.normalize("NFC", str(t)).split():
                by = collections.defaultdict(list)
                for c in map(ord, w):
                    if 0x900 <= c < 0xD80 and not 0x64 <= (c & 0x7F) <= 0x6F: by[c & ~0x7F].append(c & 0x7F)
                if len(by) == 1:
                    base, x = next(iter(by.items()))
                    if len(x) > 1: W[base].append(x)
    return W


def varint(v):
    out = bytearray()
    while v > 127: out.append(v & 127 | 128); v >>= 7
    out.append(v); return bytes(out)


def model(W, cut):
    C = [collections.Counter() for _ in range(ORDER + 1)]; H = [collections.Counter() for _ in range(ORDER + 1)]
    for w in W:
        x = [EDGE] * (ORDER - 1) + w + [EDGE]
        for i in range(ORDER - 1, len(x)):
            for n in range(1, ORDER + 1): g = tuple(x[i - n + 1:i + 1]); C[n][g] += 1; H[n][g[:-1]] += 1
    for n in range(2, ORDER + 1): C[n] = {g: c for g, c in C[n].items() if c >= cut}
    lp, bow = {}, {}
    for n in range(1, ORDER + 1):
        kept, kinds = collections.Counter(), collections.Counter()
        for g, c in C[n].items(): kept[g[:-1]] += c; kinds[g[:-1]] += 1
        for h in kinds: u = max(1, kinds[h]) + H[n][h] - kept[h]; bow[h] = u / (H[n][h] + u)
    def p(h, c):
        g = h + (c,)
        if g in lp: return lp[g]
        return bow.get(h, 1.0) * p(h[1:], c) if h else bow[()] / 128
    for n in range(1, ORDER + 1):
        new = {}
        for g, c in C[n].items(): h = g[:-1]; u = bow[h] * H[n][h] / (1 - bow[h]); low = p(h[1:], g[-1]) if h else 1 / 128; new[g] = (c + u * low) / (H[n][h] + u)
        lp.update(new)
    out = struct.pack("<f", math.log(bow[()] / 128))
    for n in range(1, ORDER + 1):
        q = lambda v: min(255, max(0, round(-16 * math.log(v))))
        keys = {g: q(lp[g]) for g in C[n]}
        if n < ORDER:
            for h in bow:
                if len(h) == n and h not in keys: keys[h] = 255  # only the beginning of longer groups
        ks = sorted((sum(c << 7 * (n - 1 - i) for i, c in enumerate(g)), g) for g in keys); last = 0
        out += struct.pack("<I", len(ks))
        for k, _ in ks: out += varint(k - last); last = k
        out += bytes(keys[g] for _, g in ks)
        if n < ORDER: out += bytes(q(bow.get(g, 1.0)) for _, g in ks)
    return out, sum(map(len, C[1:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", required=True); ap.add_argument("--cut", type=int, default=2); a = ap.parse_args()
    W = words(a.files); body = b""; n = 0
    for base in sorted(W): m, k = model(W[base], a.cut); body += struct.pack("<I", base) + m; n += k; print(hex(base), len(W[base]), "words", k, "groups")
    b = b"BLLM" + struct.pack("<II", 1, len(W)) + body; open(a.out, "wb").write(b); print(n, "groups,", len(b), "bytes")
