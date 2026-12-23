"""Line data for the recognizer. A batch depends only on (seed, step), so a run can stop and resume anywhere.

A source is "name:weight[:join]". With `join`, single words of one language are pasted into lines with gaps, so that real
scanned words also teach spaces.
"""
import os, unicodedata
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("BINN_DATA", os.path.join(HERE, "data"))


class Split:
    def __init__(s, name):
        z = np.load(f"{DATA}/{name}.npz", allow_pickle=True)
        b = f"{DATA}/{name}.bin"
        s.name, s.off, s.langs = name, z["off"], [str(x) for x in z["langs"]]
        s.px = np.memmap(b, np.uint8, "r").reshape(-1, 32) if os.path.exists(b) else z["px"].T  # [columns, 32]
        s.text = [unicodedata.normalize("NFC", str(t)) for t in z["text"]]
        s.lang, s.w = z["lang"].astype(np.int64), np.diff(s.off)
        s.order = np.argsort(s.w, kind="stable")
        s.by_lang = [np.flatnonzero(s.lang == l) for l in range(len(s.langs))]
        s.present = [l for l, x in enumerate(s.by_lang) if len(x)]

    def crop(s, i):
        return s.px[s.off[i]:s.off[i + 1]]


class Mix:
    def __init__(s, spec, max_w=960):
        s.src, p = [], []
        for item in spec.split(","):
            f = item.split(":")
            s.src.append((Split(f[0]), len(f) > 2 and f[2] == "join"))
            p.append(float(f[1]))
        s.p, s.max_w = np.asarray(p) / sum(p), max_w

    def chars(s):
        return sorted(set("".join("".join(sp.text) for sp, _ in s.src)) | {" "})

    def lines(s, rng, bs):
        """bs lines of similar width: [(columns uint8 [w, 32], text, lang)], and the source name."""
        sp, join = s.src[rng.choice(len(s.src), p=s.p)]
        if not join or rng.random() < 0.25:
            c = int(rng.integers(len(sp.order)))
            r = max(400, len(sp.order) // 60)
            ids = sp.order[rng.integers(max(0, c - r), min(len(sp.order), c + r), size=bs)]
            return [(sp.crop(i), sp.text[i], sp.lang[i]) for i in ids], sp.name
        target, out = int(rng.integers(160, s.max_w)), []
        for _ in range(bs):
            l = sp.present[rng.integers(len(sp.present))]
            parts, texts, w = [], [], 0
            while w < target * 0.8 and len(texts) < 14:
                i = sp.by_lang[l][rng.integers(len(sp.by_lang[l]))]
                if parts and w + sp.w[i] > s.max_w:
                    break
                c = sp.crop(i)
                if parts:  # crops carry 4 px of margin on both sides already
                    gap = int(rng.integers(0, 9))
                    parts.append(np.full((gap, 32), int(np.median(c[:2])), np.uint8))
                    w += gap
                parts.append(c)
                texts.append(sp.text[i])
                w += len(c)
            out.append((np.concatenate(parts), " ".join(texts), l))
        return out, sp.name + "+join"


def collate(lines):
    """Ink-positive float batch is built on the GPU: returns uint8 [B, 32, W] and widths."""
    w = np.asarray([len(c) for c, _, _ in lines])
    W = int(w.max() + 3) // 4 * 4
    x = np.full((len(lines), W, 32), 255, np.uint8)
    for n, (c, _, _) in enumerate(lines):
        x[n, :len(c)] = c
    return x.transpose(0, 2, 1), w
