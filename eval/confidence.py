"""How far the reading confidence can be trusted: confidence of a line against the share of its characters that are right.

Reads lines of the recognizer's validation sets (BINN_DATA, see research/data_rec.py) with build/rec_batch, fits a rising curve on
one half of the lines and checks it on the other half.

    BINN_DATA=... python eval/confidence.py --model models/best.binn [--n 500] [--out FILE.json]
"""
import argparse, json, os, struct, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "research"), os.path.join(ROOT, "eval")]
from bench_mozhi import edit_dist
from data_rec import Split

SETS = ("val13", "mozhi_val", "old_scans_val", "screen_val", "receipt_val", "letters_val", "latin_val", "cursive_val")
AT = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98, 0.99, 1.0)  # knots of the curve


def rising(x, y, w):
    """Best curve through the knots AT that never falls (least squares with weights, by projected descent)."""
    k = np.clip(np.searchsorted(AT, x, side="right") - 1, 0, len(AT) - 2)
    f = (x - np.take(AT, k)) / (np.take(AT, k + 1) - np.take(AT, k))
    M = np.zeros((len(x), len(AT)))
    M[np.arange(len(x)), k], M[np.arange(len(x)), k + 1] = 1 - f, f
    from scipy.optimize import lsq_linear
    M = np.cumsum(M[:, ::-1], axis=1)[:, ::-1]  # the unknowns are the steps between the knots
    r = np.sqrt(w)
    s = lsq_linear(M * r[:, None], y * r, bounds=(0, 1)).x
    return np.minimum(np.cumsum(s), 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "best.binn"))
    ap.add_argument("--rec-batch", default=os.path.join(ROOT, "build", "rec_batch"))
    ap.add_argument("--n", type=int, default=500, help="lines per set")
    ap.add_argument("--out")
    a = ap.parse_args()
    rng, rows = np.random.default_rng(5), []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        truth = {}
        with open(d + "/lines", "wb") as f:
            for name in SETS:
                sp = Split(name)
                for i in rng.permutation(len(sp.text))[:a.n]:
                    c = np.ascontiguousarray(sp.crop(i).T)
                    key = f"{name}/{i}".encode()
                    truth[key.decode()] = sp.text[i]
                    f.write(struct.pack("<I", len(key)) + key + struct.pack("<II", *c.shape) + c.tobytes())
        out = subprocess.run([a.rec_batch, a.model, d + "/lines"], stdout=subprocess.PIPE, text=True, check=True).stdout
    for line in out.split("\n"):
        p = line.split("\t")
        if len(p) != 5:
            continue
        t = truth[p[0]]
        n = max(len(t), len(p[1]), 1)
        rows.append((p[0].split("/")[0], float(p[4]), 1 - edit_dist(p[1], t) / n, n))
    name, conf = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    right, n = np.array([r[2] for r in rows]), np.array([float(r[3]) for r in rows])
    fit = rng.permutation(len(rows)) % 2 == 0
    curve = rising(conf[fit], right[fit], n[fit])
    p = np.interp(conf, AT, curve)

    def gap(v, m):  # mean distance between the promised and the true share, over ten equal groups of characters
        o = np.flatnonzero(m)[np.argsort(v[m], kind="stable")]
        g = np.minimum((np.cumsum(n[o]) / n[o].sum() * 10).astype(int), 9)
        return sum(abs((n[o] * (v[o] - right[o]))[g == k].sum()) for k in range(10)) / n[o].sum()

    print(f"{len(rows)} lines. Distance to the truth on the unseen half: raw {gap(conf, ~fit):.3f}, with the curve {gap(p, ~fit):.3f}")
    print("curve", dict(zip(AT, np.round(curve, 3).tolist())))
    for s in SETS:
        m = (name == s) & ~fit
        w = n[m] / n[m].sum()
        print(f"{s:14} right {(right[m] * w).sum():.3f}  raw {(conf[m] * w).sum():.3f}  curve {(p[m] * w).sum():.3f}  gap {gap(p, m):.3f}")
    lo = 0.0
    for hi in AT[1:]:
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            print(f"  confidence {lo:.2f} to {hi:.2f}: {m.sum():5} lines, right {(right[m] * n[m]).sum() / n[m].sum():.3f}")
        lo = hi
    if a.out:
        json.dump(dict(model=os.path.basename(os.path.realpath(a.model)), rows=rows), open(a.out, "w"))


if __name__ == "__main__":
    main()
