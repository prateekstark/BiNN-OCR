"""Generate ~6,000 crisp H=32 English academic/exam/inline-math lines containing
previously-missing symbols (=, |, <, >, ^, _, ~, Greek α..ω/Σ/Φ/Δ/Ω, ≤, ≥, ∈, →, ±, ×, ∞)
plus conditional probability P(D|θ) = g(s,θ)h(D), norms |y - h(x)|, and linear algebra h(x) = w^T x.

Saves compact research/data/inline_math.{bin,npz} (~60 MB) for warm-started train13_v3 fine-tuning.
"""
import argparse, glob, os, random, time, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

GREEK = list("αβγδεθλμπρσφψωΓΔΘΛΣΦΨΩ")
OPS = ["=", "+", "-", "<", ">", "≤", "≥", "∈", "→", "±", "×", "~", "|"]
VARS = list("xyzuvwabcdnmkijpqrstABCDPQRSXYZW") + GREEK

TEMPLATES = [
    lambda r: f"conditional p({r.choice(GREEK)}|{r.choice(VARS)} = {r.choice(VARS)}) is conjugate to a given likelihood.",
    lambda r: f"density P({r.choice(VARS)}|{r.choice(GREEK)}) = g(s, {r.choice(GREEK)})h({r.choice(VARS)}) for some function.",
    lambda r: f"classifier of the form h(x) = w^T x + b where w ∈ R^d and b ∈ R.",
    lambda r: f"loss L_{r.choice(GREEK)}(h(x), y) = |y - h(x)| = max(0, |y - h(x)| - {r.choice(GREEK)})",
    lambda r: f"where h(x) = w^T x, and C, {r.choice(GREEK)} > 0 are parameters ({r.randint(1,5)}).",
    lambda r: f"({r.choice('abcde')}) Given a dataset D, P(D|{r.choice(GREEK)}) is independent of {r.choice(GREEK)}.",
    lambda r: f"Let {r.choice(VARS)} = f({r.choice(VARS)}) for {r.randint(0,9)} ≤ k ≤ 2^N - 1 and {r.choice(GREEK)} > 0.",
    lambda r: f"Show that |{r.choice(VARS)} - {r.choice(VARS)}| ≤ {r.choice(GREEK)} ||{r.choice(VARS)}||^2 + {r.randint(1,9)}.",
    lambda r: f"Derive an update {r.choice(GREEK)}_{r.choice('ij')} = argmin Σ_{r.choice('ij')} {r.choice(GREEK)}_{r.choice('ij')}^2 ||x_i - μ_j||^2.",
    lambda r: f"s.t. Σ_j {r.choice(GREEK)}_{r.choice('ij')} = 1, {r.choice(GREEK)}_{r.choice('ij')} ≥ 0, i = 1, 2, ..., N.",
    lambda r: f"H_(t+1) = H_t + {r.choice(GREEK)} h_(t+1), where h_(t+1) = argmin R(H_t + {r.choice(GREEK)} h).",
    lambda r: f"L(y, h(x)) = exp(-y h(x)) with y ∈ {{-1, +1}} and x ∈ R^d.",
    lambda r: f"projection Φ(x) with Kernel K(x_i, x_j) = Φ(x_i)^T Φ(x_j) → ∞.",
    lambda r: f"F : N × R → C H^2, where {r.choice(GREEK)}_1 + ... + {r.choice(GREEK)}_n = {r.randint(0,9)}.",
    lambda r: f"({r.randint(1,9)}.{r.randint(1,9)}) For {r.choice(VARS)} ~ N(μ, σ^2), E[{r.choice(VARS)}] = μ ± {r.choice(GREEK)}.",
    lambda r: f"p({r.choice(GREEK)}) = Σ_k p(z = k) p({r.choice(GREEK)}|z = k) where z ∈ {{1, ..., K}}.",
    lambda r: f"Find a sufficient statistic s(D) for P(D|{r.choice(GREEK)}) | P({r.choice(VARS)}|D).",
    lambda r: f"Verify whether (a) {r.choice(VARS)}_1 < {r.choice(VARS)}_2, (b) {r.choice(VARS)}_1 = {r.choice(VARS)}_2, (c) {r.choice(VARS)}_1 > {r.choice(VARS)}_2.",
    lambda r: f"dimension of the (l - 1)^th activation: (a) W_l, (b) stride s = {r.randint(1,4)}, (c) padding p = {r.randint(0,3)}.",
    lambda r: f"x_1, x_2 ∈ R^d | ||w||_2 ≤ C, Δw = -η ∇R(w), Ω = {{0, 1}}^n.",
]


def find_unicode_fonts():
    # DejaVu / FreeSerif / Liberation cover full Greek + math operators cleanly
    cands = []
    for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/freefont",
                 "/usr/share/fonts/truetype/liberation"):
        cands.extend(glob.glob(os.path.join(root, "*.ttf")))
    return sorted(set(cands))


def render_line(text: str, font: ImageFont.FreeTypeFont, max_w=512):
    # Render at large size then downscale cleanly to H=32
    im = Image.new("L", (max_w * 2, 72), 255)
    draw = ImageDraw.Draw(im)
    draw.text((8, 10), text, fill=0, font=font)
    arr = np.asarray(im, dtype=np.uint8)
    ink = arr < 245
    if not ink.any():
        return None
    ys, xs = np.where(ink)
    y0, y1 = max(0, int(ys.min()) - 2), min(arr.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 3), min(arr.shape[1], int(xs.max()) + 4)
    crop = Image.fromarray(arr[y0:y1, x0:x1], mode="L")
    cw, ch = crop.size
    if cw < 6 or ch < 6:
        return None
    target_h = 26
    sc = target_h / ch
    nw = max(8, int(round(cw * sc)))
    if nw > max_w - 4:
        return None
    resized = crop.resize((nw, target_h), Image.BILINEAR)
    W = ((nw + 4 + 3) // 4) * 4
    canvas = np.full((32, W), 255, dtype=np.uint8)
    y_off = (32 - target_h) // 2
    canvas[y_off:y_off + target_h, 2:2 + nw] = np.asarray(resized, dtype=np.uint8)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=77)
    a = ap.parse_args()

    fonts_p = find_unicode_fonts()
    assert fonts_p, "No DejaVu/FreeFont/Liberation TTF fonts found"
    print(f"Found {len(fonts_p)} math-capable Unicode fonts", flush=True)
    loaded_fonts = [ImageFont.truetype(p, sz) for p in fonts_p for sz in (22, 26, 30)]

    rng = random.Random(a.seed)
    imgs, texts = [], []
    t0 = time.time()
    while len(imgs) < a.n:
        txt = unicodedata.normalize("NFC", rng.choice(TEMPLATES)(rng))
        arr = render_line(txt, rng.choice(loaded_fonts))
        if arr is None:
            continue
        imgs.append(arr)
        texts.append(txt)
        if len(imgs) % 2000 == 0:
            print(f"  rendered {len(imgs)}/{a.n} ({time.time()-t0:.1f}s)", flush=True)

    off = np.zeros(len(imgs) + 1, dtype=np.int64)
    for i, im in enumerate(imgs):
        off[i + 1] = off[i] + im.shape[1]
    bin_path = os.path.join(OUT_DIR, "inline_math.bin")
    mm = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=(int(off[-1]), 32))
    for i, im in enumerate(imgs):
        mm[off[i]:off[i + 1]] = im.T
    mm.flush()
    del mm

    npz_path = os.path.join(OUT_DIR, "inline_math.npz")
    np.savez_compressed(npz_path, off=off, text=np.asarray(texts, dtype=object),
                        lang=np.zeros(len(texts), dtype=np.int64),
                        langs=np.asarray(["en"], dtype=object))
    print(f"Saved inline_math: N={len(imgs)}, bin={os.path.getsize(bin_path)/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
