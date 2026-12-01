"""Generate synthetic + phone-scan-degraded page images & 3-channel masks for M5 BiPageUNet.

  /usr/bin/python3 research/prepare_pages.py

Writes research/data/pages_train.npz (160 pages) and research/data/pages_val.npz (24 pages).
Strictly excludes TEST_FONTS and the frozen test text bucket (hash < 64).
"""
import os, random, sys, time
import numpy as np
from PIL import Image, ImageDraw

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/data/gen")
sys.path.insert(0, R + "/research")
import make_pages as mp
import prepare as P
from prepare_13lang import LANGS13, TRAIN_FONTS13, VAL_FONTS13
from fontlist import TEST_FONTS

OUT_W, OUT_H = 512, 704  # divisible by 16; mask is 256 x 352
MSK_W, MSK_H = OUT_W // 2, OUT_H // 2


def add_phone_scan_artifacts(img: Image.Image, rng: random.Random, nrng: np.random.Generator, other_img=None):
    """Add realistic Adobe-Scan-like dark border edges and faint reverse-page show-through."""
    x = np.asarray(img, np.float32)
    h, w = x.shape
    # 1. Faint reverse-page show-through (horizontally flipped other page at 10-22% ink opacity)
    if other_img is not None and rng.random() < 0.65:
        back = np.asarray(other_img, np.float32)[:, ::-1]
        alpha = rng.uniform(0.10, 0.22)
        x = x - alpha * (255.0 - back)
    # 2. Dark scanner / phone edge strips on 1-2 borders
    if rng.random() < 0.65:
        for side in rng.sample(["top", "bot", "left", "right"], rng.randint(1, 2)):
            thick = rng.randint(6, 28)
            val = rng.uniform(10, 75)
            if side == "top": x[:thick, :] = val
            elif side == "bot": x[-thick:, :] = val
            elif side == "left": x[:, :thick] = val
            else: x[:, -thick:] = val
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


def build_split(name, n_pages, lo, hi, font_map):
    imgs, masks = [], []
    t0 = time.time()
    prev_clean = None
    # Preload sentence pools per language
    pools = {lg: P.pool(lg, lo, hi) for lg in LANGS13}
    for lg in LANGS13:
        if len(pools[lg]) < 80:
            pools[lg] = P.pool(lg, 64, 256)

    rng_master = random.Random(f"pagenet/{name}")
    for idx in range(n_pages):
        lang = LANGS13[idx % len(LANGS13)]
        layout = mp.LAYOUTS[(idx // len(LANGS13)) % len(mp.LAYOUTS)]
        fams = [f for f in font_map[lang] if f not in TEST_FONTS[lang]]
        doc = None
        for attempt in range(40):
            rng = random.Random(f"pn/{name}/{idx}/{attempt}")
            nrng = np.random.default_rng(rng.randrange(2**32))
            font = rng.choice(fams)
            try:
                cset = mp.font_chars(font)
            except SystemExit:
                continue
            pool = [s for s in pools[lang] if set(s) - {"\u200c", "\u200d"} <= cset]
            if len(pool) < 50:
                continue
            rng.shuffle(pool)
            try:
                d = mp.Doc(rng, lang, font, layout, pool, f"{name}_{idx}")
                d.build(1)
                doc = d
                break
            except (mp.Overflow, AssertionError):
                continue
        if doc is None:
            continue

        pg = doc.pages[0]
        buf = np.ndarray((mp.H, mp.W, 4), np.uint8, pg.surf.get_data(), strides=(pg.surf.get_stride(), 4, 1))
        clean_im = Image.fromarray(buf[:, :, 1].copy())
        kind = "scan" if rng_master.random() < 0.7 else "clean"
        img, M = mp.degrade(clean_im, kind, rng, nrng)
        if kind == "scan":
            img = add_phone_scan_artifacts(img, rng, nrng, prev_clean)
        prev_clean = clean_im

        # Resize image to OUT_W x OUT_H
        img_s = np.asarray(img.resize((OUT_W, OUT_H), Image.BILINEAR), dtype=np.uint8)

        # Render 3-channel target mask at MSK_W x MSK_H
        sx, sy = MSK_W / mp.W, MSK_H / mp.H
        m_core = Image.new("L", (MSK_W, MSK_H), 0)
        m_line = Image.new("L", (MSK_W, MSK_H), 0)
        m_reg = Image.new("L", (MSK_W, MSK_H), 0)
        dc, dl, dr = ImageDraw.Draw(m_core), ImageDraw.Draw(m_line), ImageDraw.Draw(m_reg)

        for l in pg.lines:
            x0, y0, x1, y1 = l["box"]
            role = l["role"]
            if role in ("header", "pagenum"):
                continue  # train detector to ignore page furniture!
            quad_full = [((M @ [x, y, 1])[0] * sx, (M @ [x, y, 1])[1] * sy)
                         for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            dl.polygon(quad_full, fill=1)
            # Vertically shrunk core (30% top/bottom shrink so adjacent lines stay cleanly separated!)
            cy = 0.5 * (y0 + y1)
            hh = 0.22 * (y1 - y0)
            quad_core = [((M @ [x, y, 1])[0] * sx, (M @ [x, y, 1])[1] * sy)
                         for x, y in ((x0, cy - hh), (x1, cy - hh), (x1, cy + hh), (x0, cy + hh))]
            dc.polygon(quad_core, fill=1)
            if role in ("heading", "caption", "footnote"):
                dr.polygon(quad_full, fill=1)

        msk = np.stack([np.asarray(m_core, np.uint8), np.asarray(m_line, np.uint8), np.asarray(m_reg, np.uint8)], axis=0)
        imgs.append(img_s)
        masks.append(msk)
        if (len(imgs)) % 25 == 0:
            print(f"  [{name}] {len(imgs)}/{n_pages} pages ({time.time()-t0:.1f}s)", flush=True)

    out_path = f"{R}/research/data/pages_{name}.npz"
    np.savez_compressed(out_path, img=np.stack(imgs), mask=np.stack(masks))
    print(f"Saved {out_path}: {len(imgs)} pages ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    build_split("val", 26, 64, 96, VAL_FONTS13)
    build_split("train", 160, 96, 256, TRAIN_FONTS13)
