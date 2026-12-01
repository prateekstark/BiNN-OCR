"""Second training set and a degraded validation set. prepare.py and its outputs stay unchanged.

  /usr/bin/python3 research/prepare_v2.py train [lines per language]   data/train2.{bin,npz}
  /usr/bin/python3 research/prepare_v2.py val                          data/val_scan.npz

train2: same text buckets and fonts as train, with new crops plus italic, letter spacing, underline, strike, varied crops and
fragments of a neighbouring line. Characters are limited to those in train.npz so that checkpoints stay compatible.
val_scan: the val lines through the page-scan simulator's operations (rotation, blur, uneven light, noise, JPEG). This code is
independent of augment.py, but it is still synthetic.
"""
import io, math, os, random, sys, time
import numpy as np
import prepare as P
from prepare import Pango, PangoCairo, LANGS, TRAIN_FONTS, H, MAXW
from PIL import Image, ImageFilter
D = P.R + "/research/data"


def draw(text, family, size, weight, style, attrs=()):
    cr, lay = P.cr, P.lay
    d = Pango.FontDescription(); d.set_family(family); d.set_absolute_size(size * Pango.SCALE); d.set_weight(weight); d.set_style(style)
    cr.set_source_rgb(1, 1, 1); cr.paint(); cr.set_source_rgb(0, 0, 0)
    lay.set_font_description(d); lay.set_attributes(Pango.AttrList.from_string(", ".join(("0 -1 fallback false",) + tuple(attrs)))); lay.set_text(text, -1)
    if lay.get_unknown_glyphs_count(): return None
    ink, _ = lay.get_pixel_extents()
    if ink.width < 8 or ink.width > 1380 or ink.height < 6 or ink.height > 100: return None
    cr.move_to(8 - ink.x, 8 - ink.y); PangoCairo.show_layout(cr, lay); P.surf.flush()
    a = np.ndarray((120, 1400, 4), np.uint8, P.surf.get_data(), strides=(P.surf.get_stride(), 4, 1))[:, :, 1]
    return np.pad(a[8:8 + ink.height, 8:8 + ink.width], 8, constant_values=255)


def render(rng, text, family, other):
    size = rng.uniform(18, 44); attrs = []
    if rng.random() < .2: attrs.append(f"0 -1 letter-spacing {round(rng.uniform(-.02, .12) * size * Pango.SCALE)}")
    if rng.random() < .06: attrs.append("0 -1 underline single")
    elif rng.random() < .02: attrs.append("0 -1 strikethrough true")
    weight = Pango.Weight.BOLD if rng.random() < .25 else Pango.Weight.NORMAL
    style = Pango.Style.ITALIC if rng.random() < .15 else Pango.Style.NORMAL
    a = draw(text, family, size, weight, style, attrs)
    if a is None: return None
    h, w = a.shape[0] - 16, a.shape[1] - 16; p = [rng.randint(0, 6) for _ in range(4)]
    a = a[8 - p[0]:8 + h + p[1], 8 - p[2]:8 + w + p[3]].copy()
    if rng.random() < .25:                                         # part of the line above or below enters the crop
        b = draw(other, family, size, weight, style)
        if b is not None:
            n = max(1, round(rng.uniform(.05, .18) * h)); g = rng.randint(1, 5); b = b[8:-8]; S = np.full((n + g, a.shape[1]), 255, np.uint8)
            x = rng.randint(0, max(0, b.shape[1] - a.shape[1])); up = rng.random() < .5; s = (b[-n:] if up else b[:n])[:, x:x + a.shape[1]]
            S[(slice(0, n) if up else slice(g, g + n)), :s.shape[1]] = s; a = np.vstack([S, a] if up else [a, S])
    w = max(8, round(a.shape[1] * H / a.shape[0] * rng.uniform(.88, 1.12)))
    return None if w > MAXW else np.asarray(Image.fromarray(a).resize((w, H), Image.BILINEAR))


def build_train(n):
    ok_chars = set("".join(np.load(D + "/train.npz")["text"])); off, texts, langs = [0], [], []
    with open(D + "/train2.bin.tmp", "wb") as f:
        for li, lang in enumerate(LANGS):
            rng = random.Random(f"train2/{lang}"); S = P.pool(lang, 96, 256); fam = []
            for name in TRAIN_FONTS[lang]:
                assert name not in P.TEST_FONTS[lang]; c = P.any_face_chars(name); ok = [s for s in S if set(s) - {"‌", "‍"} <= c]
                if len(ok) >= 20: fam.append((name, ok))
            k = tries = 0
            while k < n:
                tries += 1; assert tries < 60 * n, lang
                name, ok = rng.choice(fam); w = rng.choice(ok).split(); m = rng.randint(1, 8); i = rng.randint(0, max(0, len(w) - m)); t = " ".join(w[i:i + m])
                if not P.mp.well_formed(t) or not set(t) <= ok_chars: continue
                a = render(rng, t, name, rng.choice(ok)[:60])
                if a is None or a.shape[1] // 4 < len(t) + sum(x == y for x, y in zip(t, t[1:])) + 1: continue
                f.write(a.T.tobytes()); off.append(off[-1] + a.shape[1]); texts.append(t); langs.append(li); k += 1
            print(lang, "kept", f"{n / tries:.2f}", "unique texts", len(set(texts[-n:])), flush=True)
    os.replace(D + "/train2.bin.tmp", D + "/train2.bin"); np.savez(D + "/train2.npz", off=np.array(off), text=np.array(texts), lang=np.array(langs))


def build_val():
    z = np.load(D + "/val.npz"); px, off = z["px"], z["off"]; out = np.empty_like(px)
    for i in range(len(off) - 1):
        rng = random.Random(f"val_scan/{i}"); nrng = np.random.default_rng(i); a = px[:, off[i]:off[i + 1]]; w = a.shape[1]
        g = min(1.5, math.degrees(math.atan(5 / w))); t = math.radians(rng.uniform(-g, g)); c, s = math.cos(t), math.sin(t); cx, cy = w / 2, H / 2
        M = (c, s, cx - c * cx - s * cy, -s, c, cy + s * cx - c * cy)
        im = Image.fromarray(a).transform((w, H), Image.AFFINE, M, Image.BICUBIC, fillcolor=255).filter(ImageFilter.GaussianBlur(rng.uniform(.4, 1.0)))
        x = np.asarray(im, np.float32); light = np.linspace(rng.uniform(.86, 1), rng.uniform(.86, 1), w)[None] * rng.uniform(.92, 1)
        x = (30 + x * (225 / 255)) * light + nrng.normal(0, rng.uniform(3, 9), x.shape); b = io.BytesIO()
        Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=rng.randint(45, 80)); b.seek(0)
        out[:, off[i]:off[i + 1]] = np.asarray(Image.open(b).convert("L"))
    np.savez(D + "/val_scan.npz", px=out, off=off, text=z["text"], lang=z["lang"])


if __name__ == "__main__":
    t = time.time()
    build_val() if sys.argv[1] == "val" else build_train(int(sys.argv[2]) if len(sys.argv) > 2 else 16000)
    print(f"{time.time() - t:.0f} s")
