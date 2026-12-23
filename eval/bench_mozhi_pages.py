"""BiNN-OCR against OCRia-nano-1 on Mozhi word images, with the same input for both.

OCRia is only available as a full page pipeline, so the real word images are pasted as text lines on white pages.
Both systems find and read the lines themselves. Results are matched to lines by height on the page, and a line that is
not found counts as empty. Character accuracy ignores spaces, because the gaps between words are ours.

    python eval/bench_mozhi_pages.py [--n 400] [--systems binn,ocria] [--out eval/mozhi_vs_ocria.json]
"""
import argparse, json, os, struct, subprocess, sys, tempfile, unicodedata
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_mozhi  # noqa: E402
import bench_olmocr  # noqa: E402
import gate  # noqa: E402

CODES = dict(hindi="hin", bengali="ben", tamil="tam", kannada="kan", telugu="tel", malayalam="mal")
W, H, ROWS, TOP, STEP, LEFT, WORD_H, GAP = 1240, 1754, 24, 70, 67, 140, 44, 16


def crops(path):
    with open(path, "rb") as f:
        while b := f.read(4):
            name = f.read(struct.unpack("<I", b)[0]).decode()
            h, w = struct.unpack("<II", f.read(8))
            yield name, np.frombuffer(f.read(h * w), np.uint8).reshape(h, w)


def make_pages(lang, n, out):
    path, refs = bench_mozhi.load_crops(lang, n)
    words = [(Image.fromarray(px), refs[name]) for name, px in crops(path)]
    scale = WORD_H / float(np.median([im.height for im, _ in words]))  # one scale: words keep their relative size
    lines, x = [[]], LEFT
    for im, ref in words:
        h = min(STEP - 6, max(1, round(im.height * scale)))
        w = max(1, round(im.width * h / im.height))
        if x + w > W - LEFT and lines[-1]:
            lines.append([])
            x = LEFT
        lines[-1].append((im.resize((w, h), Image.LANCZOS), x, ref))
        x += w + GAP
    pages = []
    for i in range(0, len(lines), ROWS):
        page = Image.new("L", (W, H), 255)
        for r, line in enumerate(lines[i:i + ROWS]):
            for im, x, _ in line:
                page.paste(im, (x, TOP + r * STEP + (WORD_H - im.height) // 2))
        p = os.path.join(out, f"{lang}_{i // ROWS}.png")
        page.save(p, dpi=(150, 150))
        pages.append((p, ["".join(ref for _, _, ref in line).replace(" ", "") for line in lines[i:i + ROWS]]))
    return pages


def by_row(items, page_h):
    """items: (x, y_centre, text) in any unit; page_h in the same unit."""
    rows = [[] for _ in range(ROWS)]
    for x, y, t in items:
        r = round((y / page_h * H - TOP - WORD_H / 2) / STEP)
        if 0 <= r < ROWS:
            rows[r].append((x, t))
    return [unicodedata.normalize("NFC", "".join(t for _, t in sorted(r)).replace(" ", "")) for r in rows]


def read_binn(path, _):
    import urllib.request
    req = urllib.request.Request(bench_olmocr.BINN_URL + "?filename=p.png&format=json&headers=keep", data=open(path, "rb").read())
    doc = json.loads(json.load(urllib.request.urlopen(req, timeout=120))["output"])
    return by_row([(ln["box"][0], (ln["box"][1] + ln["box"][3]) / 2, ln["text"]) for b in doc["blocks"] for ln in b["lines"]], H)


def read_ocria(path, lang):
    r = subprocess.run([bench_olmocr.LIT_BIN, "parse", path, "--format", "json", "--ocr-backend", "ocria-nano", "--ocr-language",
                        CODES[lang], "--keep-headers-footers", "--preserve-small-text", "-q"], capture_output=True, text=True, check=True)
    page = json.loads(r.stdout)["pages"][0]
    items = page["text_items"]
    return by_row([(t["x"], t["y"] + t["height"] / 2, t["text"]) for t in items], page["height"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--langs", default=",".join(CODES))
    ap.add_argument("--systems", default="binn,ocria")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = {}
    with tempfile.TemporaryDirectory() as td, gate.Server(os.path.join(gate.ROOT, "build")):
        for lang in a.langs.split(","):
            pages = make_pages(lang, a.n, td)
            out[lang] = {}
            for name in a.systems.split(","):
                read = dict(binn=read_binn, ocria=read_ocria)[name]
                err = tot = exact = empty = 0
                for p, truth in pages:
                    for ref, hyp in zip(truth, read(p, lang)):
                        err += bench_mozhi.edit_dist(hyp, ref)
                        tot += max(1, len(ref))
                        exact += hyp == ref
                        empty += not hyp
                n = sum(len(t) for _, t in pages)
                out[lang][name] = dict(ca=max(0.0, 100 * (1 - err / tot)), exact_lines=100 * exact / n, missed_lines=100 * empty / n, lines=n)
            print(lang, {k: {m: round(x, 1) for m, x in v.items()} for k, v in out[lang].items()}, flush=True)
    for s in a.systems.split(","):
        print(f"mean character accuracy {s}: {sum(v[s]['ca'] for v in out.values()) / len(out):.2f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
