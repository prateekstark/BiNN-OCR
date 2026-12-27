"""Till receipts: lines cut from the 626 scans of the SROIE training part (ICDAR 2019, CC-BY-4.0), and drawn lines in the look of
thermal and dot-matrix printers. The test part of SROIE is never read here. H=32, same files as the other sets.

The transcripts of SROIE are all in capitals whatever the receipt shows. The true case is the spelling (capitals, small, title, or
the case of the model's own reading) that a trained recognizer finds most likely; lines it finds unlikely in every spelling are dropped.

    python research/prepare_receipts.py --sroie train.parquet --model best.pt --out data/receipt --n 90000 --val-receipts 60
"""
import argparse, difflib, io, os, random, re, sys, unicodedata
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_print_lines import H, MAX_W, fonts

TXT = FNT = OK = None


def crop(a, box, r=None):
    """As the parser cuts lines: a small margin, contrast stretched from the ink to the paper."""
    x0, y0, x1, y1 = box
    m = [r.randint(0, 4) for _ in range(4)] if r else [3] * 4
    c = a[max(0, y0 - m[0]):y1 + m[1], max(0, x0 - m[2]):x1 + m[3]].astype(np.float32)
    if min(c.shape) < 8: return None
    if c.shape[0] < 26: k = min(3.0, 32 / c.shape[0]); c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_LANCZOS4)
    lo, hi = np.percentile(c, 4), np.percentile(c, 80)
    if hi - lo < 12: return None
    c = np.clip((c - lo) / (0.85 * (hi - lo)), 0, 1) * 255
    w = max(8, round(c.shape[1] * H / c.shape[0]))
    return None if w > MAX_W else cv2.resize(c.astype(np.uint8), (w, H), interpolation=cv2.INTER_AREA if c.shape[0] > 40 else cv2.INTER_LINEAR).T


def spellings(t, read):
    """The transcript in the case of the model's reading, and in the usual cases."""
    o = list(t.lower())
    known = [None] * len(o)
    for i, j, n in difflib.SequenceMatcher(None, t.upper(), read.upper(), False).get_matching_blocks():
        if len(read.upper()) != len(read): break
        for k in range(n): known[i + k] = read[j + k].isupper() if read[j + k].isalpha() else None
    for m in re.finditer(r"[^\W\d_]+", t):
        v = [known[i] for i in range(*m.span()) if known[i] is not None]
        rest = [known[i] for i in range(m.start() + 1, m.end()) if known[i] is not None]
        for i in range(*m.span()):
            up = known[i] if known[i] is not None else (sum(rest) * 2 > len(rest) if rest and i > m.start() else sum(v) * 2 >= len(v))
            o[i] = o[i].upper() if up else o[i]
    c = [t, "".join(o), t.lower(), t.title(), t.capitalize()]
    return [x for i, x in enumerate(c) if len(x) == len(t) and x not in c[:i]]


def real(a, chars_ok):
    import pyarrow.parquet as pq, torch
    import model
    from train_rec import collate, to_ink
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    k = torch.load(a.model, map_location="cpu", weights_only=False)
    net = model.Rec(model.Cfg(**k["cfg"]), len(k["chars"]) + 1, len(k["langs"])).to(dev)
    net.load_state_dict(k["net"]); net.eval()
    idx = {c: i + 1 for i, c in enumerate(k["chars"])}
    r, rows = random.Random(3), pq.read_table(a.sroie).to_pylist()
    r.shuffle(rows)
    parts, texts, dropped = {"val": [], "train": []}, [], 0
    for n, row in enumerate(rows):
        g = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("L"))
        L = []
        for t, b in zip(row["words"], row["bboxes"]):
            t = " ".join(unicodedata.normalize("NFC", t).split())
            c = crop(g, b) if t and set(t) | set(t.lower()) <= chars_ok else None
            if c is not None and len(c) // 4 > len(t) + sum(x == y for x, y in zip(t, t[1:])): L.append((c, t, b))
        L.sort(key=lambda q: len(q[0]))
        for i in range(0, len(L), 32):
            x, w = collate([(c, t, 0) for c, t, _ in L[i:i + 32]])
            with torch.no_grad(): lp = net(to_ink(x, dev), torch.as_tensor(w, device=dev))[0].float().log_softmax(-1).cpu()
            for j, (c, t, b) in enumerate(L[i:i + 32]):
                T = w[j] // 4
                z = lp[j, :T].argmax(-1).tolist()
                read = "".join(k["chars"][q - 1] for p, q in enumerate(z) if q and (p == 0 or q != z[p - 1]))
                S = [s for s in spellings(t, read) if set(s) <= chars_ok]
                loss = [torch.nn.functional.ctc_loss(lp[j, :T, None], torch.tensor([[idx[q] for q in s]]), torch.tensor([T]), torch.tensor([len(s)]), reduction="sum").item() for s in S]
                best = int(np.argmin(loss))
                if loss[best] / len(t) > a.worst: dropped += 1; continue
                part = "val" if n < a.val_receipts else "train"
                parts[part].append((c, S[best]))
                if part == "train":
                    texts.append(S[best])
                    for _ in range(a.cuts - 1):  # other margins: lines are never cut twice alike
                        if (d := crop(g, b, r)) is not None and len(d) // 4 > len(t) + sum(x == y for x, y in zip(t, t[1:])): parts[part].append((d, S[best]))
        if n % 100 == 99: print(n + 1, "receipts", {q: len(v) for q, v in parts.items()}, "dropped", dropped, flush=True)
    return parts, texts


def init(txt, fnt, ok):
    global TXT, FNT, OK
    TXT, FNT, OK = txt, fnt, ok
    cv2.setNumThreads(1)


def say(r):
    d = lambda n: "".join(r.choice("0123456789") for _ in range(n))
    money = lambda: f"{r.choice(['', '', 'RM', 'RM ', '$', '$ ', 'Rs.', 'Rs ', '₹', '€', '-'])}{r.randint(0, 10 ** r.randint(1, 4)):{r.choice(['', ','])}}.{d(2)}"
    date = lambda: f"{r.randint(1, 31):02d}{(s := r.choice('//--.'))}{r.randint(1, 12):02d}{s}{r.choice(['20', ''])}{r.randint(10, 29)}"
    q = r.random()
    if q < 0.40: t = r.choice(TXT)
    elif q < 0.55: t = money() + (" " + r.choice(["SR", "S", "Z", "ZR", "T", "E", "A"]) if r.random() < 0.3 else "")
    elif q < 0.65: t = r.choice(["", "", "DATE: ", "Date : ", "DATE "]) + date() + (f" {r.randint(0, 23):02d}:{d(2)}{r.choice(['', ':' + d(2), ' PM', ' AM', 'PM'])}" if r.random() < 0.6 else "")
    elif q < 0.75: t = r.choice(["TOTAL", "Total", "SUBTOTAL", "CASH", "CHANGE", "Rounding", "GST 6%", "TAX", "ITEM", "QTY", "VISA", "Net Amt"]) + r.choice([" ", ": ", " : "]) + money()
    elif q < 0.85: t = r.choice(["INV NO: ", "GST ID: ", "TEL: ", "Tel : ", "Reg No. ", "#", "CO NO: ", ""]) + r.choice([d(12), f"{d(2)}-{d(7)}", f"{d(6)}-{r.choice('ABDHKMPTUVWX')}", f"CS{d(8)}", d(13)])
    elif q < 0.92: t = f"{r.randint(1, 20)} {r.choice(['X', 'x', '@', '*'])} {money()}"
    else: t = r.choice(TXT) + " " + r.choice(TXT)
    return t.upper() if r.random() < 0.25 else t


def printed(t, r, g):
    """Black on white, 0 (paper) to 1 (ink), about 30 pixels high."""
    f = r.choice(FNT["mono"]) if r.random() < 0.75 and FNT["mono"] else r.choice(FNT["print"])
    dots = r.random() < 0.35
    px = r.randint(9, 13) if dots else r.randint(26, 40)
    ft = ImageFont.truetype(f, px)
    x0, y0, x1, y1 = ft.getbbox(t)
    im = Image.new("L", (x1 - x0 + 8, y1 - y0 + 6), 0)
    ImageDraw.Draw(im).text((4 - x0, 3 - y0), t, font=ft, fill=255, stroke_width=1 if not dots and r.random() < 0.2 else 0)
    a = np.asarray(im, np.float32) / 255
    if dots:  # needles: every pixel becomes a round spot
        k = r.choice([3, 4])
        a = np.kron((a > r.uniform(0.3, 0.5)).astype(np.float32), np.pad(np.ones((k - 1, k - 1), np.float32), ((0, 1), (0, 1))))
        a = cv2.GaussianBlur(a, (0, 0), r.uniform(0.5, 1.2)) * r.uniform(1.1, 1.8)
    a = cv2.resize(a, (max(8, round(a.shape[1] * r.uniform(0.6, 1.25))), a.shape[0]), interpolation=cv2.INTER_AREA)  # narrow and wide print
    if r.random() < 0.5:  # worn head and pale paper: ink comes and goes along and across the line
        n = cv2.resize(g.random((3, max(2, a.shape[1] // 40))).astype(np.float32), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
        a = a * np.clip(r.uniform(0.35, 0.8) + n, 0.15, 1)
    if r.random() < 0.15:  # a needle or heating dot that is dead
        a[r.randrange(a.shape[0])] *= r.uniform(0, 0.4)
    if r.random() < 0.4: a = cv2.GaussianBlur(a, (0, 0), r.uniform(0.4, 1.1))
    if r.random() < 0.3:  # scanned small
        k = r.uniform(0.35, 0.7); a = cv2.resize(cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.clip(a, 0, 1)


def batch(job):
    seed, n = job
    r, g, out = random.Random(seed), np.random.default_rng(seed), []
    while len(out) < n:
        t = " ".join(say(r).split())
        if not t or len(t) > 80 or not set(t) <= OK: continue
        try: a = printed(t, r, g)
        except Exception: continue
        paper, ink = r.uniform(200, 255), r.uniform(0, 130)
        y = paper + (ink - paper) * a + g.normal(0, r.uniform(0, 9), a.shape)
        y = np.clip(y, 0, 255).astype(np.uint8)
        if r.random() < 0.4: y = cv2.imdecode(cv2.imencode(".jpg", y, [cv2.IMWRITE_JPEG_QUALITY, r.randint(30, 90)])[1], 0)
        ys, xs = np.where(a > 0.3)
        if len(ys) < 12: continue
        c = crop(y, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), r)
        if c is None or len(c) // 4 < len(t) + sum(x == z for x, z in zip(t, t[1:])) + 1: continue
        out.append((c, t))
    return out


def write(name, L, langs):
    with open(name + ".bin", "wb") as f:
        for c, _ in L: f.write(np.ascontiguousarray(c).tobytes())
    np.savez_compressed(name + ".npz", off=np.concatenate([[0], np.cumsum([len(c) for c, _ in L])]).astype(np.int64), text=np.asarray([t for _, t in L], object), lang=np.zeros(len(L), np.int64), langs=np.asarray(langs, object))
    print("done", name, len(L), "lines", flush=True)


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sroie", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="writes OUT_real, OUT_print and OUT_val")
    ap.add_argument("--n", type=int, default=90000)
    ap.add_argument("--val-receipts", type=int, default=60)
    ap.add_argument("--cuts", type=int, default=2)
    ap.add_argument("--worst", type=float, default=0.9, help="largest loss for each letter")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    k = torch.load(a.model, map_location="cpu", weights_only=False)
    langs, ok = [str(x) for x in k["langs"]], set(k["chars"])
    assert langs[0] == "en"
    parts, texts = real(a, ok)
    write(a.out + "_val", parts["val"], langs); write(a.out + "_real", parts["train"], langs)
    with Pool(a.jobs, init, (texts, fonts(), ok)) as p: write(a.out + "_print", [x for q in p.imap_unordered(batch, [(911 * 1000003 + i, 250) for i in range(a.n // 250)]) for x in q], langs)


if __name__ == "__main__":
    main()
