"""Real scanned lines with human transcripts: the Library of Congress and National Archives parts of allenai/olmOCR-mix-1025.

The transcripts are per page. `dump` finds and crops the lines of every page as the server does (tools/line_dump.cpp). `align` runs the
recognizer on them and fits the whole transcript to its output with one CTC alignment per page: lines may cover no text (stains,
ruled lines) and words may have no line (missed lines), both at a price. That still finds the right words when half of the
characters are misread, and it can be repeated with a better checkpoint. Pages that share text with an olmOCR-bench page
(--avoid, a JSON list of key() strings) are dropped, whatever the split.

    python prepare_letters.py dump  --pages DIR --table X.parquet --dump line_dump --model M.binn --out raw/loc [--avoid avoid.json]
    python prepare_letters.py align --raw raw/loc --ckpt best.pt --out data/letters_loc
"""
import argparse, glob, json, os, re, struct, subprocess, sys, tempfile, unicodedata, zlib
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np

A = None
SAME = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‑": "-", "…": "...", "\u00a0": " ", "ﬁ": "fi", "ﬂ": "fl"})
WORD, LINE = 0.7, 1.5  # price of leaving out one character of the transcript, one character of the plain reading


def clean(t):
    t = unicodedata.normalize("NFC", t or "").translate(SAME)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)|<[^>]{1,40}>|\*\*|__|^#+ ", " ", t, flags=re.M)
    t = re.sub(r"(\. ?){5,}", " ", t)  # leader dots
    return re.sub(r"\s+", " ", t).strip()


def key(t):
    return re.sub(r"[^a-z0-9]+", "", clean(t).lower())


def render(pdf, prefix):
    """Page image at the resolution the server would choose (page_dpi)."""
    m = re.search(r"size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout)
    if not m: return None
    side = max(float(m[1]), float(m[2])) / 72
    dpi = min(700, int(2400 / side)) if side * 200 < 1000 else max(20, int(1900 / side)) if side * 200 > 2600 else 200
    subprocess.run(["pdftoppm", "-cropbox", "-gray", "-singlefile", "-r", str(dpi), "-f", "1", "-l", "1", pdf, prefix], capture_output=True)
    return prefix + ".pgm" if os.path.exists(prefix + ".pgm") else None


def records(path):
    b, p = open(path, "rb").read(), 0
    def u32():
        nonlocal p
        p += 4
        return struct.unpack_from("<I", b, p - 4)[0]
    while p < len(b):
        n = u32(); name = b[p:p + n].decode(); p += n; lines = []
        for _ in range(u32()):
            p += 16  # box
            w = u32(); lines.append(np.frombuffer(b, np.uint8, w * 32, p).reshape(32, w)); p += w * 32
        yield name, lines


def init(a):
    global A
    A = a


def dump_job(rows):
    out = []
    with tempfile.TemporaryDirectory(dir=A.tmp) as d:
        P = {}
        for n, (pdf, truth, item) in enumerate(rows):
            f = render(pdf, f"{d}/{n}")
            if f: P[f] = (truth, item)
        r = subprocess.run([A.dump, A.model, f"{d}/o.bin"], input="".join(f + "\n" for f in P), text=True, env=dict(os.environ, OMP_NUM_THREADS="1"), stderr=subprocess.DEVNULL)
        if r.returncode: return out
        for name, lines in records(f"{d}/o.bin"):
            lines = [px for px in lines if 12 <= px.shape[1] <= 1600]
            if lines: out.append((P[name][1], P[name][0], [np.ascontiguousarray(px.T) for px in lines]))
    return out


def dump(a):
    import pyarrow.parquet as pq
    avoid = json.load(open(a.avoid)) if a.avoid else []
    files = {os.path.relpath(f, a.pages): f for f in glob.glob(a.pages + "/**/*.pdf", recursive=True)}
    rows, hit = [], 0
    for r in pq.read_table(a.table).to_pylist():
        f = files.get(r["pdf_relpath"].split(":", 1)[-1])
        if not f or r["is_rotation_valid"] is False or r["rotation_correction"] or r["is_table"] or r["is_diagram"] or r["primary_language"] not in ("en", None): continue
        t = clean(r["natural_text"]); q = key(t)
        if any(s in q for s in avoid): hit += 1; continue
        if len(t) >= 20: rows.append((f, t, r["id"]))
    if a.limit: rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))[:a.limit]]
    print(f"{len(rows)} pages, {hit} dropped because they share text with a benchmark page", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    ids, text, first, off = [], [], [0], [0]
    with Pool(a.jobs, init, (a,)) as pool, open(a.out + ".bin", "wb") as f:
        for n, pages in enumerate(pool.imap_unordered(dump_job, [rows[i:i + 8] for i in range(0, len(rows), 8)])):
            for i, t, lines in pages:
                ids.append(i); text.append(t); first.append(first[-1] + len(lines))
                for p in lines: f.write(p.tobytes()); off.append(off[-1] + len(p))
            if n % 50 == 49: print(f"{len(ids)} pages, {len(off) - 1} lines", flush=True)
    np.savez_compressed(a.out + ".npz", ids=np.asarray(ids, object), text=np.asarray(text, object), first=np.asarray(first), off=np.asarray(off))
    print(f"done: {len(ids)} pages, {len(off) - 1} lines", flush=True)


def viterbi():
    from numba import njit

    @njit(nogil=True, cache=True, fastmath=True)
    def page(lp, start, y, WORD, LINE):
        """lp [frames, classes] log-probabilities of all lines, start [lines + 1] frames, y: classes of the transcript (0 at spaces is not
        allowed; spaces have their own class, y[-1] is a space). Returns (from, to) in y and the score against the plain reading."""
        n, L, sp = len(y), len(start) - 1, y[-1]
        V = np.empty(n + 1); V[0] = 0
        word = np.zeros(n + 1, np.bool_); word[0] = True
        for j in range(1, n + 1):
            word[j] = y[j - 1] == sp
            V[j] = -WORD * j if word[j] else -1e18
        prev = np.full((L + 1, n + 1), -1, np.int32)   # word start from which a line reached this position; -1: line left out
        jump = np.zeros((L + 1, n + 1), np.int32)      # position before leaving out words
        S = np.zeros((L + 1, n + 1), np.float32)
        a, b = np.empty(n), np.empty(n + 1)
        sa, sb = np.empty(n, np.int32), np.empty(n + 1, np.int32)
        for l in range(L):
            best, chars, last = 0.0, 0, 0
            for t in range(start[l], start[l + 1]):
                k = 0
                for c in range(lp.shape[1]):
                    if lp[t, c] > lp[t, k]: k = c
                best += lp[t, k]
                if k and k != last: chars += 1
                last = k
            for j in range(n):
                a[j] = -1e18; sa[j] = 0; b[j] = V[j]; sb[j] = j
            b[n] = -1e18; sb[n] = n
            for t in range(start[l], start[l + 1]):
                pa, psa, pb, psb = -1e18, 0, b[0], sb[0]  # values of position j - 1 before this frame
                b[0] += lp[t, 0]
                for j in range(n):
                    oa, osa, ob, osb = a[j], sa[j], b[j + 1], sb[j + 1]
                    v, s = oa, osa
                    if pb > v: v, s = pb, psb
                    if j and y[j] != y[j - 1] and pa > v: v, s = pa, psa
                    a[j], sa[j] = v + lp[t, y[j]], s
                    if oa > ob: b[j + 1], sb[j + 1] = oa + lp[t, 0], osa
                    else: b[j + 1] = ob + lp[t, 0]
                    pa, psa, pb, psb = oa, osa, ob, osb
            W = np.empty(n + 1)
            for j in range(n + 1):
                W[j] = V[j] - LINE * (chars + 1); prev[l + 1, j] = -1
                if j and word[j]:  # the line ends before the space at j - 1; that space itself is free
                    v, s = b[j - 1], sb[j - 1]
                    if j >= 2 and a[j - 2] > v: v, s = a[j - 2], sa[j - 2]
                    if s < j - 1 and v - best > W[j]:
                        W[j] = v - best; prev[l + 1, j] = s; S[l + 1, j] = v - best - V[s]
            m, mj = -1e18, 0
            for j in range(n + 1):  # leaving out words
                if not word[j]: V[j] = -1e18; jump[l + 1, j] = j; continue
                if W[j] >= m - WORD * (j - mj): m, mj = W[j], j
                V[j] = m - WORD * (j - mj); jump[l + 1, j] = mj
        out = np.zeros((L, 2), np.int32); sc = np.zeros(L, np.float32)
        j = n
        for l in range(L, 0, -1):
            j = jump[l, j]
            if prev[l, j] >= 0:
                out[l - 1, 0], out[l - 1, 1], sc[l - 1] = prev[l, j], j - 1, S[l, j]
                j = prev[l, j]
        return out, sc

    return page


def align(a):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import model
    dev = a.device
    k = torch.load(a.ckpt, map_location="cpu", weights_only=False); chars = k["chars"]
    net = model.Rec(model.Cfg(**k["cfg"]), len(chars) + 1, len(k["langs"])).to(dev); net.load_state_dict(k["net"]); net.eval()
    use = [0] + [i + 1 for i, c in enumerate(chars) if ord(c) < 0x250 or c in "£§°½¼¾€¢"]  # only Latin classes: less data, same result
    idx = {chars[c - 1]: n for n, c in enumerate(use) if c}
    name = [chars[c - 1] if c else "" for c in use]
    z = np.load(a.raw + ".npz", allow_pickle=True); px = np.memmap(a.raw + ".bin", np.uint8, "r").reshape(-1, 32); off, first = z["off"], z["first"]
    fit, order = viterbi(), np.argsort(np.diff(off), kind="stable")
    use_t = torch.as_tensor(use, device=dev)

    @torch.no_grad()
    def logits(ids):
        out, ids = {}, sorted(ids, key=lambda i: off[i + 1] - off[i])
        for s in range(0, len(ids), a.bs):
            part = ids[s:s + a.bs]; w = np.asarray([off[i + 1] - off[i] for i in part]); W = int(w.max() + 3) // 4 * 4
            x = np.full((len(part), W, 32), 255, np.uint8)
            for n, i in enumerate(part): x[n, :w[n]] = px[off[i]:off[i + 1]]
            with torch.autocast("cuda", enabled=dev == "cuda"):
                q = net(1 - torch.from_numpy(x.transpose(0, 2, 1)).to(dev).float()[:, None] / 255, torch.as_tensor(w, device=dev))[0]
            q = q.float()[..., use_t].log_softmax(-1).clamp_min(-14).cpu().numpy()
            for n, i in enumerate(part): out[i] = q[n, :max(1, w[n] // 4)]
        return out

    def one(job):
        truth, L = job
        ok = np.asarray([c in idx for c in truth + " "]); y = np.asarray([idx.get(c, 0) for c in truth + " "], np.int64)
        y[~ok] = idx["."]
        q = np.concatenate(L); st = np.cumsum([0] + [len(x) for x in L])
        if len(y) * len(q) > 3e8: return [None] * len(L)
        seg, sc = fit(q.astype(np.float32), st, y, a.word, a.line)
        r = []
        for (s, e), v, x in zip(seg, sc, L):
            t = truth[s:e].strip(); g = x.argmax(1); g = "".join(name[c] for n, c in enumerate(g) if c and (n == 0 or c != g[n - 1]))
            r.append([t, float(v) / max(1, len(t)), g, e] if e > s and ok[s:e].all() else None)
        for n, x in enumerate(r):  # the transcript joins words that are divided at the end of a line
            if not x or not re.search(r"[a-z][-=]$", x[2]): continue
            h, last = x[2][:-1].split(" ")[-1], x[0].split(" ")[-1]
            after = truth[x[3]:].strip().split(" ")[0]
            for word, own in ((last, True), (after, False)):
                if len(h) >= 2 and len(word) >= len(h) + 2 and "-" not in word[:-1] and sum(p != q for p, q in zip(h, word)) <= len(h) // 4:
                    head, rest = word[:len(h)] + "-", word[len(h):]
                    x[0] = x[0][:len(x[0]) - len(last)] + head if own else x[0] + " " + head
                    y2 = r[n + 1] if n + 1 < len(r) else None
                    if y2: y2[0] = rest + y2[0][len(word):] if y2[0].split(" ")[0] == word else rest + " " + y2[0] if own else y2[0]
                    x[1] = x[1] / 2  # the word break explains most of the cost
                    if y2: y2[1] = y2[1] / 2
                    break
        # A line whose words fill the space between the words of its neighbours is in the right place, however badly it is read.
        m = [n for n, x in enumerate(r) if x]; tight = {}
        for p, n, q in zip([None] + m[:-1], m, m[1:] + [None]):
            tight[n] = (p is None or seg[n][0] - seg[p][1] <= 1) and (q is None or seg[q][0] - seg[n][1] <= 1) and (p is not None or q is not None)
        return [x and (x[0], x[1], len(x[2]), tight[n]) for n, x in enumerate(r)]

    P, keep = len(z["ids"]), []
    with ThreadPoolExecutor(a.jobs) as ex:
        for s in range(0, P, 64):
            pages = range(s, min(P, s + 64)); q = logits([i for p in pages for i in range(first[p], first[p + 1])])
            jobs = [(z["text"][p], [q[i] for i in range(first[p], first[p + 1])]) for p in pages]
            for p, r in zip(pages, ex.map(one, jobs)):
                pitch = [(off[first[p] + n + 1] - off[first[p] + n]) / len(x[0]) for n, x in enumerate(r) if x and len(x[0]) >= 10 and x[1] > -0.5]
                pitch = float(np.median(pitch)) if len(pitch) >= 3 else None
                cost = [-x[1] for x in r if x and len(x[0]) >= 10]
                worst = a.worst if cost and np.median(cost) > 0.25 else 0.7  # an easy page has no reason for a bad line
                for n, x in enumerate(r):
                    if not x: continue
                    t, v, read, tight = x; i = first[p] + n; w = off[i + 1] - off[i]
                    if len(t) < 2 or w / len(t) < 4.3 or w > 1100 or not 0.55 < (read + 1) / (len(t) + 1) < 1.8: continue
                    odd = max(w / len(t) / pitch, pitch / (w / len(t))) if pitch else 1.0
                    if v > -worst and (len(t) >= 6 or v > -0.3) and odd < (1.6 if len(t) < 10 else 1.4): keep.append((i, t, v, p))
                    elif a.tight and tight and pitch and len(t) >= 12 and -a.tight < v <= -worst and odd < 1.2: keep.append((i, t, v, p))
            if s // 64 % 10 == 9: print(f"{s + 64} of {P} pages, {len(keep)} lines kept", flush=True)
    def write(out, keep):
        offs = np.concatenate([[0], np.cumsum([off[i + 1] - off[i] for i, *_ in keep])]).astype(np.int64)
        with open(out + ".bin", "wb") as f:
            for i, *_ in keep: f.write(px[off[i]:off[i + 1]].tobytes())
        sc = np.asarray([v for _, _, v, _ in keep], np.float32)
        np.savez_compressed(out + ".npz", off=offs, text=np.asarray([t for _, t, *_ in keep], object), lang=np.zeros(len(keep), np.int64),
                            langs=np.asarray(["en"], object), err=-sc, page=np.asarray([z["ids"][p] for *_, p in keep], object))
        print(f"{out}: {len(keep)} of {len(off) - 1} lines kept, {len({p for *_, p in keep})} of {P} pages; cost per character "
              f"{np.percentile(-sc, [10, 50, 90]).round(2)}", flush=True)

    held = lambda p: a.val and zlib.crc32(str(z["ids"][p]).encode()) % 40 == 0  # the same pages in every alignment
    write(a.out, [x for x in keep if not held(x[3])])
    if a.val: write(a.val, [x for x in keep if held(x[3])])


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    d = s.add_parser("dump")
    d.add_argument("--pages", required=True); d.add_argument("--table", required=True); d.add_argument("--out", required=True)
    d.add_argument("--dump", default="build/line_dump"); d.add_argument("--model", required=True); d.add_argument("--avoid", default="")
    d.add_argument("--jobs", type=int, default=8); d.add_argument("--limit", type=int, default=0); d.add_argument("--tmp", default=None)
    d = s.add_parser("align")
    d.add_argument("--raw", required=True); d.add_argument("--ckpt", required=True); d.add_argument("--out", required=True)
    d.add_argument("--val", default="", help="write every fortieth page here instead")
    d.add_argument("--device", default="cuda"); d.add_argument("--jobs", type=int, default=8); d.add_argument("--bs", type=int, default=64)
    d.add_argument("--word", type=float, default=WORD, help="price of leaving out a character of the transcript"); d.add_argument("--line", type=float, default=LINE, help="price of leaving out a character of the reading")
    d.add_argument("--tight", type=float, default=0, help="also keep lines up to this cost whose words fill the gap between their neighbours")
    d.add_argument("--worst", type=float, default=1.6, help="highest cost per character of a kept line")
    a = p.parse_args(); dict(dump=dump, align=align)[a.cmd](a)


if __name__ == "__main__":
    main()
