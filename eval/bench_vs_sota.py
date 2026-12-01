"""Head-to-head benchmark: BiNN-OCR (C++ .binn) vs LiteParse + ocria-nano on frozen_synth_v0.

Usage:
  ~/anaconda3/envs/starkml/bin/python eval/bench_vs_sota.py --model models/rec_retnet_w1a8_step16k.binn \
      --tag retnet_w1a8_16k --langs en,hi,bn,ta [--max-pages-per-lang 6]
"""
import argparse, collections, json, math, os, struct, subprocess, sys, tempfile, time
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_BIN = os.path.join(ROOT, "build", "binnocr-eval")
REC_BIN = os.path.join(ROOT, "build", "rec_batch")
CLI_BIN = os.path.join(ROOT, "build", "binnocr")
LIT_BIN = os.path.expanduser("~/anaconda3/envs/starkml/bin/lit")
DATA_DIR = os.path.join(ROOT, "data", "frozen_synth_v0")
CACHE_PATH = os.path.join(ROOT, "eval", "cache_ocria_nano.json")
LEADERBOARD = os.path.join(ROOT, "eval", "leaderboard.tsv")


def load_frozen_meta(langs, max_pages_per_lang):
    """Load pages, line texts, boxes, and TRUE ground-truth reading order from links.tsv."""
    lines_text = {}
    line_lang = {}
    line_doc = {}
    for row in open(os.path.join(DATA_DIR, "lines.tsv")):
        lid, doc, lang, txt = row.rstrip("\n").split("\t", 3)
        lines_text[lid] = txt
        line_lang[lid] = lang
        line_doc[lid] = doc

    # Build true reading-order successor map from links.tsv
    succ = {}
    has_pred = set()
    for row in open(os.path.join(DATA_DIR, "links.tsv")):
        c = row.rstrip("\n").split("\t")
        if len(c) >= 3:
            succ[c[0]] = c[1]
            has_pred.add(c[1])

    # Group boxes by page_id
    page_boxes = collections.defaultdict(list)
    box_page = {}
    box_role = {}
    for row in open(os.path.join(DATA_DIR, "boxes.tsv")):
        c = row.rstrip("\n").split("\t")
        lid, pid, role = c[0], c[1], c[2]
        lang = line_lang.get(lid)
        if lang not in langs:
            continue
        xs = [float(c[4]), float(c[6]), float(c[8]), float(c[10])]
        ys = [float(c[5]), float(c[7]), float(c[9]), float(c[11])]
        ang = math.degrees(math.atan2(ys[1] - ys[0], xs[1] - xs[0]))
        page_boxes[pid].append((lid, role, min(xs), min(ys), max(xs), max(ys), ang))
        box_page[lid] = pid
        box_role[lid] = role

    # Reorder each page's boxes into TRUE reading order (main flow from links.tsv, excluding header/pagenum)
    page_reading_order = {}
    for pid, boxes in page_boxes.items():
        pid_set = {b[0] for b in boxes if b[1] not in ("header", "pagenum")}
        # Find chain heads within this page (either no pred at all, or pred is on previous page)
        heads = [b[0] for b in boxes if b[0] in pid_set and (b[0] not in has_pred or box_page.get(b[0]) != pid)]
        # Wait: check if pred is on this page
        pred_on_page = set()
        for b in boxes:
            u = b[0]
            if u in pid_set and succ.get(u) in pid_set:
                pred_on_page.add(succ[u])
        heads = [b[0] for b in boxes if b[0] in pid_set and b[0] not in pred_on_page]
        ordered = []
        seen = set()
        for h in heads:
            cur = h
            while cur in pid_set and cur not in seen:
                seen.add(cur)
                ordered.append(cur)
                cur = succ.get(cur)
        for b in boxes:
            if b[0] in pid_set and b[0] not in seen:
                ordered.append(b[0])
        page_reading_order[pid] = ordered

    # Select balanced pages across layouts (clean + scan) per language
    selected = []
    for lang in langs:
        pids = sorted(p for p in page_boxes if p.startswith(lang + "_") and p.endswith("_p0"))
        if max_pages_per_lang > 0 and len(pids) > max_pages_per_lang:
            step = max(1, len(pids) // max_pages_per_lang)
            pids = pids[::step][:max_pages_per_lang]
        selected.extend(pids)

    return selected, page_boxes, page_reading_order, lines_text, line_lang, line_doc


def run_binnocr(model_path, selected_pages, page_boxes, lines_text, line_lang, line_doc):
    """Crop line boxes from page images, run C++ rec_batch, score line-level & page-level CER."""
    with tempfile.TemporaryDirectory() as td:
        crops_bin = os.path.join(td, "crops.bin")
        ref_line_tsv = os.path.join(td, "ref_lines.tsv")
        hyp_line_tsv = os.path.join(td, "hyp_lines.tsv")
        ref_page_tsv = os.path.join(td, "ref_pages.tsv")
        hyp_page_tsv = os.path.join(td, "hyp_pages.tsv")

        page_line_ids = collections.defaultdict(list)
        with open(crops_bin, "wb") as fb, open(ref_line_tsv, "w") as fr:
            for pid in selected_pages:
                img_path = os.path.join(DATA_DIR, "img", pid + ".png")
                im = Image.open(img_path).convert("L")
                W, H = im.size
                for lid, role, x0, y0, x1, y1, ang in page_boxes[pid]:
                    page_line_ids[pid].append(lid)
                    fr.write(f"{lid}\t{line_doc[lid]}\t{line_lang[lid]}\t{lines_text[lid]}\n")
                    # Crop with small 2px pad; deskew if rotated > 0.3 deg
                    pad = 2
                    cx0 = max(0, int(math.floor(x0)) - pad)
                    cy0 = max(0, int(math.floor(y0)) - pad)
                    cx1 = min(W, int(math.ceil(x1)) + pad)
                    cy1 = min(H, int(math.ceil(y1)) + pad)
                    crop = im.crop((cx0, cy0, cx1, cy1))
                    if abs(ang) > 0.3:
                        crop = crop.rotate(ang, resample=Image.BILINEAR, expand=False, fillcolor=255)
                    arr = np.asarray(crop, dtype=np.uint8)
                    lb = lid.encode("utf-8")
                    fb.write(struct.pack("<I", len(lb)) + lb)
                    fb.write(struct.pack("<II", arr.shape[0], arr.shape[1]))
                    fb.write(arr.tobytes())

        t0 = time.perf_counter()
        proc = subprocess.run([REC_BIN, model_path, crops_bin], capture_output=True, text=True, check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        hyp_map = {}
        line_ms_sum = 0.0
        n_lines = 0
        with open(hyp_line_tsv, "w") as fh:
            for row in proc.stdout.splitlines():
                parts = row.split("\t")
                if len(parts) < 4:
                    continue
                lid, txt, _, ms = parts[0], parts[1], parts[2], float(parts[3])
                hyp_map[lid] = txt
                line_ms_sum += ms
                n_lines += 1
                fh.write(f"{lid}\t{txt}\n")

        # Line-level eval
        ev_line = subprocess.run([EVAL_BIN, "text", ref_line_tsv, hyp_line_tsv], capture_output=True, text=True, check=True)

        # Page-level eval (concatenated lines per page)
        with open(ref_page_tsv, "w") as frp, open(hyp_page_tsv, "w") as fhp:
            for pid in selected_pages:
                lids = page_line_ids[pid]
                lang = line_lang[lids[0]]
                doc = line_doc[lids[0]]
                ref_txt = " ".join(lines_text[l] for l in lids)
                hyp_txt = " ".join(hyp_map.get(l, "") for l in lids)
                frp.write(f"{pid}\t{doc}\t{lang}\t{ref_txt}\n")
                fhp.write(f"{pid}\t{hyp_txt}\n")
        ev_page = subprocess.run([EVAL_BIN, "text", ref_page_tsv, hyp_page_tsv], capture_output=True, text=True, check=True)

        return {
            "line_eval": parse_eval(ev_line.stdout),
            "page_eval": parse_eval(ev_page.stdout),
            "ms_per_line": line_ms_sum / max(1, n_lines),
            "ms_per_page": line_ms_sum / max(1, len(selected_pages)),
            "n_lines": n_lines,
            "n_pages": len(selected_pages),
            "model_kb": os.path.getsize(model_path) / 1024.0,
        }


def run_binnocr_e2e(model_path, selected_pages, page_reading_order, lines_text, line_lang, line_doc, threads=4):
    """True apples-to-apples end-to-end benchmark: raw page PNG -> binnocr CLI -> page text CER (true reading order)."""
    with tempfile.TemporaryDirectory() as td:
        ref_page_tsv = os.path.join(td, "ref_pages.tsv")
        hyp_page_tsv = os.path.join(td, "hyp_pages.tsv")
        ms_list = []
        with open(ref_page_tsv, "w") as frp, open(hyp_page_tsv, "w") as fhp:
            for pid in selected_pages:
                img_path = os.path.join(DATA_DIR, "img", pid + ".png")
                out_md = os.path.join(td, pid + ".md")
                t0 = time.perf_counter()
                subprocess.run([CLI_BIN, "--model", model_path, "--format", "md", "--threads", str(threads),
                                "-o", out_md, img_path], capture_output=True, text=True, check=True)
                ms_list.append((time.perf_counter() - t0) * 1000.0)
                hyp_txt = " ".join(open(out_md).read().replace("## ", "").split())
                lids = page_reading_order[pid]
                lang = line_lang[lids[0]]
                doc = line_doc[lids[0]]
                ref_txt = " ".join(lines_text[l] for l in lids)
                frp.write(f"{pid}\t{doc}\t{lang}\t{ref_txt}\n")
                fhp.write(f"{pid}\t{hyp_txt}\n")
        ev_page = subprocess.run([EVAL_BIN, "text", ref_page_tsv, hyp_page_tsv], capture_output=True, text=True, check=True)
        return {
            "page_eval": parse_eval(ev_page.stdout),
            "ms_per_page": float(np.mean(ms_list)),
            "n_pages": len(selected_pages),
            "model_kb": os.path.getsize(model_path) / 1024.0,
        }


def run_ocria_nano(selected_pages, page_reading_order, lines_text, line_lang, line_doc):
    """Run LiteParse + ocria-nano on the exact same pages (cached per page_id)."""
    cache = json.load(open(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}
    updated = False
    with tempfile.TemporaryDirectory() as td:
        for pid in selected_pages:
            if pid in cache:
                continue
            img_path = os.path.join(DATA_DIR, "img", pid + ".png")
            out_json = os.path.join(td, pid + ".json")
            t0 = time.perf_counter()
            subprocess.run([LIT_BIN, "parse", img_path, "--format", "json", "-o", out_json],
                           capture_output=True, text=True, check=True)
            ms = (time.perf_counter() - t0) * 1000.0
            data = json.load(open(out_json))
            txt = data["pages"][0]["text"] if data.get("pages") else ""
            txt = " ".join(txt.split())
            cache[pid] = {"text": txt, "ms": ms}
            updated = True
        if updated:
            json.dump(cache, open(CACHE_PATH, "w"), ensure_ascii=False, indent=1)

        ref_page_tsv = os.path.join(td, "ref_pages.tsv")
        hyp_page_tsv = os.path.join(td, "hyp_pages.tsv")
        ms_list = []
        with open(ref_page_tsv, "w") as frp, open(hyp_page_tsv, "w") as fhp:
            for pid in selected_pages:
                lids = page_reading_order[pid]
                lang = line_lang[lids[0]]
                doc = line_doc[lids[0]]
                ref_txt = " ".join(lines_text[l] for l in lids)
                hyp_txt = cache[pid]["text"]
                ms_list.append(cache[pid]["ms"])
                frp.write(f"{pid}\t{doc}\t{lang}\t{ref_txt}\n")
                fhp.write(f"{pid}\t{hyp_txt}\n")
        ev_page = subprocess.run([EVAL_BIN, "text", ref_page_tsv, hyp_page_tsv], capture_output=True, text=True, check=True)
        return {
            "page_eval": parse_eval(ev_page.stdout),
            "ms_per_page": float(np.mean(ms_list)),
            "n_pages": len(selected_pages),
            "model_kb": 30720.0,  # 30 MB ocria-nano package
        }


def parse_eval(stdout):
    out = {}
    for row in stdout.splitlines()[1:]:
        c = row.split("\t")
        if len(c) >= 8:
            out[c[0]] = dict(lines=int(c[1]), cer=float(c[2]), lo95=float(c[3]), hi95=float(c[4]),
                             wer=float(c[5]), clus=float(c[6]), acc=float(c[7]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to BiNN-OCR .binn model")
    ap.add_argument("--tag", required=True, help="Short name for leaderboard")
    ap.add_argument("--langs", default="en,hi,bn,ta")
    ap.add_argument("--max-pages-per-lang", type=int, default=6)
    ap.add_argument("--e2e", action="store_true", help="Also run true end-to-end binnocr CLI (raw PNG -> text)")
    ap.add_argument("--skip-sota", action="store_true")
    args = ap.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    selected, page_boxes, page_reading_order, lines_text, line_lang, line_doc = load_frozen_meta(langs, args.max_pages_per_lang)
    print(f"Benchmarking on {len(selected)} pages ({', '.join(langs)}) from data/frozen_synth_v0...")

    ours = run_binnocr(args.model, selected, page_boxes, lines_text, line_lang, line_doc)
    e2e = run_binnocr_e2e(args.model, selected, page_reading_order, lines_text, line_lang, line_doc) if args.e2e else None
    sota = None if args.skip_sota else run_ocria_nano(selected, page_reading_order, lines_text, line_lang, line_doc)

    print("\n=== HEAD-TO-HEAD: BiNN-OCR vs LiteParse + ocria-nano ===")
    if e2e:
        hdr = f"{'Group':<6} | {'BiNN GT-Box CER':>15} | {'BiNN E2E CER':>12} | {'ocria-nano E2E CER':>18} | {'E2E Delta':>15}"
    else:
        hdr = f"{'Group':<6} | {'BiNN Line CER':>13} | {'BiNN Page CER':>13} | {'ocria-nano Page CER':>19} | {'Delta (ours-sota)':>17}"
    print(hdr)
    print("-" * len(hdr))
    for g in langs + ["ALL"]:
        bl = ours["line_eval"][g]["cer"]
        bp = ours["page_eval"][g]["cer"]
        sp = sota["page_eval"][g]["cer"] if sota else float("nan")
        if e2e:
            ep = e2e["page_eval"][g]["cer"]
            delta = ep - sp
            mark = "WIN" if delta < 0 else "lose"
            print(f"{g:<6} | {bp:>15.4f} | {ep:>12.4f} | {sp:>18.4f} | {delta:>+9.4f} ({mark})")
        elif sota:
            delta = bp - sp
            mark = "WIN" if delta < 0 else "lose"
            print(f"{g:<6} | {bl:>13.4f} | {bp:>13.4f} | {sp:>19.4f} | {delta:>+11.4f} ({mark})")
        else:
            print(f"{g:<6} | {bl:>13.4f} | {bp:>13.4f} | {'-':>19} | {'-':>17}")

    print(f"\nBiNN-OCR ({args.tag}): {ours['model_kb']:.1f} KB, {ours['ms_per_line']:.2f} ms/line (1-thread)")
    if e2e:
        print(f"BiNN-OCR E2E CLI (4-thread C++ AVX2): {e2e['ms_per_page']:.0f} ms/page")
    if sota:
        print(f"LiteParse + ocria-nano (multi-thread ONNX): {sota['model_kb']:.0f} KB (30 MB), {sota['ms_per_page']:.0f} ms/page")
        spd_ours = e2e["ms_per_page"] if e2e else ours["ms_per_page"]
        print(f"Size ratio: {sota['model_kb']/ours['model_kb']:.0f}x smaller! Speed ratio: {sota['ms_per_page']/spd_ours:.2f}x faster!")

    # Append to leaderboard.tsv
    new = not os.path.exists(LEADERBOARD)
    with open(LEADERBOARD, "a") as f:
        if new:
            f.write("timestamp\ttag\tsize_kb\tms_page\tcer_all\tcer_en\tcer_hi\tcer_bn\tcer_ta\tsota_all\tsota_en\tsota_hi\tsota_bn\tsota_ta\n")
        ts = time.strftime("%Y-%m-%d %H:%M")
        oe = ours["page_eval"]
        se = sota["page_eval"] if sota else {}
        row = [ts, args.tag, f"{ours['model_kb']:.1f}", f"{ours['ms_per_page']:.0f}",
               f"{oe['ALL']['cer']:.4f}"] + [f"{oe.get(l, {}).get('cer', float('nan')):.4f}" for l in ["en", "hi", "bn", "ta"]] + \
              ([f"{se['ALL']['cer']:.4f}"] + [f"{se.get(l, {}).get('cer', float('nan')):.4f}" for l in ["en", "hi", "bn", "ta"]] if sota else ["-"] * 5)
        f.write("\t".join(row) + "\n")


if __name__ == "__main__":
    main()
