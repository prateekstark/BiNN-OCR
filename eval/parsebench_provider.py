"""BiNN-OCR as a provider for the official ParseBench-2 scorer (`pip install parse-bench`).

    python eval/parsebench_provider.py [--out DIR] [--groups text,tables,...] [--system binnocr|liteparse_ocria_nano]

Starts a private server from build/, parses every page of --data and scores it with the unmodified
parse-bench evaluators. Running headers are kept, as in the LiteParse pipelines, because they are in the ground truth.
Needs Python >= 3.12 with parse-bench installed; the environment used here is ~/.cache/binn-parsebench/venv.
"""
import argparse, json, os, sys, urllib.parse, urllib.request
from datetime import datetime
from pathlib import Path

from parse_bench.extensions import register_pipeline, register_provider
from parse_bench.inference.providers.base import ProviderPermanentError
from parse_bench.inference.providers.parse.liteparse import LiteParseProvider
from parse_bench.schemas.pipeline import PipelineSpec

URL = "http://127.0.0.1:%s/api/parse"
KIND = dict(heading="heading", table="table", header="page_header", pagenum="page_footer", figure="figure")


@register_provider("binnocr")
class BinnProvider(LiteParseProvider):
    """Same output shape as LiteParse, so that its normalisation and layout adapter apply unchanged."""

    def _get(self, path, fmt):
        q = urllib.parse.urlencode(dict(filename=os.path.basename(path), format=fmt, headers="keep"))
        req = urllib.request.Request(f"{URL % os.environ['BINN_PORT']}?{q}", data=open(path, "rb").read())
        try:
            return json.load(urllib.request.urlopen(req, timeout=300))["output"]
        except Exception as e:
            raise ProviderPermanentError(f"binnocr failed on {path}: {e}") from e

    def _parse(self, pdf_path):
        doc = json.loads(self._get(pdf_path, "json"))
        pages = [dict(page_index=i, text="", width=w, height=h, blocks=[]) for i, (w, h) in enumerate(doc["page_sizes"])]
        for b in doc["blocks"]:
            x0, y0, x1, y1 = b["box"]
            pages[b["page"]]["blocks"].append(dict(kind=KIND.get(b["role"], "paragraph"), text=b["text"], rows=b.get("rows"),
                                                   bbox=dict(x=x0, y=y0, width=x1 - x0, height=y1 - y0)))
        for p in pages:
            p["text"] = "\n\n".join(b["text"] for b in p["blocks"] if b["text"])
        return dict(pages=pages, num_pages=len(pages), text=self._get(pdf_path, "md"), output_format="markdown")


register_pipeline(PipelineSpec(pipeline_name="binnocr", provider_name="binnocr", product_type="parse",
                               config=dict(output_format="markdown")))


def fingerprint(build, models):
    """SHA-256 of the programs and models that make the output. gate.py compares it with the build under test."""
    import hashlib
    files = [Path(build) / n for n in ("binnocr-server", "binnocr-pdfglyphs")] + [Path(models) / n for n in ("best.binn", "math_1bit.binn", "pagenet_multi_1bit.binn", "indic_letters.bin", "table_1bit.bin")]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def main():
    import socket, subprocess, tempfile, time
    from parse_bench.pipeline.cli import PipelineCLI

    root = Path(__file__).resolve().parent.parent
    base = Path("~/.cache/binn-parsebench").expanduser()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(base / "data"))
    ap.add_argument("--out", default=str(base / "output"))
    ap.add_argument("--groups", default="", help="comma list of subsets; default: all 13")
    ap.add_argument("--system", default="binnocr", choices=["binnocr", "liteparse_ocria_nano"])
    ap.add_argument("--build", default=str(root / "build"))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--score-jobs", type=int, default=2, help="scorer processes, up to 1.5 GB each")
    ap.add_argument("--force", action="store_true", help="parse again even when results exist")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    # The scorer starts one process per CPU, up to 8, and each needs up to 1.5 GB: with 16 GB of memory that kills other programs.
    os.cpu_count = lambda: a.score_jobs
    server = None
    if a.system == "binnocr" and not a.score_only:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["BINN_PORT"] = str(s.getsockname()[1])
        server = subprocess.Popen([f"{a.build}/binnocr-server", "--port", os.environ["BINN_PORT"], "--models-dir", str(root / "models"),
                                   "--web-dir", str(root / "web")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        # Results of all subsets must come from one build: parsing with another one starts the record anew.
        rec = Path(a.out) / "build.json"
        rec.parent.mkdir(parents=True, exist_ok=True)
        mark, old = fingerprint(a.build, root / "models"), json.loads(rec.read_text()) if rec.exists() else {}
        done = set(old.get("groups", [])) if old.get("files") == mark else set()
        rec.write_text(json.dumps(dict(files=mark, groups=sorted(done | set(filter(None, a.groups.split(","))) or {"all"})), indent=1))
    try:
        return PipelineCLI().run(a.system, input_dir=a.data, output_dir=a.out, max_concurrent=a.jobs, force=a.force,
                                 group=a.groups or None, dataset="parsebench-2", open_report=False, skip_inference=a.score_only)
    finally:
        if server:
            server.kill()


if __name__ == "__main__":
    sys.exit(main())
