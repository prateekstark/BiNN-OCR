"""binnocr FILE... : documents to Markdown, LaTeX or JSON. binnocr serve : the demo page in a browser."""
import argparse, json, os, sys, time

from . import Error, Parser, __version__, missing_tools


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"]:
        return serve(argv[1:])
    ap = argparse.ArgumentParser(prog="binnocr", description=__doc__)
    ap.add_argument("files", nargs="+", metavar="FILE", help="PDF, PNG or JPEG; - reads standard input")
    ap.add_argument("-f", "--format", choices=["markdown", "latex", "json"], default="markdown")
    ap.add_argument("-o", "--out", metavar="DIR", help="write one file per document into this folder instead of printing")
    ap.add_argument("--keep-headers", action="store_true", help="also running headers, footers and page numbers")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    failed = 0
    try:
        with Parser(threads=a.threads) as p:
            for f in a.files:
                try:
                    text = p.parse(sys.stdin.buffer.read() if f == "-" else f, a.format, keep_headers=a.keep_headers)
                except (Error, OSError) as e:
                    print(f"binnocr: {e}", file=sys.stderr)
                    failed += 1
                    continue
                if a.format == "json":
                    text = json.dumps(text, ensure_ascii=False, indent=1) + "\n"
                if a.out:
                    name = "stdin" if f == "-" else os.path.basename(f)
                    with open(os.path.join(a.out, name + {"markdown": ".md", "latex": ".tex", "json": ".json"}[a.format]), "w", encoding="utf-8") as o:
                        o.write(text)
                else:
                    sys.stdout.write(text)
    except Error as e:
        print(f"binnocr: {e}", file=sys.stderr)
        return 1
    except BrokenPipeError:  # the reader, such as `head`, has seen enough
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 1 if failed else 0


def serve(argv):
    ap = argparse.ArgumentParser(prog="binnocr serve", description="The demo page, for this computer only (127.0.0.1).")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    a = ap.parse_args(argv)
    try:
        with Parser(threads=a.threads, port=a.port) as p:
            print(f"BiNN-OCR: {p.url}  (Ctrl+C stops it)", flush=True)
            if missing_tools():
                print("PDF files need poppler-utils; images work without it", file=sys.stderr)
            if a.open:
                import webbrowser
                webbrowser.open(p.url)
            while p._process.poll() is None:
                time.sleep(0.5)
            print("the parser stopped", file=sys.stderr)
            return 1
    except KeyboardInterrupt:
        return 0
    except Error as e:
        print(f"binnocr: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
