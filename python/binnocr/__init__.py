"""BiNN-OCR: PDF and page images to Markdown, LaTeX or JSON, on the CPU and without a network connection.

    import binnocr
    text = binnocr.parse("report.pdf")                  # Markdown
    data = binnocr.parse("report.pdf", format="json")   # dict with blocks, boxes, tables and confidences

    with binnocr.Parser(threads=4) as p:                # a parser of its own, closed at the end
        for f in files: print(p.parse(f))

The work is done by a C++ program that this module starts on a free port of the local machine and stops at exit.
"""
import atexit, json, os, shutil, socket, subprocess, tempfile, threading, time, urllib.error, urllib.parse, urllib.request

__all__ = ["Parser", "parse", "Error"]
__version__ = "0.3.0.dev0"
_HERE = os.path.dirname(os.path.abspath(__file__))
_TOOLS = ("pdftotext", "pdftoppm", "pdfinfo", "pdfimages")
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open  # never through a proxy


class Error(RuntimeError):
    pass


def missing_tools():
    """Programs of poppler-utils that are needed for PDF files and were not found."""
    return [t for t in _TOOLS if not shutil.which(t)]


class Parser:
    def __init__(self, threads=None, port=None, models_dir=None):
        self.port = self._process = self._log = None
        program = os.path.join(_HERE, "bin", "binnocr-server")
        if not os.path.exists(program):
            raise Error(f"{program} is missing: install the package instead of importing it from its source folder")
        command = [program, "--models-dir", os.path.abspath(models_dir or os.path.join(_HERE, "models")), "--web-dir", os.path.join(_HERE, "web")]
        if threads:
            command += ["--threads", str(int(threads))]
        self._log = tempfile.TemporaryFile()
        for _ in range(1 if port else 5):  # another program can take the free port before ours does
            p = port or _free_port()
            self._process = subprocess.Popen(command + ["--port", str(p)], stdin=subprocess.DEVNULL, stdout=self._log, stderr=self._log)
            if self._wait(p):
                self.port = p
                return
            self.close(keep_log=True)
        self._log.seek(0)
        text = self._log.read().decode("utf-8", "replace").strip()[-800:]
        self.close()
        raise Error("the parser did not start: " + (text or "no message"))

    def _wait(self, port, seconds=30):
        end = time.monotonic() + seconds
        while time.monotonic() < end and self._process.poll() is None:
            try:
                with _open(f"http://127.0.0.1:{port}/api/info", timeout=2) as r:
                    json.load(r)
                time.sleep(0.02)
                return self._process.poll() is None  # else something else answers on this port
            except (OSError, ValueError):
                time.sleep(0.03)
        return False

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/"

    def parse(self, source, format="markdown", filename=None, keep_headers=False, timeout=None):
        """`source`: path or bytes of a PDF, PNG or JPEG. `format`: "markdown", "latex" or "json" (gives a dict).
        `keep_headers`: also running headers, footers and page numbers."""
        kinds = {"markdown": "md", "md": "md", "latex": "latex", "tex": "latex", "json": "json"}
        if format not in kinds:
            raise ValueError(f"format must be one of {sorted(kinds)}")
        if self.port is None:
            raise Error("this parser is closed")
        if isinstance(source, (bytes, bytearray, memoryview)):
            body, name = bytes(source), filename or "document"
        else:
            with open(source, "rb") as f:
                body = f.read()
            name = filename or os.path.basename(os.fspath(source))
        if not body:
            raise Error(f"{name} is empty")
        if body[:4] == b"%PDF" and missing_tools():
            raise Error("PDF files need poppler-utils (missing: " + ", ".join(missing_tools()) + "); on Debian and Ubuntu: apt install poppler-utils")
        query = dict(filename=name, format=kinds[format])
        if keep_headers:
            query["headers"] = "keep"
        request = urllib.request.Request(self.url + "api/parse?" + urllib.parse.urlencode(query), data=body, headers={"Content-Type": "application/octet-stream"})
        try:
            with _open(request, timeout=timeout) as r:
                answer = json.load(r)
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")
            try:
                text = json.loads(text)["error"]
            except (ValueError, KeyError, TypeError):
                pass
            raise Error(f"{name}: {text or e}") from None
        except (OSError, ValueError) as e:
            died = self._process is None or self._process.poll() is not None
            raise Error(f"{name}: " + ("the parser stopped while reading it" if died else str(e))) from e
        if answer.get("error"):
            raise Error(f"{name}: {answer['error']}")
        return json.loads(answer["output"]) if kinds[format] == "json" else answer["output"]

    def close(self, keep_log=False):
        p, self._process, self.port = self._process, None, None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        if p:
            p.wait()
        if self._log and not keep_log:
            self._log.close()
            self._log = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # the interpreter is shutting down
            pass


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_shared, _lock = None, threading.Lock()


def _close_shared():
    global _shared
    if _shared and _shared[0] == os.getpid():
        _shared[1].close()
    _shared = None


def parse(source, format="markdown", **options):
    """Reads one document with a parser that is started at the first call and kept until the program ends. See Parser.parse()."""
    global _shared
    with _lock:
        if _shared is None or _shared[0] != os.getpid() or _shared[1]._process is None or _shared[1]._process.poll() is not None:
            _shared = (os.getpid(), Parser())
    return _shared[1].parse(source, format, **options)


atexit.register(_close_shared)
