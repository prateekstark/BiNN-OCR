"""Tests of the installed Python package: python tests/test_package.py  (needs poppler-utils, no other packages)."""
import json, os, subprocess, sys, tempfile, threading

os.chdir(tempfile.mkdtemp())  # nothing may depend on the working folder
sys.path = [p for p in sys.path if p and os.path.basename(p) != "tests"]
import binnocr


def pdf(lines):
    """A one-page PDF with the given lines."""
    text = "BT /F1 12 Tf 72 720 Td 16 TL " + " ".join("(%s) Tj T*" % l.replace("(", r"\(").replace(")", r"\)") for l in lines) + " ET"
    parts = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
             "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
             f"<< /Length {len(text)} >>\nstream\n{text}\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, at = b"%PDF-1.4\n", []
    for i, p in enumerate(parts, 1):
        at.append(len(out))
        out += f"{i} 0 obj\n{p}\nendobj\n".encode()
    table = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at)
    return out + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % table


def fails(f):
    try:
        f()
    except binnocr.Error as e:
        return str(e)
    raise AssertionError("no error")


doc = pdf(["A short report about nothing in particular.", "It has two lines of plain text."])
assert "short report about nothing" in binnocr.parse(doc)
assert "short report" in binnocr.parse(doc, format="latex")
data = binnocr.parse(doc, format="json")
assert data["num_pages"] == 1 and data["blocks"][0]["confidence"] == 1
name = "ein Bericht & mehr #1?.pdf"
open(name, "wb").write(doc)
assert "short report" in binnocr.parse(name)
assert "empty" in fails(lambda: binnocr.parse(b""))
fails(lambda: binnocr.parse(b"%PDF-1.4 broken"))
fails(lambda: binnocr.parse(b"this is no picture"))
assert "short report" in binnocr.parse(doc), "the parser must survive bad files"
got = []
threads = [threading.Thread(target=lambda: got.append(binnocr.parse(doc))) for _ in range(8)]
[t.start() for t in threads], [t.join() for t in threads]
assert len(got) == 8 and len(set(got)) == 1
p = binnocr.Parser(threads=2)
process = p._process
p.close()
assert process.poll() is not None and "closed" in fails(lambda: p.parse(doc))
with binnocr.Parser() as p:  # a parser that dies is reported, and parse() starts a new one
    p._process.kill(), p._process.wait()
    fails(lambda: p.parse(doc))
binnocr._shared[1]._process.kill(), binnocr._shared[1]._process.wait()
assert "short report" in binnocr.parse(doc)
run = lambda *a, **k: subprocess.run([sys.executable, "-m", "binnocr", *a], capture_output=True, **k)
r = run(name, "missing.pdf", "-o", "out")
assert r.returncode == 1 and b"missing.pdf" in r.stderr and "short report" in open(f"out/{name}.md").read()
r = run("-f", "json", "-", input=doc)
assert r.returncode == 0 and json.loads(r.stdout)["num_pages"] == 1
print("test_package: all passed")
