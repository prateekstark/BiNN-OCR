"""Pack recognizer line data for a slow uplink: 16 grey levels, LZMA, 9 MB parts. The same file unpacks on Colab.

    python research/pack_data.py pack OUT_DIR train13_v2 old_scans_train:25000 cursive_train ...   (name[:max lines])
    python pack_data.py unpack DIR DATA_DIR
"""
import glob, io, lzma, os, sys, tarfile
import numpy as np

PART = 9_000_000


def pack(out, specs):
    from data_rec import Split
    os.makedirs(out, exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        def add(name, blob):
            ti = tarfile.TarInfo(name)
            ti.size = len(blob)
            tar.addfile(ti, io.BytesIO(blob))
        for spec in specs:
            name, _, n = spec.partition(":")
            s = Split(name)
            ids = np.arange(len(s.text))
            if n and int(n) < len(ids):
                ids = np.sort(np.random.default_rng(0).choice(ids, int(n), replace=False))
            px = np.concatenate([np.asarray(s.crop(i)) for i in ids])
            q = ((px.astype(np.uint16) + 8) // 17).astype(np.uint8)
            blob = lzma.compress((q[:, ::2] << 4 | q[:, 1::2]).tobytes(), preset=6)
            meta = io.BytesIO()
            np.savez_compressed(meta, off=np.concatenate([[0], np.cumsum(s.w[ids])]).astype(np.int64),
                                text=np.asarray([s.text[i] for i in ids], object), lang=s.lang[ids],
                                langs=np.asarray(s.langs, object))
            add(name + ".xz", blob)
            add(name + ".npz", meta.getvalue())
            print(f"{name}: {len(ids)} lines, {len(blob) / 1e6:.0f} MB", flush=True)
    b = buf.getvalue()
    for i in range(0, len(b), PART):
        with open(f"{out}/part_{i // PART:03d}", "wb") as f:
            f.write(b[i:i + PART])
    print(len(b) / 1e6, "MB in", -(-len(b) // PART), "parts")


def unpack(src, dst):
    os.makedirs(dst, exist_ok=True)
    b = b"".join(open(p, "rb").read() for p in sorted(glob.glob(f"{src}/part_*")))
    with tarfile.open(fileobj=io.BytesIO(b)) as tar:
        for m in tar.getmembers():
            d = tar.extractfile(m).read()
            name = os.path.join(dst, os.path.basename(m.name))
            if name.endswith(".xz"):
                p = np.frombuffer(lzma.decompress(d), np.uint8).reshape(-1, 16)
                px = np.empty((len(p), 32), np.uint8)
                px[:, ::2], px[:, 1::2] = (p >> 4) * 17, (p & 15) * 17
                px.tofile(name[:-3] + ".bin")
            else:
                open(name, "wb").write(d)
            print(m.name, len(d), flush=True)


if __name__ == "__main__":
    (pack if sys.argv[1] == "pack" else lambda o, a: unpack(o, a[0]))(sys.argv[2], sys.argv[3:])
