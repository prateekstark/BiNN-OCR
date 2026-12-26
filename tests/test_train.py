"""Training-side checks: python tests/test_train.py  (needs PyTorch; the BiTorch check is skipped when it is missing)

1. The plain and the BiTorch layers give the same outputs and gradients from the same weights.
2. A run that is stopped and resumed ends with exactly the weights of an uninterrupted run.
3. The exported .binn gives the C++ engine the same logits as PyTorch.
"""
import importlib, json, os, struct, subprocess, sys, tempfile
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "research"), os.path.join(ROOT, "train")]
PY = sys.executable


def net_with(backend, cfg, state=None):
    os.environ["BINN_BACKEND"] = backend
    for m in ("model", "ste_layers"):
        sys.modules.pop(m, None)
    model = importlib.import_module("model")
    torch.manual_seed(0)
    net = model.Rec(model.Cfg(**cfg), 50, 13)
    if state:
        net.load_state_dict(state)
    return net


def backends():
    cfg = dict(w="ste", mixer="retnet", abits=8, C2=16, C3=32, D=48, L=2, heads=4)
    a = net_with("torch", cfg)
    try:
        b = net_with("bitorch", cfg, a.state_dict())
    except ImportError as e:
        return print("SKIPPED backends:", e)
    x, w = torch.rand(3, 1, 32, 80), torch.tensor([80, 64, 40])
    for mode in ("train", "eval"):
        for n in (a, b):
            getattr(n, mode)()
            n.zero_grad()
        ya, yb = a(x, w)[0], b(x, w)[0]
        assert torch.allclose(ya, yb, atol=2e-4, rtol=2e-4), (mode, (ya - yb).abs().max())
        ya.pow(2).mean().backward()
        yb.pow(2).mean().backward()
        for (n, p), q in zip(a.named_parameters(), b.parameters()):
            if p.grad is not None:
                assert torch.allclose(p.grad, q.grad, atol=1e-4, rtol=1e-3), (mode, n)
    print("ok: both backends agree")


def toy_split(d, name, n, rng):
    w = rng.integers(20, 60, n) * 4
    off = np.concatenate([[0], np.cumsum(w)])
    rng.integers(0, 256, (off[-1], 32), dtype=np.uint8).tofile(f"{d}/{name}.bin")
    np.savez(f"{d}/{name}.npz", off=off, text=np.asarray(["ab c", "ba", "cab"], object)[rng.integers(0, 3, n)],
             lang=rng.integers(0, 2, n), langs=np.asarray(["en", "hi"], object))


def resume():
    with tempfile.TemporaryDirectory() as d:
        toy_split(d, "toy", 64, np.random.default_rng(0))
        env = dict(os.environ, BINN_DATA=d, BINN_BACKEND="torch", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")

        def run(ck, steps):
            subprocess.run([PY, os.path.join(ROOT, "research/train_rec.py"), "--ckpt", f"{d}/{ck}", "--sources", "toy:1:join",
                            "--total", "1000", "--bs", "4", "--device", "cpu", "--max-steps", str(steps),
                            "--set", "D=32", "L=1", "heads=4", "C2=8", "C3=16"], env=env, check=True, capture_output=True, text=True)
        run("a", 6)
        run("b", 2)
        run("b", 4)
        a, b = (torch.load(f"{d}/{c}/last.pt", weights_only=False) for c in "ab")
        assert a["step"] == b["step"] == 6 and a["seen"] == b["seen"] == 24
        for n in a["net"]:
            assert torch.equal(a["net"][n], b["net"][n]), n
        print("ok: a resumed run equals an uninterrupted one")


def cpp(rec_logits):
    with tempfile.TemporaryDirectory() as d:
        cfg = dict(w="ste", mixer="retnet", abits=8, C2=64, C3=128, D=384, L=6, heads=6)
        net = net_with("torch", cfg).train()
        rng = np.random.default_rng(1)
        with torch.no_grad():
            for _ in range(8):  # realistic BatchNorm statistics
                net(torch.rand(4, 1, 32, 160), torch.full((4,), 160))
        net.eval()
        torch.save(dict(net=net.state_dict(), cfg=cfg, chars=[chr(97 + i) for i in range(49)], langs=["en"] * 13, step=0), f"{d}/m.pt")
        subprocess.run([PY, os.path.join(ROOT, "train/export_rec.py"), f"{d}/m.pt", f"{d}/m.binn"], check=True, capture_output=True)
        worst = 0.0
        for w in (40, 160, 640):
            px = rng.integers(0, 256, (32, w), dtype=np.uint8)
            with open(f"{d}/x", "wb") as f:
                f.write(struct.pack("<I", w) + px.tobytes())
            out = np.frombuffer(subprocess.run([rec_logits, f"{d}/m.binn", f"{d}/x"], check=True, capture_output=True).stdout, np.float32)
            with torch.no_grad():
                ref = net(1 - torch.from_numpy(px)[None, None].float() / 255, torch.tensor([w]))[0][0].numpy()
            out = out.reshape(ref.shape)
            worst = max(worst, float(np.sqrt(((out - ref) ** 2).mean() / ref.var())))
        assert worst < 0.12, worst
        print(f"ok: C++ logits match PyTorch (relative error {worst:.3f}, from 8-bit activations)")


if __name__ == "__main__":
    backends()
    resume()
    exe = os.path.join(ROOT, "build", "rec_logits")
    cpp(exe) if os.path.exists(exe) else print("SKIPPED C++: build/rec_logits is missing")
