"""W1A1 GPU kernel against cuDNN float conv1d and against the CPU kernel (bit for bit).
python cuda/bench.py [--check-only]"""
import ctypes, sys, time
import numpy as np, torch, torch.nn.functional as F
ROOT = __file__.rsplit("/", 2)[0]
gpu = ctypes.CDLL(f"{ROOT}/build/libbinnocr_cuda.so"); cpu = ctypes.CDLL(f"{ROOT}/build/libbinnocr_capi.so")
P = ctypes.c_void_p
torch.cuda.init(); torch.manual_seed(0); torch.backends.cudnn.benchmark = True


def pack(s):  # (..., C) of +-1 -> (..., words) uint32, LSB first
    c = s.shape[-1]; pad = -c % 32
    b = np.pad(s > 0, [(0, 0)] * (s.ndim - 1) + [(0, pad)])
    return np.packbits(b, axis=-1, bitorder="little").copy().view(np.uint32)


def run(x, w, y, B, T, Co, K, dil, Cin):
    r = gpu.binnocr_cuda_conv1d(P(x.data_ptr()), P(w.data_ptr()), P(y.data_ptr()), B, T, x.shape[-1], Co, K, dil, Cin)
    assert r == 0, r


def case(B, T, C, K, dil):
    xs = np.where(np.random.rand(B, T, C) < .5, -1, 1).astype(np.int8); ws = np.where(np.random.rand(C, K, C) < .5, -1, 1).astype(np.int8)
    x = torch.from_numpy(pack(xs).astype(np.int64).astype(np.uint32).view(np.int32)).cuda(); w = torch.from_numpy(pack(ws).view(np.int32)).cuda()
    return xs, ws, x, w, torch.zeros(B, T, C, dtype=torch.int16, device="cuda")


def check():
    for B, T, C, K, dil in [(2, 17, 64, 5, 1), (3, 40, 160, 5, 2), (1, 33, 96, 3, 4), (2, 20, 640, 5, 4), (2, 9, 100, 1, 1)]:
        xs, ws, x, w, y = case(B, T, C, K, dil); run(x, w, y, B, T, C, K, dil, C); torch.cuda.synchronize()
        n = K * C; pad = np.full((B, T + 2 * dil * (K // 2), C), -1, np.int8); off = dil * (K // 2); pad[:, off:off + T] = xs
        pt = np.concatenate([pad[:, j * dil:j * dil + T] for j in range(K)], -1).reshape(-1, n)
        bits = np.packbits(pt > 0, axis=-1, bitorder="little").copy(); out = np.zeros((B * T, C), np.int32); wf = ws.reshape(C, n).copy()
        cpu.binnocr_w1a1(P(wf.ctypes.data), C, n, P(bits.ctypes.data), B * T, P(out.ctypes.data))
        ref = pt.astype(np.int32) @ wf.astype(np.int32).T
        assert (out == ref).all(); assert (y.cpu().numpy().reshape(-1, C) == out).all(), (B, T, C, K, dil)
    print("GPU equals CPU kernel and plain definition on 5 shapes")


def bench(f, n=20):
    for _ in range(5): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1e3


check()
if "--check-only" not in sys.argv:
    print(f"{'B':>3} {'T':>4} {'C':>4} {'float ms':>9} {'W1A1 ms':>9} {'speedup':>8} {'W1A1 GMAC/s':>12}")
    for B, T, C in [(1, 128, 160), (32, 128, 160), (32, 128, 320), (32, 128, 640), (128, 128, 640)]:
        xs, ws, x, w, y = case(B, T, C, 5, 1)
        fx = torch.from_numpy(xs.transpose(0, 2, 1).copy()).cuda().float(); fw = torch.from_numpy(ws.transpose(0, 2, 1).copy()).cuda().float()
        a = bench(lambda: F.conv1d(fx, fw, padding=2)); b = bench(lambda: run(x, w, y, B, T, C, 5, 1, C))
        print(f"{B:>3} {T:>4} {C:>4} {a:9.3f} {b:9.3f} {a / b:8.2f} {B * T * C * C * 5 / b / 1e6:12.1f}")
        del fx, fw, x, w, y; torch.cuda.empty_cache()
