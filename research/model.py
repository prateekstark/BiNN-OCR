import math, os
import torch, torch.nn as nn, torch.nn.functional as F

# BINN_BACKEND: "bitorch", "torch", or unset (BiTorch when it is installed).
BACKEND = os.environ.get("BINN_BACKEND", "")
if BACKEND != "torch":
    try:
        from bitorch_backend import BayesBinaryConv2d, BayesBinaryLinear, STEBinaryConv2d, STEBinaryLinear, sign_ste
        BACKEND = "bitorch"
    except ImportError:
        if BACKEND == "bitorch":
            raise
        BACKEND = "torch"
if BACKEND == "torch":
    from ste_layers import STEBinaryConv2d, STEBinaryLinear, sign_ste
    BayesBinaryConv2d = BayesBinaryLinear = None  # Bayesian layers need BiTorch


class BinAct(nn.Module):
    """sign(x - shift) with the Bi-Real piecewise-quadratic gradient; one learned shift per channel."""
    def __init__(s, dim, nchw=False):
        super().__init__(); s.shift, s.nchw = nn.Parameter(torch.zeros(dim)), nchw
    def forward(self, x):
        x = x - (self.shift.view(-1, 1, 1) if self.nchw else self.shift)
        return sign_ste(x, "approx_sign")


def fq8(w):
    s = w.detach().flatten(1).abs().amax(1).clamp_min(1e-8) / 127
    s = s.view(-1, *[1] * (w.dim() - 1))
    return w + ((w / s).round().clamp(-127, 127) * s - w).detach()


class Int8Conv2d(nn.Conv2d):
    def forward(self, x): return self._conv_forward(x, fq8(self.weight), self.bias)


class Int8Linear(nn.Linear):
    def forward(self, x): return F.linear(x, fq8(self.weight), self.bias)


CONV = dict(fp=nn.Conv2d, int8=Int8Conv2d, ste=STEBinaryConv2d, bayes=BayesBinaryConv2d)
LIN = dict(fp=nn.Linear, int8=Int8Linear, ste=STEBinaryLinear, bayes=BayesBinaryLinear)


class Cfg:
    def __init__(s, **k):
        s.w, s.mixer, s.C2, s.C3, s.D, s.L, s.k, s.abits = "ste", "conv", 48, 96, 160, 4, 5, 8
        s.heads, s.K = 4, 4
        for a, b in k.items(): assert hasattr(s, a), a; setattr(s, a, b)
    def conv(s, i, o, k, stride=1, pad=0, dil=1):
        kw = dict(stride=stride, padding=pad, dilation=dil, bias=False)
        if s.w == "ste":
            kw["binary_activations"] = (s.abits == 1)
            kw["pre_binarized"] = (s.abits == 1)
        elif s.w == "bayes":
            kw["binary_activations"] = (s.abits == 1)
        return CONV[s.w](i, o, k, **kw)
    def lin(s, i, o, a8=False):
        kw = dict(bias=False)
        if s.w == "ste":
            kw["binary_activations"] = (s.abits == 1 and not a8)
            kw["pre_binarized"] = (s.abits == 1 and not a8)
        elif s.w == "bayes":
            kw["binary_activations"] = (s.abits == 1 and not a8)
        return LIN[s.w](i, o, **kw)
    def act(s, dim, nchw=False): return BinAct(dim, nchw) if s.abits == 1 else nn.Identity()
    def pad(s, h, w):
        """W1A1 has no zero, so binary activations are padded with -1. Returns (pad module, conv padding)."""
        return (nn.ConstantPad2d((w, w, h, h), -1.0), 0) if s.abits == 1 else (nn.Identity(), (h, w))


class Block2d(nn.Module):
    def __init__(s, c, i, o, stride=(1, 1)):
        super().__init__(); pm, pd = c.pad(1, 1)
        s.a, s.c, s.b, s.p = nn.Sequential(c.act(i, True), pm), c.conv(i, o, 3, stride, pd), nn.BatchNorm2d(o), nn.PReLU(o)
        s.stride, s.rep = stride, (o + i - 1) // i; s.o = o
    def forward(s, x):
        h = F.avg_pool2d(x, s.stride) if s.stride != (1, 1) else x
        if h.shape[1] != s.o: h = h.repeat(1, s.rep, 1, 1)[:, :s.o]
        return s.p(s.b(s.c(s.a(x))) + h)


class Conv1(nn.Module):
    """1-D conv over time on (B, T, D)."""
    def __init__(s, c, i):
        super().__init__(); d = 2 ** (i % 3); s.a, s.a1 = c.act(c.D), c.abits == 1
        s.pm, pd = c.pad(0, d * (c.k - 1) // 2); s.c = c.conv(c.D, c.D, (1, c.k), 1, pd, (1, d)); s.b, s.p = nn.BatchNorm1d(c.D), nn.PReLU(c.D)
    def forward(s, x, m, lang):
        z = s.a(x)
        if s.a1: z = z * m + (m - 1)  # frames past the line end read as padding
        y = s.b(s.c(s.pm(z.transpose(1, 2).unsqueeze(2))).squeeze(2)).transpose(1, 2)
        return (s.p((x + y).transpose(1, 2))).transpose(1, 2) * m


class MoE(nn.Module):
    """Conv block with one expert per routed script; only one expert runs per line."""
    def __init__(s, c, i): super().__init__(); s.e = nn.ModuleList(Conv1(c, i) for _ in range(c.K))
    def forward(s, x, m, route):
        y = torch.zeros_like(x)
        for k, e in enumerate(s.e):
            ix = (route == k).nonzero().flatten()
            if len(ix) > (1 if s.training else 0): y = y.index_copy(0, ix, e(x[ix], m[ix], None).to(y.dtype))
            elif len(ix): y = y.index_copy(0, ix, x[ix])
        return y


def rope(x):
    T, d = x.shape[-2], x.shape[-1]
    f = 1 / 100 ** (torch.arange(0, d, 2, device=x.device) / d); a = torch.arange(T, device=x.device)[:, None] * f
    c, n, u, v = a.cos(), a.sin(), x[..., ::2], x[..., 1::2]
    return torch.stack([u * c - v * n, u * n + v * c], -1).flatten(-2)


class Attn(nn.Module):
    """kind: attn (softmax), linattn (elu+1 kernel), retnet (half the heads look back, half look ahead)."""
    def __init__(s, c, i, kind):
        super().__init__(); D = c.D; s.h, s.kind = c.heads, kind
        s.n1, s.n2, s.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.o, s.f1, s.f2 = c.lin(D, 3 * D), c.lin(D, D), c.lin(D, 2 * D), c.lin(2 * D, D)
        s.a1 = c.abits == 1; s.ai, s.ao, s.af, s.ag = c.act(D), c.act(D), c.act(D), c.act(2 * D)
        s.n4 = nn.LayerNorm(2 * D) if s.a1 else nn.ReLU()  # binary: normalize, then sign
        s.gam = 1 - 2.0 ** (-2 - torch.arange(c.heads // 2).float())
    def forward(s, x, m, lang):
        B, T, D = x.shape; mk = m.transpose(1, 2)[:, None]  # B,1,1,T
        q, k, v = s.qkv(s.ai(s.n1(x))).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        with torch.autocast(x.device.type, enabled=False):  # products of queries and keys overflow half precision
            q, k, v, mk = q.float(), k.float(), v.float(), mk.float()
            if s.kind == "attn":
                a = (rope(q) @ rope(k).transpose(-1, -2)) / math.sqrt(D // s.h)
                y = a.masked_fill(mk == 0, -1e4).softmax(-1) @ v
            elif s.kind == "linattn":
                q, k = F.elu(q) + 1, (F.elu(k) + 1) * mk.transpose(-1, -2)
                z = 1 / (q @ k.sum(-2, keepdim=True).transpose(-1, -2) + 1e-4); y = (q @ (k.transpose(-1, -2) @ v)) * z
            else:
                t = torch.arange(T, device=x.device); dd = (t[:, None] - t).float(); g = s.gam.to(x.device).view(-1, 1, 1)
                dec = torch.cat([torch.where(dd >= 0, g ** dd.clamp_min(0), 0.), torch.where(dd <= 0, g ** (-dd).clamp_min(0), 0.)])
                y = ((rope(q) @ rope(k).transpose(-1, -2)) / math.sqrt(D // s.h) * dec * mk) @ v
        x = x + s.o(s.ao(s.n3(y.transpose(1, 2).reshape(B, T, D))))
        return (x + s.f2(s.ag(s.n4(s.f1(s.af(s.n2(x))))))) * m


class BDH(nn.Module):
    """After arXiv 2509.26507: sparse positive neurons, linear attention keyed by them, gated low-rank update.
    Made bidirectional by summing over all frames. One module is reused for every layer (shared weights)."""
    def __init__(s, c):
        super().__init__(); D, N = c.D, 4 * c.D
        s.e, s.ev, s.d = c.lin(D, N), c.lin(D, N), c.lin(N, D, a8=True)
        s.n1, s.n2, s.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        s.a1 = c.abits == 1; s.al, s.ae, s.av = c.act(D), c.act(D), c.act(D); s.pm, pd = c.pad(0, 1)
        s.d.a8 = True  # its input is sparse and non-negative, so it stays 8-bit
        s.loc = c.conv(D, D, (1, 3), 1, pd); s.b = nn.BatchNorm1d(D)  # local order, since the sum has none
    def forward(s, x, m, lang):
        z = s.al(x)
        if s.a1: z = z * m + (m - 1)
        x = x + s.b(s.loc(s.pm(z.transpose(1, 2).unsqueeze(2))).squeeze(2)).transpose(1, 2)
        u = s.n1(x); n = F.relu(s.e(s.ae(u))) * m; s.sparsity = (n > 0).float().mean().detach()
        a = n @ (n.transpose(1, 2) @ u) / (n.sum((1, 2), keepdim=True) + 1e-4)
        return (x + s.n3(s.d(F.relu(s.ev(s.av(s.n2(a)))) * n))) * m


class Rec(nn.Module):
    def __init__(s, c, n_cls, n_lang):
        super().__init__(); s.c = c; C1 = 32
        s.stem = nn.Sequential(nn.Conv2d(1, C1, 3, 2, 1, bias=False), nn.BatchNorm2d(C1), nn.PReLU(C1))
        s.b2 = nn.Sequential(Block2d(c, C1, c.C2, (2, 2)), Block2d(c, c.C2, c.C2), Block2d(c, c.C2, c.C2))
        s.b3 = nn.Sequential(Block2d(c, c.C2, c.C3, (2, 1)), Block2d(c, c.C3, c.C3), Block2d(c, c.C3, c.C3))
        s.ad = c.act(c.C3, True); s.down, s.bn = c.conv(c.C3, c.D, (4, 1)), nn.BatchNorm2d(c.D)
        if c.mixer == "bdh": b = BDH(c); s.mix = nn.ModuleList([b] * c.L)
        else: s.mix = nn.ModuleList(dict(conv=lambda i: Conv1(c, i), moe=lambda i: MoE(c, i)).get(c.mixer, lambda i: Attn(c, i, c.mixer))(i) for i in range(c.L))
        s.norm, s.head, s.script = nn.LayerNorm(c.D), nn.Linear(c.D, n_cls), nn.Linear(c.D, n_lang)
    def forward(s, x, w):
        h = s.bn(s.down(s.ad(s.b3(s.b2(s.stem(x)))))).squeeze(2).transpose(1, 2)
        m = (torch.arange(h.shape[1], device=x.device)[None] < (w // 4)[:, None]).float()[..., None]; h = h * m
        sc = s.script(h.sum(1) / m.sum(1)); r = sc.argmax(1)
        for b in s.mix: h = b(h, m, r)
        return s.head(s.norm(h)), sc


SLOW = 2.4  # measured on the i7-8550U (docs/M1.md): INT8 and W1A8 time per MAC, relative to W1A1
BIN = tuple(t for t in (STEBinaryConv2d, STEBinaryLinear, BayesBinaryConv2d, BayesBinaryLinear) if t)


def cost(c, n_cls, n_lang, W=256):
    """(W1A1-equivalent MACs for one W-wide line, stored bytes). Attention matmuls, stem and heads count as INT8."""
    net = Rec(c, n_cls, n_lang).eval(); mac = [0]; hs = []
    def hook(mod, i, o):
        k = 1 if isinstance(mod, BIN) and c.abits == 1 and not hasattr(mod, "a8") else SLOW
        if hasattr(mod, "kernel_size"): mac[0] += k * o.shape[1] * mod.in_channels * math.prod(mod.kernel_size) * o.shape[2] * o.shape[3]
        else: mac[0] += k * i[0].numel() * mod.out_features
    for mod in net.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)): hs.append(mod.register_forward_hook(hook))
    with torch.no_grad(): net(torch.zeros(1, 1, 32, W), torch.tensor([W]))
    T = W // 4
    mac[0] += SLOW * c.L * {"attn": 2 * T * T * c.D, "retnet": 2 * T * T * c.D, "linattn": 2 * T * c.D * c.D // c.heads, "bdh": 2 * T * 4 * c.D * c.D}.get(c.mixer, 0)
    by = 0.0
    for mod in net.modules():
        for n, p in mod.named_parameters(recurse=False):
            core = isinstance(mod, BIN) and n in ("weight", "lam")
            by += p.numel() * (1 / 8 if core else 4 if c.w == "fp" else 1 if p.dim() > 1 else 2)
    return mac[0], int(by)


def fit_width(kw, cap, n_cls, n_lang):
    """Widest D under the cap. Slow arithmetic (INT8, W1A8) also needs narrower 2-D layers, C3 = 2 * C2."""
    for C2 in range(48, 8, -8):
        best = None
        for D in range(64, 513, 16):
            if D < C2 * 10 // 3 - 16 and C2 < 48: continue   # keep the 2-D and 1-D parts balanced
            c = Cfg(**{**kw, "D": D, "C2": C2, "C3": 2 * C2})
            if cost(c, n_cls, n_lang)[0] <= cap: best = c
            else: break
        if best: return best
    raise AssertionError("cannot meet the cost cap")
