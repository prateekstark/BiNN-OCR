"""1-bit Vision-to-LaTeX model (BiMathNet) for BiNN-OCR.

Architecture:
  - 2D 1-bit CNN encoder: (B, 1, 64, W) -> (B, 4, W/8, D=256) with 2D sin/cos pos emb
  - 4-layer 1-bit autoregressive Transformer decoder (causal self-attn + 2D cross-attn + FFN)
  - All heavy encoder & decoder projections use STEBinaryConv2d / STEBinaryLinear (1-bit weights, ~710 KB packed)
"""
import math, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from bitorch_backend import STEBinaryConv2d, STEBinaryLinear
except Exception:  # BiTorch is not installed: same layers in plain PyTorch
    from ste_layers import STEBinaryConv2d, STEBinaryLinear
from model import Int8Conv2d, Int8Linear


class BinBlock2d(nn.Module):
    def __init__(self, ci, co, stride=(1, 1)):
        super().__init__()
        self.c = STEBinaryConv2d(ci, co, 3, stride=stride, padding=1, bias=False)
        self.b = nn.BatchNorm2d(co)
        self.p = nn.PReLU(co)
        self.stride = stride
        self.co = co
        self.rep = (co + ci - 1) // ci

    def forward(self, x):
        h = F.avg_pool2d(x, self.stride) if self.stride != (1, 1) else x
        if h.shape[1] != self.co:
            h = h.repeat(1, self.rep, 1, 1)[:, :self.co]
        return self.p(self.b(self.c(x)) + h)


def sin_pos_1d(length: int, dim: int, device):
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def sin_pos_2d(H: int, W: int, dim: int, device):
    half = dim // 2
    py = sin_pos_1d(H, half, device)[:, None, :].expand(H, W, half)
    px = sin_pos_1d(W, half, device)[None, :, :].expand(H, W, half)
    return torch.cat([py, px], dim=-1).reshape(H * W, dim)


class BitDecBlock(nn.Module):
    def __init__(self, D=256, heads=4, ffn_mult=2):
        super().__init__()
        self.D = D
        self.H = heads
        self.hd = D // heads
        # Causal self-attention
        self.n1 = nn.LayerNorm(D)
        self.sqkv = STEBinaryLinear(D, 3 * D, bias=False)
        self.so = STEBinaryLinear(D, D, bias=False)
        # Cross-attention over 2D visual encoder grid
        self.n2 = nn.LayerNorm(D)
        self.cq = STEBinaryLinear(D, D, bias=False)
        self.ckv = STEBinaryLinear(D, 2 * D, bias=False)
        self.co = STEBinaryLinear(D, D, bias=False)
        # FFN
        self.n3 = nn.LayerNorm(D)
        self.f1 = STEBinaryLinear(D, ffn_mult * D, bias=False)
        self.f2 = STEBinaryLinear(ffn_mult * D, D, bias=False)

    def _mha(self, q, k, v, attn_mask=None, key_pad_mask=None):
        B, Tq, _ = q.shape
        Tk = k.shape[1]
        q = q.view(B, Tq, self.H, self.hd).transpose(1, 2)
        k = k.view(B, Tk, self.H, self.hd).transpose(1, 2)
        v = v.view(B, Tk, self.H, self.hd).transpose(1, 2)
        sc = (q @ k.transpose(-2, -1)) * (self.hd ** -0.5)
        if attn_mask is not None:
            sc = sc.masked_fill(attn_mask, -1e4)
        if key_pad_mask is not None:
            sc = sc.masked_fill(key_pad_mask[:, None, None, :], -1e4)
        w = F.softmax(sc, dim=-1)
        out = (w @ v).transpose(1, 2).contiguous().view(B, Tq, self.D)
        return out

    def precompute_cross_kv(self, mem):
        B, S, _ = mem.shape
        k, v = self.ckv(mem).chunk(2, dim=-1)
        k = k.view(B, S, self.H, self.hd).transpose(1, 2).contiguous()
        v = v.view(B, S, self.H, self.hd).transpose(1, 2).contiguous()
        return k, v

    def forward_step(self, x, cross_kv, self_kv=None, mem_pad_mask=None):
        """Single-token incremental decode step (B, 1, D) with self-KV & precomputed cross-KV cache.
        Keeps M = B inside BiTorch's w1a32_linear_packed fast CUDA sweet spot (8-10x speedup).
        """
        B = x.shape[0]
        q, k, v = self.sqkv(self.n1(x)).chunk(3, dim=-1)
        q = q.view(B, 1, self.H, self.hd).transpose(1, 2)
        k = k.view(B, 1, self.H, self.hd).transpose(1, 2)
        v = v.view(B, 1, self.H, self.hd).transpose(1, 2)
        if self_kv is not None:
            k = torch.cat([self_kv[0], k], dim=2)
            v = torch.cat([self_kv[1], v], dim=2)
        sc = (q @ k.transpose(-2, -1)) * (self.hd ** -0.5)
        out = (F.softmax(sc, dim=-1) @ v).transpose(1, 2).contiguous().view(B, 1, self.D)
        x = x + self.so(out)

        cq = self.cq(self.n2(x)).view(B, 1, self.H, self.hd).transpose(1, 2)
        ck, cv = cross_kv
        csc = (cq @ ck.transpose(-2, -1)) * (self.hd ** -0.5)
        if mem_pad_mask is not None:
            csc = csc.masked_fill(mem_pad_mask[:, None, None, :], -1e4)
        cout = (F.softmax(csc, dim=-1) @ cv).transpose(1, 2).contiguous().view(B, 1, self.D)
        x = x + self.co(cout)

        x = x + self.f2(F.relu(self.f1(self.n3(x))))
        return x, (k, v)

    def forward(self, x, mem, causal_mask, mem_pad_mask=None):
        q, k, v = self.sqkv(self.n1(x)).chunk(3, dim=-1)
        x = x + self.so(self._mha(q, k, v, attn_mask=causal_mask))
        q = self.cq(self.n2(x))
        k, v = self.ckv(mem).chunk(2, dim=-1)
        x = x + self.co(self._mha(q, k, v, key_pad_mask=mem_pad_mask))
        x = x + self.f2(F.relu(self.f1(self.n3(x))))
        return x


class BiMathNet(nn.Module):
    def __init__(self, vocab_size: int, D: int = 256, L: int = 4, heads: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.D = D
        self.L = L
        self.heads = heads

        # 2D 1-bit CNN Encoder: (B, 1, 64, W) -> (B, D, 4, W/8)
        self.stem = nn.Sequential(
            Int8Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.PReLU(32),
        )
        self.enc = nn.Sequential(
            BinBlock2d(32, 64, stride=(2, 2)),
            BinBlock2d(64, 64),
            BinBlock2d(64, 128, stride=(2, 2)),
            BinBlock2d(128, 128),
            BinBlock2d(128, D, stride=(2, 1)),
            BinBlock2d(D, D),
        )
        self.enc_norm = nn.LayerNorm(D)

        # Autoregressive 1-bit LaTeX Decoder
        self.tok_emb = nn.Embedding(vocab_size, D)
        self.dec = nn.ModuleList([BitDecBlock(D, heads, ffn_mult=2) for _ in range(L)])
        self.dec_norm = nn.LayerNorm(D)
        self.head = Int8Linear(D, vocab_size, bias=True)

    def encode(self, img, widths=None):
        f = self.enc(self.stem(img))  # (B, D, 4, W/8)
        B, D, H, W = f.shape
        mem = f.permute(0, 2, 3, 1).reshape(B, H * W, D)
        mem = self.enc_norm(mem + sin_pos_2d(H, W, D, img.device)[None])
        mem_pad = None
        if widths is not None:
            # Valid columns in feature map: ceil(w / 8)
            valid_w = (widths + 7) // 8
            col = torch.arange(W, device=img.device)[None, :] >= valid_w[:, None]  # (B, W)
            mem_pad = col[:, None, :].expand(B, H, W).reshape(B, H * W)
        return mem, mem_pad

    def decode(self, tok_in, mem, mem_pad=None):
        B, T = tok_in.shape
        x = self.tok_emb(tok_in) + sin_pos_1d(T, self.D, tok_in.device)[None]
        causal = torch.triu(torch.ones(T, T, device=tok_in.device, dtype=torch.bool), diagonal=1)
        for blk in self.dec:
            x = blk(x, mem, causal, mem_pad)
        return self.head(self.dec_norm(x))

    def forward(self, img, tok_in, widths=None):
        mem, mem_pad = self.encode(img, widths)
        return self.decode(tok_in, mem, mem_pad)

    def precompute_cross_kv(self, mem):
        return [blk.precompute_cross_kv(mem) for blk in self.dec]

    def decode_step(self, tok_step, pos_emb_step, cross_kvs, self_kvs, mem_pad=None):
        """Decode one token step (B, 1) -> logits (B, V) + updated self_kvs."""
        x = self.tok_emb(tok_step) + pos_emb_step
        next_kvs = []
        for i, blk in enumerate(self.dec):
            x, kv = blk.forward_step(x, cross_kvs[i], self_kvs[i] if self_kvs is not None else None, mem_pad)
            next_kvs.append(kv)
        return self.head(self.dec_norm(x)).squeeze(1), next_kvs

    @torch.no_grad()
    def greedy_decode(self, img, widths=None, bos_id=1, eos_id=2, max_len=140):
        was_training = self.training
        if was_training:
            self.eval()
        try:
            mem, mem_pad = self.encode(img, widths)
            cross_kvs = self.precompute_cross_kv(mem)
            B = img.shape[0]
            pe = sin_pos_1d(max_len + 1, self.D, img.device)
            tok = torch.full((B, 1), bos_id, dtype=torch.long, device=img.device)
            done = torch.zeros(B, dtype=torch.bool, device=img.device)
            self_kvs = None
            outs = []
            for step in range(max_len):
                logits, self_kvs = self.decode_step(tok, pe[step:step + 1].unsqueeze(0), cross_kvs, self_kvs, mem_pad)
                nxt = logits.argmax(dim=-1)
                nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
                outs.append(nxt)
                tok = nxt[:, None]
                done = done | (nxt == eos_id)
                if done.all():
                    break
            return torch.stack(outs, dim=1) if outs else torch.empty((B, 0), dtype=torch.long, device=img.device)
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def rollout_sample(self, img, widths=None, G=4, bos_id=1, eos_id=2, max_len=92, temp=0.78):
        """KV-cached + BiTorch 1-bit packed parallel GRPO rollout (group 0 greedy, 1..G-1 sampled).

        Returns `seq` of shape (B * G, 1 + T_gen) starting with BOS.
        """
        bn_modes = [(m, m.training) for m in self.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        was_training = self.training
        if was_training:
            self.eval()
        try:
            mem, mem_pad = self.encode(img, widths)
            B = img.shape[0]
            # Precompute cross-KV once on B images, then expand across G rollouts!
            cross_kvs_b = self.precompute_cross_kv(mem)
            cross_kvs = [
                (
                    ck.unsqueeze(1).expand(B, G, -1, -1, -1).reshape(B * G, ck.shape[1], ck.shape[2], ck.shape[3]),
                    cv.unsqueeze(1).expand(B, G, -1, -1, -1).reshape(B * G, cv.shape[1], cv.shape[2], cv.shape[3]),
                )
                for ck, cv in cross_kvs_b
            ]
            mpad_bg = (
                mem_pad.unsqueeze(1).expand(B, G, -1).reshape(B * G, -1)
                if mem_pad is not None
                else None
            )
            pe = sin_pos_1d(max_len + 1, self.D, img.device)
            tok = torch.full((B * G, 1), bos_id, dtype=torch.long, device=img.device)
            done = torch.zeros(B * G, dtype=torch.bool, device=img.device)
            is_greedy = (torch.arange(B * G, device=img.device) % G == 0)
            self_kvs = None
            seq_parts = [tok]
            for step in range(max_len):
                lg, self_kvs = self.decode_step(tok, pe[step:step + 1].unsqueeze(0), cross_kvs, self_kvs, mpad_bg)
                g_nxt = lg.argmax(dim=-1)
                s_nxt = torch.multinomial(F.softmax(lg / temp, dim=-1), 1).squeeze(-1)
                nxt = torch.where(is_greedy, g_nxt, s_nxt)
                nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
                tok = nxt[:, None]
                seq_parts.append(tok)
                done = done | (nxt == eos_id)
                if done.all():
                    break
            return torch.cat(seq_parts, dim=1)
        finally:
            if was_training:
                self.train()
                for m, tr in bn_modes:
                    m.train(tr)


def estimate_packed_bytes(model: BiMathNet) -> int:
    b1 = sum(m.weight.numel() for m in model.modules() if isinstance(m, (STEBinaryConv2d, STEBinaryLinear)))
    b8 = sum(m.weight.numel() for m in model.modules() if isinstance(m, (Int8Conv2d, Int8Linear)))
    b8 += model.tok_emb.weight.numel()
    # Norms + biases in FP16
    fp = sum(p.numel() for n, p in model.named_parameters() if "norm" in n or ".b." in n or ".p." in n or "bias" in n)
    return b1 // 8 + b8 + fp * 2
