"""BiTorch backend adapter for BiNN-OCR training, GRPO rollouts, and evaluation.

Replaces the legacy pure-Python FP32-emulated `bayesbinn2` layers with BiTorch's
C++/CUDA-accelerated 1-bit kernels while preserving 100% `state_dict` and `.binn`
exporter compatibility (`weight` + `weight._ste = True` + `alpha`, or `lam` + `alpha`).

Key speedups over `bayesbinn2`:
  - Training (Fwd + Bwd): Fused CUDA/AVX2 `sign_ste` kernels (1.1x-1.3x faster W1A8/W1A32,
    1.6x-3.8x faster W1A1 via packed XNOR-POPCNT `binary_linear` / `binary_conv2d`).
  - Eval / GRPO Rollouts / Frozen `ref_net`: Pre-packs 1-bit weights (`freeze()`):
      * W1A1 (`binary_activations=True`): Packed XNOR-POPCNT BGEMM / BConv2d (2.2x-21x faster).
      * W1A32 / W1A8 (`binary_activations=False`):
          - CUDA small-M (`M <= 64`, e.g. KV-cached decode & GRPO rollouts): BiTorch packed
            `w1a32_linear_packed` kernel (8x-10x faster than `bayesbinn2` on Maxwell/desktop GPUs).
          - CUDA large-M (`M > 64`): Cached binarized FP32 weight + cuBLAS GEMM (zero repeated
            `sign(W)*alpha` overhead, avoiding large-M custom kernel regression).
          - CPU: BiTorch AVX2 8KB sign-mask LUT `w1a32_linear_packed` (up to 9.8x faster).
"""

import math
import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_bitorch():
    try:
        import bitorch  # noqa: F401
        return True
    except ImportError:
        pass

    candidates = []
    env_path = os.environ.get("BITORCH_PATH")
    if env_path:
        candidates.append(env_path)
        candidates.append(os.path.join(env_path, "python"))
    # Sibling repo layout: <workspace>/../BiTorch/python
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates.append(os.path.join(os.path.dirname(repo_root), "BiTorch", "python"))
    candidates.append(os.path.expanduser("~/Projects/BiTorch/python"))

    for p in candidates:
        if os.path.isdir(os.path.join(p, "bitorch")) and p not in sys.path:
            sys.path.insert(0, p)
            try:
                import bitorch  # noqa: F401
                return True
            except ImportError:
                continue
    return False


HAS_BITORCH = _ensure_bitorch()
if not HAS_BITORCH:
    raise ImportError(
        "BiTorch could not be imported. Install BiTorch or set BITORCH_PATH to "
        "~/Projects/BiTorch/python."
    )

import bitorch  # noqa: E402
from bitorch import functional as BF  # noqa: E402
from bitorch.nn import (  # noqa: E402
    BinaryConv2d,
    BinaryLinear,
    BinaryLoRALinear,
    apply_binary_lora,
    binary_layers,
    binary_mode,
    set_mode,
    set_tau,
)
from bitorch.nn.bayes import (  # noqa: E402
    BayesBinaryConv2d as _BTBayesBinaryConv2d,
    BayesBinaryLinear as _BTBayesBinaryLinear,
)
from bitorch.nn.ste_layers import (  # noqa: E402
    STEBinaryConv2d as _BTSTEBinaryConv2d,
    STEBinaryLinear as _BTSTEBinaryLinear,
)
from bitorch.optim import BayesBiNN2, Bop, LOMOBop  # noqa: E402
from bitorch.utils import freeze_model, model_memory_stats, unfreeze_model  # noqa: E402

# Empirically tuned on GeForce 940MX (sm_50): BiTorch w1a32_gemm_cuda is 8-10x faster than
# FP32 STE for M <= 64 (decode / GRPO rollouts), whereas cuBLAS wins for M > 64 (prefill / val).
CUDA_W1A32_MAX_M = 64


def sign_ste(x: torch.Tensor, ste: str = "clipped") -> torch.Tensor:
    """Fused BiTorch C++/CUDA sign_ste with safe fallback for non-fp32 (AMP fp16/bf16)."""
    if x.dtype == torch.float32:
        return BF.sign_ste(x, ste)
    xf = x.float()
    return BF.sign_ste(xf, ste).to(x.dtype)


class STEBinaryLinear(_BTSTEBinaryLinear):
    """Drop-in BiTorch STEBinaryLinear with adaptive M-aware CUDA eval dispatch & AMP safety.

    Identical `state_dict` (`weight`, `alpha`, optional `bias`) and `weight._ste = True`
    to `bayesbinn2.ste.STEBinaryLinear`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        ste: str = "clipped",
        binary_activations: bool = False,
        pre_binarized: bool = False,
    ):
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            ste=ste,
            binary_activations=binary_activations,
        )
        self.pre_binarized = pre_binarized
        self._w_bin_cache: Optional[torch.Tensor] = None

    @torch.no_grad()
    def freeze(self) -> "STEBinaryLinear":
        self._weight_packed = BF.pack_bits(self.weight.detach().float())
        self._w_bin_cache = None
        self._frozen = True
        return self

    def unfreeze(self) -> "STEBinaryLinear":
        self._w_bin_cache = None
        return super().unfreeze()

    def _get_cached_w_bin(self, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._w_bin_cache is None
            or self._w_bin_cache.device != self.weight.device
            or self._w_bin_cache.dtype != dtype
        ):
            w_sign = torch.where(self.weight.detach() >= 0.0, 1.0, -1.0).to(dtype)
            self._w_bin_cache = (w_sign * self.alpha.detach().to(dtype)[:, None]).contiguous()
        return self._w_bin_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            if (
                not self._frozen
                or self._weight_packed is None
                or self._weight_packed.device != x.device
            ):
                self.freeze()
            if x.dtype == torch.float32:
                if self.binary_activations:
                    return BF.binary_linear_packed(
                        x, self._weight_packed, self.in_features, self.alpha, self.bias
                    )
                M = x.numel() // self.in_features
                if (not x.is_cuda) or (M <= CUDA_W1A32_MAX_M):
                    return BF.w1a32_linear_packed(
                        x, self._weight_packed, self.in_features, self.alpha, self.bias
                    )
            # Large-M CUDA or fp16 AMP eval: reuse cached binarized weight directly in cuBLAS
            x_in = torch.where(x >= 0.0, 1.0, -1.0).to(x.dtype) if self.binary_activations else x
            w_bin = self._get_cached_w_bin(x_in.dtype)
            b = self.bias.to(x_in.dtype) if self.bias is not None else None
            return F.linear(x_in, w_bin, b)

        w_bin = sign_ste(self.weight, self.ste) * self.alpha[:, None]
        x_in = sign_ste(x, self.ste) if (self.binary_activations and not self.pre_binarized) else x
        return F.linear(x_in, w_bin.to(x_in.dtype), self.bias.to(x_in.dtype) if self.bias is not None else None)


class STEBinaryConv2d(_BTSTEBinaryConv2d):
    """Drop-in BiTorch STEBinaryConv2d with packed W1A1 eval & cached binarized W1A8/W1A32 eval.

    Identical `state_dict` (`weight`, `alpha`, optional `bias`) and `weight._ste = True`
    to `bayesbinn2.ste.STEBinaryConv2d`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = False,
        ste: str = "clipped",
        binary_activations: bool = False,
        pre_binarized: bool = False,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            ste=ste,
            binary_activations=binary_activations,
        )
        self.pre_binarized = pre_binarized
        self._w_bin_cache: Optional[torch.Tensor] = None

    @torch.no_grad()
    def freeze(self) -> "STEBinaryConv2d":
        w_nhwc = self.weight.detach().float().permute(0, 2, 3, 1).contiguous().view(self.out_channels, -1)
        self._weight_packed = BF.pack_bits(w_nhwc)
        self._w_bin_cache = None
        self._frozen = True
        return self

    def unfreeze(self) -> "STEBinaryConv2d":
        self._w_bin_cache = None
        return super().unfreeze()

    def _get_cached_w_bin(self, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._w_bin_cache is None
            or self._w_bin_cache.device != self.weight.device
            or self._w_bin_cache.dtype != dtype
        ):
            w_sign = torch.where(self.weight.detach() >= 0.0, 1.0, -1.0).to(dtype)
            self._w_bin_cache = (w_sign * self.alpha.detach().to(dtype).view(-1, 1, 1, 1)).contiguous()
        return self._w_bin_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            if self.binary_activations and self.groups == 1 and x.dtype == torch.float32:
                if (
                    not self._frozen
                    or self._weight_packed is None
                    or self._weight_packed.device != x.device
                ):
                    self.freeze()
                return BF.binary_conv2d_packed(
                    x,
                    self._weight_packed,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.alpha,
                    self.bias,
                )
            x_in = torch.where(x >= 0.0, 1.0, -1.0).to(x.dtype) if self.binary_activations else x
            w_bin = self._get_cached_w_bin(x_in.dtype)
            b = self.bias.to(x_in.dtype) if self.bias is not None else None
            return self._conv_forward(x_in, w_bin, b)

        w_bin = sign_ste(self.weight, self.ste) * self.alpha.view(-1, 1, 1, 1)
        x_in = sign_ste(x, self.ste) if (self.binary_activations and not self.pre_binarized) else x
        b = self.bias.to(x_in.dtype) if self.bias is not None else None
        return self._conv_forward(x_in, w_bin.to(x_in.dtype), b)


class BayesBinaryLinear(_BTBayesBinaryLinear):
    """BiTorch BayesBinaryLinear with adaptive M-aware CUDA MAP eval dispatch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._w_bin_cache: Optional[torch.Tensor] = None

    def unfreeze(self):
        self._w_bin_cache = None
        return super().unfreeze()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled() and self.mode == "map":
            if (
                not self._frozen
                or self._weight_packed is None
                or self._weight_packed.device != x.device
            ):
                self.freeze()
            if x.dtype == torch.float32:
                if self.binary_activations:
                    return BF.binary_linear_packed(
                        x, self._weight_packed, self.in_features, self.alpha, self.bias
                    )
                M = x.numel() // self.in_features
                if (not x.is_cuda) or (M <= CUDA_W1A32_MAX_M):
                    return BF.w1a32_linear_packed(
                        x, self._weight_packed, self.in_features, self.alpha, self.bias
                    )
            if self._w_bin_cache is None or self._w_bin_cache.device != x.device or self._w_bin_cache.dtype != x.dtype:
                w_sign = torch.where(self.lam.detach() >= 0.0, 1.0, -1.0).to(x.dtype)
                self._w_bin_cache = (w_sign * self.alpha.detach().to(x.dtype)[:, None]).contiguous()
            x_in = torch.where(x >= 0.0, 1.0, -1.0).to(x.dtype) if self.binary_activations else x
            b = self.bias.to(x_in.dtype) if self.bias is not None else None
            return F.linear(x_in, self._w_bin_cache, b)

        x_in = sign_ste(x, self.ste) if self.binary_activations else x
        if self.lrt_active():
            return self.lrt_forward(x_in, F.linear)
        return F.linear(x_in, self.binary_weight().to(x_in.dtype), self.bias.to(x_in.dtype) if self.bias is not None else None)


BayesBinaryConv2d = _BTBayesBinaryConv2d

__all__ = [
    "HAS_BITORCH",
    "BF",
    "bitorch",
    "sign_ste",
    "STEBinaryLinear",
    "STEBinaryConv2d",
    "BayesBinaryLinear",
    "BayesBinaryConv2d",
    "BinaryLinear",
    "BinaryConv2d",
    "BinaryLoRALinear",
    "apply_binary_lora",
    "BayesBiNN2",
    "Bop",
    "LOMOBop",
    "binary_layers",
    "binary_mode",
    "set_mode",
    "set_tau",
    "freeze_model",
    "unfreeze_model",
    "model_memory_stats",
]
