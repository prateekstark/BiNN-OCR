"""1-bit layers in plain PyTorch, with the same parameters and training rule as the BiTorch layers.

model.py uses these when BiTorch is not installed (Colab) or when BINN_BACKEND=torch. A checkpoint written with one
backend loads in the other; tests/test_train.py checks that outputs and gradients agree.
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F


def sign_ste(x, ste="clipped"):
    """sign(x) with sign(0) = +1. Backward: identity inside [-1, 1] ("clipped") or 2 - 2|x| ("approx_sign")."""
    c = x.clamp(-1, 1)
    if ste == "approx_sign":
        c = torch.where(c >= 0, 2 * c - c * c, 2 * c + c * c)
    return c + (torch.where(x >= 0, 1.0, -1.0).to(x.dtype) - c).detach()


class _Bin:
    def _init(s, n_out, n_in, ste, binary_activations, pre_binarized):
        s.ste, s.binary_activations, s.pre_binarized = ste, binary_activations, pre_binarized
        s.weight._ste = True
        s.alpha = nn.Parameter(torch.full((n_out,), 1.0 / math.sqrt(n_in)))
        nn.init.uniform_(s.weight, -1.0, 1.0)

    def _x(s, x):
        return sign_ste(x, s.ste) if s.binary_activations and not s.pre_binarized else x


class STEBinaryLinear(_Bin, nn.Linear):
    def __init__(s, i, o, bias=False, ste="clipped", binary_activations=False, pre_binarized=False):
        nn.Linear.__init__(s, i, o, bias)
        s._init(o, i, ste, binary_activations, pre_binarized)

    def forward(s, x):
        return F.linear(s._x(x), sign_ste(s.weight, s.ste) * s.alpha[:, None], s.bias)


class STEBinaryConv2d(_Bin, nn.Conv2d):
    def __init__(s, i, o, k, stride=1, padding=0, dilation=1, groups=1, bias=False, ste="clipped", binary_activations=False,
                 pre_binarized=False):
        nn.Conv2d.__init__(s, i, o, k, stride, padding, dilation, groups, bias)
        s._init(o, s.weight[0].numel(), ste, binary_activations, pre_binarized)

    def forward(s, x):
        return s._conv_forward(s._x(x), sign_ste(s.weight, s.ste) * s.alpha.view(-1, 1, 1, 1), s.bias)
