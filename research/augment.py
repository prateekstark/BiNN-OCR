"""Strong line augmentation on the GPU. Input: ink x in [0,1], (B,1,32,W), zero background; widths w (B,).

Every choice is per line. A share of lines (`clean`) is left to the mild v1 augmentation so that clean accuracy is kept.
Geometry never leaves the 32 px height budget by much, and line length and label stay unchanged.
"""
import math
import torch, torch.nn.functional as F

_D = torch.tensor([[math.sqrt((1 if k == 0 else 2) / 8) * math.cos(math.pi * (2 * n + 1) * k / 16) for n in range(8)] for k in range(8)])
_Q = torch.tensor([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56],
                   [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                   [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]]).float()   # JPEG luminance table


def mild(x):
    """The v1 augmentation: contrast, background, blur, noise."""
    r = lambda: torch.rand(len(x), 1, 1, 1, device=x.device)
    x = x * (0.45 + 0.55 * r()) + 0.25 * r()
    x = torch.where(r() < 0.3, F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1), x)
    return x + torch.randn_like(x) * 0.12 * r()


def jpeg(x, q):
    """Grayscale JPEG at quality q (B,1,1,1). Width is a multiple of 4, so pad to 8."""
    B, _, H, W = x.shape; p = (-W) % 8; y = F.pad(x, (0, p, 0, 0), mode="replicate") * 255 - 128
    D, Q = _D.to(x), _Q.to(x); W2 = W + p
    s = torch.where(q < 50, 5000 / q, 200 - 2 * q); T = ((Q[None] * s.view(B, 1, 1) + 50) / 100).floor().clamp(1, 255)
    b = y.view(B, H // 8, 8, W2 // 8, 8).permute(0, 1, 3, 2, 4); T = T[:, None, None]
    c = torch.round(D @ b @ D.T / T) * T
    y = (D.T @ c @ D).permute(0, 1, 3, 2, 4).reshape(B, 1, H, W2)
    return ((y + 128) / 255)[..., :W]


def noise1d(B, n, W, dev):
    """Smooth noise in about [-1,1], (B,W), with n control points."""
    return F.interpolate(torch.rand(B, 1, n, device=dev) * 2 - 1, size=W, mode="linear", align_corners=True)[:, 0]


def geometry(x, w):
    B, _, H, W = x.shape; dev = x.device; R = lambda lo, hi: lo + (hi - lo) * torch.rand(B, 1, 1, device=dev)
    on = lambda p: (torch.rand(B, 1, 1, device=dev) < p).float()
    X = torch.arange(W, device=dev).float()[None, None] + 0.5; Y = torch.arange(H, device=dev).float()[None, :, None] + 0.5
    wl = w.view(B, 1, 1).float(); u = (X / wl).clamp(0, 1) * 2 - 1; v = Y - H / 2           # u: -1..1 along the line
    lim = (wl * math.tan(math.radians(3.0)) / 2).clamp(max=3.5)                           # rotation: 3 degrees or 3.5 px at the ends
    dy = on(.5) * R(-1, 1) * lim * u + on(.3) * R(-2, 2) * (u * u - 1 / 3) + on(.3) * R(-1, 1) * torch.sin(math.pi * (R(1, 3) * u + R(0, 2)))
    dy = dy + R(-1, 1)                                                                     # rotation, curl, wave, shift
    # Shrink the line by the largest displacement, so that top and bottom marks are never moved out of the crop.
    persp = on(.3) * R(-.12, .12) * u; e = on(.35) * R(.4, 1.0)
    room = (dy.abs().amax(-1, keepdim=True) + e) / (H / 2)
    zy = (1 + room + on(.3) * R(0, .1)) * (1 + persp - persp.amin(-1, keepdim=True))
    dx = -on(.4) * R(-.3, .3) * v                                                          # slant
    dx = dx + on(.3) * noise1d(B, 12, W, dev)[:, None] * 2.0                               # uneven spacing
    # elastic
    f = F.interpolate(torch.rand(B, 2, 5, max(4, W // 8), device=dev) * 2 - 1, size=(H, W), mode="bicubic", align_corners=True)
    sx, sy = X + dx + e * f[:, 0], H / 2 + v * zy + dy + e * f[:, 1]
    return F.grid_sample(x, torch.stack([sx.expand(B, H, W) / W * 2 - 1, sy.expand(B, H, W) / H * 2 - 1], -1), mode="bilinear", padding_mode="zeros", align_corners=False)


def strong(x, w, clean=0.25):
    B, _, H, W = x.shape; dev = x.device; r = lambda: torch.rand(B, 1, 1, 1, device=dev)
    pick = lambda p, a, b: torch.where(r() < p, a, b)
    box = lambda z, k: F.avg_pool2d(F.pad(z, (k // 2,) * 4, mode="replicate"), k, 1)
    x0, y = x, geometry(x, w)
    dil = F.max_pool2d(y, 3, 1, 1); ero = -F.max_pool2d(-y, 3, 1, 1)                       # stroke weight, blended
    y = pick(.2, y + (dil - y) * .7 * r(), pick(.2, y + (ero - y) * .3 * r(), y))
    fade = F.interpolate(torch.rand(B, 1, 8, max(8, W // 4), device=dev), size=(H, W), mode="bilinear")   # broken strokes
    y = pick(.2, y * ((fade - .1 * r()) * 12).clamp(0, 1), y)
    ghost = box(box(y.flip(0).flip(3), 3), 3)                                             # bleed-through of another line
    y = pick(.15, torch.maximum(y, ghost * .35 * r()), y)
    Y = torch.arange(H, device=dev).view(1, 1, H, 1); X = torch.arange(W, device=dev).view(1, 1, 1, W)
    edge = pick(.5, (r() * 3).floor(), H - 1 - (r() * 3).floor()); y = pick(.08, torch.maximum(y, ((Y - edge).abs() < .6).float() * (.4 + .6 * r())), y)  # rules
    bl = torch.rand(B, 1, 1, 1, device=dev) * w.view(B, 1, 1, 1); hole = (X >= bl) & (X < bl + 1 + 1.5 * r())       # thin vertical dropout
    y = pick(.15, torch.where(hole, torch.zeros_like(y), y), y)
    s = 0.55 + 0.35 * torch.rand(1).item()                                                  # low resolution; one scale per batch
    lo = F.interpolate(F.interpolate(y, scale_factor=s, mode="area"), size=(H, W), mode="bilinear"); y = pick(.2, lo, y)
    y = pick(.25, box(y, 3), y)
    k = .4 + .6 * r(); y = y * k + .3 * r()                                                   # contrast, background
    a, b = .2 * r() - .1, .2 * r() - .1
    y = pick(.4, y + a * (X / W * 2 - 1) + b * (Y / H * 2 - 1), y)                         # uneven light
    sh = F.interpolate(torch.rand(B, 1, 2, 6, device=dev), size=(H, W), mode="bicubic"); y = pick(.2, y + .2 * r() * sh, y)   # stains and shadow
    y = y + torch.randn_like(y) * .14 * k * r()
    sp = torch.rand_like(y); y = pick(.1, torch.where(sp < .005, torch.zeros_like(y), torch.where(sp > .995, torch.ones_like(y), y)), y)   # speckle
    y = y.clamp(0, 1); y = pick(.3, jpeg(y, 25 + 60 * r()), y)
    y = y.clamp(0, 1); y = pick(.05, 1 - y, y)                                                               # light text on dark
    y = pick(.5, torch.where(X < w.view(B, 1, 1, 1), y, torch.zeros_like(y)), y)           # padding white or like the page
    return pick(clean, mild(x0), y)


def screen(x, w, least=0.25):
    """The line as a small picture on a web page, prepared as the parser does it: from 8 pixels high, pale, few gray levels or JPEG,
    then enlarged smoothly with its contrast stretched. `least`: smallest size;
    Indic letters need 12 pixels. The strength is drawn per line, the size per batch."""
    B, _, H, W = x.shape; dev = x.device; r = lambda: torch.rand(B, 1, 1, 1, device=dev)
    pick = lambda p, a, b: torch.where(r() < p, a, b)
    s = least + 0.25 * torch.rand(1).item(); h, l = max(8, round(H * s)), max(8, round(W * s))
    y = F.interpolate(x, size=(h, l), mode="bilinear" if torch.rand(1).item() < .3 else "bicubic", align_corners=False, antialias=True).clamp(0, 1)
    y = pick(.25, F.avg_pool2d(F.pad(y, (1,) * 4, mode="replicate"), 3, 1), y)
    y = (y * (.9 + .5 * r())).clamp(0, 1) * (.4 + .6 * r()) + pick(.3, .2 * r(), torch.zeros(B, 1, 1, 1, device=dev))       # pale ink, tinted paper
    n = 4 + (r() * 12).floor(); y = pick(.25, torch.round(y * n) / n, y)
    p = (-h) % 8; y = pick(.35, jpeg(F.pad(y, (0, 0, 0, p), mode="replicate").clamp(0, 1), 35 + 55 * r())[:, :, :h], y)
    y = pick(.15, y + torch.randn_like(y) * .03, y)
    y = F.interpolate(y, size=(H, W), mode="bicubic", align_corners=False)
    f = y.flatten(1); lo, hi = f.quantile(.3, 1).view(B, 1, 1, 1), f.quantile(.98, 1).view(B, 1, 1, 1)                      # paper and ink
    z = 1 - (1 - ((y - lo) / (hi - lo).clamp_min(.05)).clamp(0, 1)) ** (1.4 + .8 * r())
    return pick(.8, z, y).clamp(0, 1)
