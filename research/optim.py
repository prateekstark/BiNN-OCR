import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def orth(g):
    """Newton-Schulz orthogonalization, as in Muon."""
    X = g.flatten(1); t = X.shape[0] > X.shape[1]
    X = X.T if t else X; X = X / (X.norm() + 1e-7)
    for _ in range(5): Y = X @ X.T; X = 3.4445 * X - 4.7750 * Y @ X + 2.0315 * Y @ (Y @ X)
    return (X.T if t else X).reshape(g.shape) * max(1, X.shape[1] / X.shape[0]) ** 0.5


class Latent(torch.optim.Optimizer):
    """Updates for latent 1-bit weights (clipped to [-1, 1]); kinds share one interface."""
    def __init__(s, ps, kind, lr): super().__init__(ps, dict(lr=lr)); s.kind = kind
    @torch.no_grad()
    def step(s):
        for gr in s.param_groups:
            lr = gr["lr"]
            for p in gr["params"]:
                if p.grad is None: continue
                g, st = p.grad, s.state[p]
                if not st: st["t"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                st["t"] += 1; t, m, v, k = st["t"], st["m"], st["v"], s.kind
                if k in ("adam", "adamw"):
                    m.lerp_(g, 0.1); v.lerp_(g * g, 0.001)
                    if k == "adamw": p.mul_(1 - 0.05 * lr)
                    p.sub_(lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8))
                elif k == "sgd": m.mul_(0.9).add_(g); p.sub_(lr * 100 * m)
                elif k == "lion": m.lerp_(g, 0.01); p.sub_(lr * 0.3 * (0.9 * m + 0.1 * g).sign())
                elif k == "muon": m.mul_(0.95).add_(g); p.sub_(lr * 2 * orth(m))
                elif k in ("bop", "bop2"):  # direct flips; lr scales the averaging rate
                    if t == 1: p.copy_(torch.where(p >= 0, 1., -1.))
                    r = min(lr * 0.1, 0.1); m.lerp_(g, r); score = m
                    if k == "bop2": v.lerp_(g * g, 0.001); score = m / ((v / (1 - 0.999 ** t)).sqrt() + 1e-10)
                    th = 0.05 if k == "bop2" else 0.05 * g.abs().mean()
                    p.copy_(torch.where((score.abs() > th) & (score.sign() == p.sign()), -p, p))
                if k not in ("bop", "bop2"): p.clamp_(-1, 1)


def make(model, kind, lr, lrL):
    """Returns (list of optimizers, sample hook, w type is set by caller). lr: real params, lrL: latent."""
    if kind == "bayes":
        from bitorch_backend import BayesBiNN2
        o = BayesBiNN2.from_model(model, lr=lr, lr_binary=lrL * 8, lam_max=8.0); return [o], None
    if kind == "ivon":
        # vadam, small uniform noise: the best setting in runs_overnight/ivon_sweep
        sys.path.insert(0, os.path.expanduser("~/Projects/bayesbinn2.0"))
        from bayesbinn2.ivon import IVONSign
        o = IVONSign.from_model(model, lr=lr, lr_latent=lrL, estimator="vadam", hess_init=1e-8, latent_weight_decay=1e-6, ess=1e11)
        return [o], o
    if kind == "bitorch_bop":
        from bitorch_backend import Bop as BiTorchBop
        lat = [p for p in model.parameters() if getattr(p, "_ste", False)]
        ids = set(map(id, lat)); real = [p for p in model.parameters() if id(p) not in ids]
        opts = [torch.optim.AdamW([dict(params=[p for p in real if p.dim() > 1], weight_decay=1e-2), dict(params=[p for p in real if p.dim() <= 1], weight_decay=0)], lr=lr)]
        if lat: opts.append(BiTorchBop(lat, gamma=min(lrL * 0.1, 0.1), threshold=1e-4))
        return opts, None
    lat = [p for p in model.parameters() if getattr(p, "_ste", False)]
    ids = set(map(id, lat)); real = [p for p in model.parameters() if id(p) not in ids]
    opts = [torch.optim.AdamW([dict(params=[p for p in real if p.dim() > 1], weight_decay=1e-2), dict(params=[p for p in real if p.dim() <= 1], weight_decay=0)], lr=lr)]
    if lat: opts.append(Latent(lat, kind, lrL))
    return opts, None
