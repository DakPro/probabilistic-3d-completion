"""Editing utilities and constrained sampling (DoSs Sec. editing; std-diffusion PLAN 8). Demos only.

Param-space edits (return new dicts, then re-encode with the codec, which re-sorts the slots):
    delete, scale, move, rerotate, reshape, set_taper, set_bend
Token-space projections Pi_Omega, applied after every reverse step through GaussianDiffusion.p_sample_loop(project=):
    ChannelProjector (RePaint-style: replace chosen (slot, channel) entries by the forward-noised target value),
    cylinder_legs, planks, rigid_parts (tau = b = 0 on chosen slots), keep_slots (inpaint the remaining slots).
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from . import geometry as G
from .diffusion import GaussianDiffusion
from .tokens import TokenCodec


# ============================================================================ param-space edits
def _mask(p, slots):
    return G._slot_mask(slots, p["scale"])


def delete(p: dict, slots) -> dict:
    q = G.clone(G.outdict(p))
    m = _mask(q, slots)
    q["exist"] = torch.where(m[..., None], torch.zeros_like(q["exist"]), q["exist"])
    return q


def scale(p: dict, slots, lam) -> dict:
    q = G.clone(G.outdict(p))
    m = _mask(q, slots)[..., None]
    lam = torch.as_tensor(lam, dtype=q["scale"].dtype).expand(3)
    q["scale"] = torch.where(m, q["scale"] * lam, q["scale"])
    return q


def move(p: dict, slots, dt) -> dict:
    q = G.clone(G.outdict(p))
    m = _mask(q, slots)[..., None]
    q["trans"] = torch.where(m, q["trans"] + torch.as_tensor(dt, dtype=q["trans"].dtype), q["trans"])
    return q


def rerotate(p: dict, slots, R) -> dict:
    """Left-multiply the slots' rotations by R (3,3) (rotation about each primitive's own centre)."""
    q = G.clone(G.outdict(p))
    m = _mask(q, slots)[..., None, None]
    R = torch.as_tensor(R, dtype=q["rotate"].dtype)
    q["rotate"] = torch.where(m, R @ q["rotate"], q["rotate"])
    return q


def reshape(p: dict, slots, eps) -> dict:
    q = G.clone(G.outdict(p))
    m = _mask(q, slots)[..., None]
    q["shape"] = torch.where(m, torch.as_tensor(eps, dtype=q["shape"].dtype).expand(2), q["shape"])
    return q


def set_taper(p: dict, slots, tau) -> dict:
    q = G.clone(G.outdict(p))
    m = _mask(q, slots)[..., None]
    q["tapering"] = torch.where(m, torch.as_tensor(tau, dtype=q["tapering"].dtype).expand(2), q["tapering"])
    return q


def set_bend(p: dict, slots, k: float, alpha: float = 0.0, axis: str = "y") -> dict:
    """Set the bend about ``axis`` (x|y|z) to curvature k and direction alpha; clamped to SuperFlex's bound."""
    q = G.clone(G.outdict(p))
    j = {"z": 0, "x": 1, "y": 2}[axis]
    m = _mask(q, slots)
    kk, aa = q["bending_k"].clone(), q["bending_a"].clone()
    kk[..., j] = torch.where(m, torch.full_like(kk[..., j], float(k)), kk[..., j])
    aa[..., j] = torch.where(m, torch.full_like(aa[..., j], float(alpha)), aa[..., j])
    cap = G.K_FRAC / G.bend_min_radius(q["scale"], q["tapering"])
    q["bending_k"], q["bending_a"] = torch.minimum(kk, cap), aa
    return q


# ============================================================================ token-space projections
class ChannelProjector:
    """Pi_Omega for p_sample_loop: entries ``mask`` (K,D) or (B,K,D) bool of x_t are replaced by
    sqrt(abar_t) v + sqrt(1-abar_t) xi (RePaint); at the final step (t=-1) by v itself."""

    def __init__(self, diffusion: GaussianDiffusion, mask: torch.Tensor, value: torch.Tensor, generator=None):
        self.diff, self.mask, self.value, self.g = diffusion, mask.bool(), value.float(), generator

    def __call__(self, x: torch.Tensor, t: int) -> torch.Tensor:
        v = self.value.to(x).expand_as(x)
        m = self.mask.to(x.device).expand_as(x)
        if t < 0:
            target = v
        else:
            ab = self.diff.sch.abar[t].to(x)
            xi = torch.randn(x.shape, generator=self.g, device="cpu" if self.g is None else self.g.device).to(x)
            target = ab.sqrt() * v + (1 - ab).sqrt() * xi
        return torch.where(m, target, x)


def _norm(codec: TokenCodec, ch: int, raw_value: float) -> float:
    return (raw_value - float(codec.mean[ch])) / float(codec.std[ch]) if ch < codec.n_geo else raw_value


def channel_constraint(codec: TokenCodec, slots: Sequence[int], values: dict):
    """values: {channel_index: raw value} -> (mask (K,D), value (K,D)) in normalised token space."""
    m = torch.zeros(codec.K_max, codec.dim, dtype=torch.bool)
    v = torch.zeros(codec.K_max, codec.dim)
    for s in slots:
        for ch, raw in values.items():
            m[s, ch] = True
            v[s, ch] = _norm(codec, ch, raw)
    return m, v


def rigid_parts(codec: TokenCodec, slots):
    """Force tau = b = 0 on the chosen slots (flex-only constraint)."""
    sl = list(range(codec.slices["tau"].start, codec.slices["tau"].stop))
    sl += list(range(codec.slices["b"].start, codec.slices["b"].stop)) if codec.bend_enc != "raw" else \
        [codec.slices["b"].start + 2 * j for j in range(3)]
    return channel_constraint(codec, slots, {c: 0.0 for c in sl})


def cylinder_legs(codec: TokenCodec, slots, r0: float = 0.02, eps=(0.1, 1.0)):
    """a1 = a2 = r0, eps = (~0.1, 1): circular cross-section, flat ends."""
    a, e = codec.slices["a"].start, codec.slices["eps"].start
    return channel_constraint(codec, slots, {a: r0, a + 1: r0, e: eps[0], e + 1: eps[1]})


def planks(codec: TokenCodec, slots, eps=(0.1, 0.1)):
    """Box-like slots: eps = (0.1, 0.1)."""
    e = codec.slices["eps"].start
    return channel_constraint(codec, slots, {e: eps[0], e + 1: eps[1]})


def keep_slots(codec: TokenCodec, tokens: torch.Tensor, slots):
    """Inpainting constraint: keep the given slots of ``tokens`` (K,D) exactly (all channels)."""
    m = torch.zeros(codec.K_max, codec.dim, dtype=torch.bool)
    m[list(slots)] = True
    return m, tokens.float()


def combine(*constraints):
    m = torch.zeros_like(constraints[0][0])
    v = torch.zeros_like(constraints[0][1])
    for mi, vi in constraints:
        v = torch.where(mi, vi, v)
        m = m | mi
    return m, v


@torch.no_grad()
def constrained_sample(net, diffusion: GaussianDiffusion, codec: TokenCodec, constraints, n: int = 8,
                       steps: int = 100, seed: int = 0, device=None) -> dict:
    """Unconditional sampling with Pi_Omega after every step. ``constraints`` = (mask, value) from the helpers
    above (combine several with ``combine``). Returns the decoded param dict."""
    g = torch.Generator().manual_seed(seed)
    m, v = constraints
    proj = ChannelProjector(diffusion, m, v, generator=torch.Generator().manual_seed(seed + 1))
    tok = diffusion.p_sample_loop(net, n, steps=steps, project=proj, generator=g, K=codec.K_max, D=codec.dim,
                                  device=device)
    return codec.decode(tok.double().cpu())


def reencode(p: dict, codec: TokenCodec) -> torch.Tensor:
    """Edited params -> tokens (re-sorted by the codec's order key)."""
    return codec.encode(G.to_torch(G.outdict(p), torch.float64)).float()


@torch.no_grad()
def edit_figure(ckpt_path, png, seed: int = 0):
    """One editing figure (M7): a sample | delete smallest part | scale largest | taper + bend the backrest-sized
    slot | constrained resample with rigid parts on all slots (same seed)."""
    from . import viz
    from .train import load
    net, diff, codec, cfg = load(ckpt_path, "cpu")
    g = torch.Generator().manual_seed(seed)
    tok = diff.p_sample_loop(net, 1, steps=int(cfg["diffusion"].get("steps", 100)), generator=g, K=codec.K_max,
                             D=codec.dim, device="cpu")
    p = codec.decode(tok.double())
    act = G.active_mask(p)[0]
    idx = torch.nonzero(act).flatten().tolist()
    vol = G.params_flex_volume(p)[0]
    big, small = max(idx, key=lambda i: vol[i]), min(idx, key=lambda i: vol[i])
    edits = [("sample", p), ("delete smallest", delete(p, [small])), ("scale largest x1.3", scale(p, [big], 1.3)),
             ("taper+bend largest", set_bend(set_taper(p, [big], (0.5, 0.5)), [big], 3.0, 0.0, "y"))]
    rig = constrained_sample(net, diff, codec, rigid_parts(codec, range(codec.K_max)), n=1, seed=seed)
    edits.append(("rigid-parts resample", rig))
    allp = G.cat([G.to_torch(G.outdict(e[1]), torch.float64) for e in edits])
    return viz.render_params(allp, png, cols=len(edits), titles=[e[0] for e in edits])
