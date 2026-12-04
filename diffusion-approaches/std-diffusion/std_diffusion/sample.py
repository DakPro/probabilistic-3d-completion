"""Editing utilities and constrained sampling (paper §5 "editing"; PLAN §8). Demos only.

Edits act on decoded params (B, K, ...) and return new params; `reencode` maps them back to a valid token tensor
(re-sorted by the codec's order). Deletion in token space is e <- tau_e - delta (`delete_tokens`).
`constrained_sample` applies a projection Pi_Omega after every reverse step: the constrained channels of the
constrained slots are replaced by their target values, noised to the current level (RePaint-style
replacement; exact at t = -1).
"""
from __future__ import annotations

import torch

from . import geometry as G


def _clone(p):
    return {k: v.clone() for k, v in p.items() if torch.is_tensor(v)}


def _sl(slots):
    return torch.as_tensor(slots, dtype=torch.long)


def delete(p, b, slots):
    q = _clone(p)
    q["exist"][b, _sl(slots)] = 0.0
    return q


def scale(p, b, slots, lam):
    q = _clone(p)
    q["scale"][b, _sl(slots)] = q["scale"][b, _sl(slots)] * torch.as_tensor(lam, dtype=q["scale"].dtype)
    return q


def move(p, b, slots, dt):
    q = _clone(p)
    q["trans"][b, _sl(slots)] = q["trans"][b, _sl(slots)] + torch.as_tensor(dt, dtype=q["trans"].dtype)
    return q


def rotate(p, b, slots, R_delta):
    """Re-rotate primitives about their own centres: R <- R_delta R."""
    q = _clone(p)
    q["rotate"][b, _sl(slots)] = torch.as_tensor(R_delta, dtype=q["rotate"].dtype) @ q["rotate"][b, _sl(slots)]
    return q


def reshape(p, b, slots, eps):
    q = _clone(p)
    q["shape"][b, _sl(slots)] = torch.as_tensor(eps, dtype=q["shape"].dtype).clamp(G.EPS_MIN, G.EPS_MAX)
    return q


def reencode(p, codec):
    return codec.encode(p)


def delete_tokens(tokens, codec, b, slots, delta=0.5):
    x = tokens.clone()
    x[b, _sl(slots), codec.slices["e"]] = codec.tau_e - delta
    return x


def rot_y(angle):
    c, s = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ----------------------------------------------------------------------------- constraints
def constraint_targets(codec, K, constraints):
    """-> (target (K, D) normalised token values, mask (K, D) bool) for a list of constraints:
      {"type": "cylinder", "slots": [...], "r0": 0.02, "e1": 0.1}  a1 = a2 = r0, eps = (e1, 1) (round section, flat caps)
      {"type": "plank", "slots": [...], "thickness": 0.02, "axis": 2} eps = (0.1, 0.1), a_axis = thickness
      {"type": "exist", "slots": [...]}                             slot must exist
    Every constrained slot is also forced to exist."""
    D = codec.token_dim
    raw = torch.zeros(K, D, dtype=torch.float64)
    mask = torch.zeros(K, D, dtype=torch.bool)
    s = codec.slices
    a0, e0 = s["a"].start, s["eps"].start
    for c in constraints:
        for k in c["slots"]:
            if c["type"] == "cylinder":
                r0 = float(c.get("r0", 0.02))
                raw[k, a0], raw[k, a0 + 1] = r0, r0
                raw[k, e0], raw[k, e0 + 1] = float(c.get("e1", 0.1)), 1.0
                mask[k, [a0, a0 + 1, e0, e0 + 1]] = True
            elif c["type"] == "plank":
                ax = int(c.get("axis", 2))
                raw[k, a0 + ax] = float(c.get("thickness", 0.02))
                raw[k, e0], raw[k, e0 + 1] = 0.1, 0.1
                mask[k, [a0 + ax, e0, e0 + 1]] = True
            elif c["type"] != "exist":
                raise ValueError(c["type"])
            if codec.existence:
                raw[k, s["e"]] = codec.exist_values[1]
                mask[k, s["e"].start] = True
    tgt = raw.clone()
    if codec.normalize:
        g = codec.geo_dim
        tgt[:, :g] = (raw[:, :g] - codec.mean) / codec.std
    return tgt.float(), mask


def replacement_projection(diffusion, target, mask, generator=None):
    """Pi_Omega(x, t): x[mask] <- sqrt(abar_t) target + sqrt(1 - abar_t) xi  (target itself at t = -1)."""
    def project(x, t):
        ab = float(diffusion.abar_at(t))
        tg = target.to(x)[None].expand_as(x)
        if ab < 1.0:
            nz = torch.randn(x.shape, generator=generator).to(x) if generator is not None else torch.randn_like(x)
            tg = ab ** 0.5 * tg + (1 - ab) ** 0.5 * nz
        m = mask.to(x.device)[None].expand_as(x)
        return torch.where(m, tg, x)
    return project


@torch.no_grad()
def constrained_sample(model, n, constraints, seed=0, steps=None):
    """model: (net, diffusion, codec, cfg) from train.load, or a checkpoint path."""
    from .train import load, sample_tokens
    net, diffusion, codec, cfg = load(model) if not isinstance(model, tuple) else model
    tgt, mask = constraint_targets(codec, codec.K_max, constraints)
    g = torch.Generator().manual_seed(seed + 1)
    proj = replacement_projection(diffusion, tgt, mask, g)
    steps = steps or int(cfg.diffusion.get("sample_steps", 100))
    tok = sample_tokens(net, diffusion, codec, n, steps, seed, project=proj)
    return codec.decode(tok), tok


@torch.no_grad()
def harmonize(model, params, keep_slots=None, t_start=300, seed=0, steps=None):
    """SDEdit-style clean-up after an edit: encode the edited params, noise to t_start and denoise, holding the
    edited (keep) slots fixed with the replacement projection. Slot ids refer to the RE-SORTED order."""
    from .train import load
    net, diffusion, codec, cfg = load(model) if not isinstance(model, tuple) else model
    z0 = codec.encode(params)
    steps = steps or int(cfg.diffusion.get("sample_steps", 100))
    g = torch.Generator().manual_seed(seed)
    xt = diffusion.q_sample(z0, torch.full((z0.shape[0],), t_start), torch.randn(z0.shape, generator=g))
    proj = None
    if keep_slots:
        mask = torch.zeros(codec.K_max, codec.token_dim, dtype=torch.bool)
        mask[_sl(keep_slots)] = True
        proj_one = replacement_projection(diffusion, z0[0], mask, g)
        proj = proj_one if z0.shape[0] == 1 else None
    dev = next(net.parameters()).device
    x = diffusion.p_sample_loop(net, z0.shape[0], steps=steps, x_T=xt.to(dev), t_start=t_start, generator=g,
                                project=proj, shape=(codec.K_max, codec.token_dim))
    return codec.decode(x.cpu())


def editing_figure(model, png, seed=0, constraints=None):
    """One figure: a sample, four direct edits (delete / scale / move / reshape, re-encoded), and constrained
    samples (cylinder legs). Demo only."""
    import matplotlib.pyplot as plt
    from .train import load
    from .viz import draw_assembly
    m = load(model) if not isinstance(model, tuple) else model
    net, diffusion, codec, cfg = m
    from .train import sample_tokens
    p = codec.decode(sample_tokens(net, diffusion, codec, 1, int(cfg.diffusion.get("sample_steps", 100)), seed))
    p = codec.decode(codec.encode(p))          # generated slots need not be exactly sorted; re-sort first
    nv = int(p["exist"][0].sum())
    edits = [("sample", p),
             ("delete smallest", codec.decode(codec.encode(delete(p, 0, [nv - 1])))),
             ("scale largest x1.3", codec.decode(codec.encode(scale(p, 0, [0], [1.3, 1.3, 1.3])))),
             ("move slot 1 +0.1y", codec.decode(codec.encode(move(p, 0, [1], [0.0, 0.1, 0.0])))),
             ("slot 0 -> box eps", codec.decode(codec.encode(reshape(p, 0, [0], [0.1, 0.1]))))]
    constraints = constraints or [{"type": "cylinder", "slots": list(range(max(1, nv - 4), nv)), "r0": 0.025}]
    pc, _ = constrained_sample(m, 3, constraints, seed=seed)
    fig = plt.figure(figsize=(2.6 * 4, 2.6 * 2))
    for i, (title, q) in enumerate(edits):
        ax = fig.add_subplot(2, 4, i + 1, projection="3d")
        draw_assembly(ax, q, 0, title=title)
    for j in range(3):
        ax = fig.add_subplot(2, 4, 6 + j, projection="3d")
        draw_assembly(ax, pc, j, title=f"constrained {j}" if j else "cylinder legs (Pi_Omega)")
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return png
