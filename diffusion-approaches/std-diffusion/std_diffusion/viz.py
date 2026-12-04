"""Figures in the team style: rendered with model-evaluation-standard/render_3d_gallery.py
(build_superquadric_mesh, render_shaded_mesh, setup_3d_ax). Its camera box is centred on the origin."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

from . import EVAL_DIR, import_superflex


def _gallery():
    import_superflex()
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    import matplotlib
    matplotlib.use("Agg")
    import render_3d_gallery as RG
    return RG


def _palette(n):
    import matplotlib
    cols = matplotlib.colormaps["tab20"](np.linspace(0, 1, 20))[:, :3]
    return cols[np.arange(n) % 20]


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _lim(*arrays, base: float = 0.42):
    """setup_3d_ax half-width: the viewer's default, grown only if something in the (..., 3) arrays sticks out."""
    ext = [float(np.abs(a).max()) for a in arrays if np.size(a)]
    return max([base] + [1.03 * e for e in ext])


def draw_assembly(ax, params: dict, i: int, title=None, lim=None, n_u=32, n_v=33):
    RG = _gallery()
    sub = {k: v[i:i + 1].float().cpu() for k, v in params.items() if torch.is_tensor(v)}
    quads, normals, centers, ids = RG.build_superquadric_mesh(sub, 0, n_u=n_u, n_v=n_v)
    RG.setup_3d_ax(ax, title, lim=_lim(quads) if lim is None else lim)
    RG.render_shaded_mesh(ax, quads, normals, _palette(int(ids.max()) + 1)[ids])


def draw_points(ax, pts, title=None, lim=None, labels=None, s=1.0):
    RG = _gallery()
    pts = _np(pts)
    RG.setup_3d_ax(ax, title, lim=_lim(pts) if lim is None else lim)
    col = _palette(int(_np(labels).max()) + 1)[_np(labels)] if labels is not None else "#3b6ea8"
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=s, c=col, depthshade=False, linewidths=0)


def plot_assemblies(params: dict, png, ncols=4, titles=None, title=None, idx=None, cell=2.6):
    import matplotlib.pyplot as plt
    n = params["scale"].shape[0] if idx is None else len(idx)
    idx = list(range(n)) if idx is None else list(idx)
    nrows = int(math.ceil(n / ncols))
    fig = plt.figure(figsize=(cell * ncols, cell * nrows))
    for j, i in enumerate(idx):
        ax = fig.add_subplot(nrows, ncols, j + 1, projection="3d")
        nv = int((params["exist"][i].reshape(-1) > 0.5).sum())
        draw_assembly(ax, params, i, title=(titles[j] if titles else f"{nv} prims"))
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return png


def plot_points(points, png, ncols=4, titles=None, title=None, labels=None, cell=2.6):
    import matplotlib.pyplot as plt
    n = len(points)
    nrows = int(math.ceil(n / ncols))
    fig = plt.figure(figsize=(cell * ncols, cell * nrows))
    for i in range(n):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        draw_points(ax, points[i], title=titles[i] if titles else None,
                    labels=None if labels is None else labels[i])
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return png


def decode_check_figure(params: dict, png, idx=(0, 1, 2), per_prim=1000, n_points=2048):
    """Visual check of the paper decoding (PLAN M1/M5): per row, the rendered assembly, the raw per-primitive
    surface samples (no filter), the samples surviving the overlap filter, and the FPS-2048 cloud."""
    import matplotlib.pyplot as plt
    from . import geometry as G
    idx = list(idx)
    sub = {k: v[idx] for k, v in params.items() if torch.is_tensor(v)}
    P = G.surface_points(sub, per_prim)
    valid = G.valid_mask(sub)
    pts_f, lab_f = G.decode_points(sub, n_points=n_points, per_prim=per_prim, return_labels=True)
    fig = plt.figure(figsize=(13, 3.2 * len(idx)))
    for r in range(len(idx)):
        raw = P[r][valid[r]].reshape(-1, 3)
        rl = torch.arange(P.shape[1])[:, None].expand(-1, P.shape[2])[valid[r]].reshape(-1)
        F = G.inside_outside(raw[None], {k: v[r:r + 1] for k, v in sub.items()})[0]   # (K, M)
        own = rl[None] == torch.arange(F.shape[0])[:, None]
        F = torch.where(valid[r][:, None] & ~own, F, torch.full_like(F, float("inf")))
        keep = (F >= 1).all(0)
        l = _lim(raw.numpy())                       # one camera box per row
        ax = fig.add_subplot(len(idx), 4, 4 * r + 1, projection="3d")
        draw_assembly(ax, sub, r, title="assembly", lim=l)
        ax = fig.add_subplot(len(idx), 4, 4 * r + 2, projection="3d")
        draw_points(ax, raw, title=f"all samples ({raw.shape[0]})", lim=l, labels=rl, s=0.3)
        ax = fig.add_subplot(len(idx), 4, 4 * r + 3, projection="3d")
        draw_points(ax, raw[~keep], title=f"removed by filter ({int((~keep).sum())})", lim=l,
                    labels=rl[~keep] if (~keep).any() else None, s=0.6)
        ax = fig.add_subplot(len(idx), 4, 4 * r + 4, projection="3d")
        draw_points(ax, pts_f[r], title=f"decode_points FPS {n_points}", lim=l, labels=lab_f[r], s=0.8)
    fig.tight_layout()
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=100)
    plt.close(fig)
    return png


def gallery(ckpt, n=16, png=None, seed=0):
    from .train import sample
    p = sample(ckpt, n, seed)
    png = png or Path(ckpt).parent / "gallery.png"
    return plot_assemblies(p, png, ncols=int(math.ceil(math.sqrt(n))), title=f"{n} unconditional samples")
