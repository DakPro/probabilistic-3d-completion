"""Figures in the team style: meshes via model-evaluation-standard/render_3d_gallery.py (build_superquadric_mesh,
render_shaded_mesh, setup_3d_ax), point clouds as scatter on the same axes. The viewer's axes are centred on the
origin; a ``view`` is just the half-width, ``{"lim": ...}``."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import eval_modules
from . import geometry as G

_PALETTE = np.array([[0.90, 0.33, 0.27], [0.27, 0.55, 0.85], [0.35, 0.72, 0.42], [0.95, 0.70, 0.25],
                     [0.60, 0.45, 0.80], [0.30, 0.75, 0.78], [0.88, 0.50, 0.70], [0.60, 0.60, 0.60],
                     [0.70, 0.55, 0.35], [0.45, 0.80, 0.25], [0.95, 0.45, 0.15], [0.25, 0.35, 0.65],
                     [0.80, 0.80, 0.30], [0.55, 0.25, 0.45], [0.20, 0.60, 0.50], [0.85, 0.65, 0.55]], np.float32)


def _rgd():
    return eval_modules()["render_3d_gallery"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _outd(p: dict, i: int) -> dict:
    q = G.outdict(G.to_torch(p, torch.float32))
    return {k: v[i:i + 1] for k, v in q.items()}


def _fit_view(pts) -> dict:
    """Half-width that holds pts (..., 3) around the origin, with the margin of the viewer's ``--lim auto``."""
    return {"lim": float(np.abs(np.asarray(pts)).max()) * 1.08}


def draw_params(ax, p: dict, i: int = 0, title=None, view=None):
    """Shaded mesh of object i (active primitives only), coloured per slot."""
    R = _rgd()
    od = _outd(p, i)
    quads, normals, centers, ids = R.build_superquadric_mesh(od, 0, n_u=32, n_v=33)
    view = view or _fit_view(quads)
    R.setup_3d_ax(ax, title, lim=view["lim"])
    R.render_shaded_mesh(ax, quads, normals, _PALETTE[ids % len(_PALETTE)])
    return view


def draw_points(ax, pts, labels=None, title=None, view=None, s=0.6):
    R = _rgd()
    pts = np.asarray(pts.cpu() if torch.is_tensor(pts) else pts)
    view = view or _fit_view(pts)
    R.setup_3d_ax(ax, title, lim=view["lim"])
    col = _PALETTE[np.asarray(labels) % len(_PALETTE)] if labels is not None else "0.25"
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=s, c=col, depthshade=False, linewidths=0)
    return view


def render_params(p: dict, png, n=None, cols: int = 4, titles=None, dpi: int = 110):
    plt = _plt()
    B = p["scale"].shape[0]
    n = min(B, n or B)
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(2.6 * cols, 2.7 * rows), dpi=dpi)
    for i in range(n):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        k = int(G.active_mask(p)[i].sum())
        draw_params(ax, p, i, titles[i] if titles else f"#{i} ({k} prims)")
    fig.tight_layout()
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    plt.close(fig)
    return str(png)


def render_points(pts, png, labels=None, cols: int = 4, titles=None, dpi: int = 110):
    plt = _plt()
    n = pts.shape[0]
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(2.6 * cols, 2.7 * rows), dpi=dpi)
    for i in range(n):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        draw_points(ax, pts[i], None if labels is None else labels[i], titles[i] if titles else None)
    fig.tight_layout()
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    plt.close(fig)
    return str(png)


@torch.no_grad()
def render_decode_check(p: dict, png, idx=(0, 1, 2), n_points: int = 2048, per_prim: int = 1000, dpi: int = 120):
    """Visual check of decode_points: rows = objects; columns = mesh | raw equal-distance samples (all slots) |
    after the sdf overlap filter (kept points) | removed points | FPS 2048 (coloured by slot)."""
    plt = _plt()
    q = G.sanitize(G.to_torch(G.index(p, list(idx)), torch.float64))
    pts = G.sample_surface(q, per_prim)
    keep = G.overlap_keep(pts, q)
    act = G.active_mask(q)
    out, lab = G.decode_points(q, n_points, per_prim, return_labels=True)
    n = len(idx)
    fig = plt.figure(figsize=(2.8 * 5, 2.9 * n), dpi=dpi)
    for r in range(n):
        P = q["scale"].shape[1]
        allp = pts[r][act[r]].reshape(-1, 3)
        alll = torch.arange(P)[:, None].expand(P, per_prim)[act[r]].reshape(-1)
        kp = pts[r][keep[r]]
        kl = torch.arange(P)[:, None].expand(P, per_prim)[keep[r]]
        rm = pts[r][act[r][:, None] & ~keep[r]]
        v = draw_params(fig.add_subplot(n, 5, 5 * r + 1, projection="3d"), q, r, "mesh" if r == 0 else None)
        draw_points(fig.add_subplot(n, 5, 5 * r + 2, projection="3d"), allp, alll.numpy(),
                    f"samples ({allp.shape[0]})", v, s=0.3)
        draw_points(fig.add_subplot(n, 5, 5 * r + 3, projection="3d"), kp, kl.numpy(),
                    f"kept ({kp.shape[0]})", v, s=0.3)
        draw_points(fig.add_subplot(n, 5, 5 * r + 4, projection="3d"), rm if len(rm) else allp[:1], None,
                    f"removed ({rm.shape[0]})", v, s=0.3)
        draw_points(fig.add_subplot(n, 5, 5 * r + 5, projection="3d"), out[r], lab[r].numpy(),
                    f"FPS {n_points}", v, s=0.8)
    fig.tight_layout()
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    plt.close(fig)
    return str(png)
