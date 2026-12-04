"""Overlay view: input | all K completions on one axes | medoid | ground-truth surface.

Meshes and camera are the team renderer's (model-evaluation-standard/render_3d_gallery.py: build_superquadric_mesh,
setup_3d_ax); the medoid mesh and the surface scatter are flex_diffusion.viz's. The panel helpers each draw into an
existing 3-D axes and take the half-width ``lim`` (the axes are centred on the origin), so other scripts can build
their own layouts. pyplot is not used, so importing this does not change the matplotlib backend."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from flex_diffusion import eval_modules
from flex_diffusion import viz as FV

from .data import get_object, load_cache

INPUT_COLOR = "#235789"          # the team viewer's partial-input colour
OVERLAY_COLOR = None             # None: one colour per corresponding part; a colour string: everything in it
OVERLAY_ALPHA = 0.1


def _viewer():
    return eval_modules()["render_3d_gallery"]


def _cpu(p: dict) -> dict:
    return {k: v.detach().cpu().float().contiguous() for k, v in p.items() if torch.is_tensor(v)}


def _np(pts) -> np.ndarray:
    return np.asarray(pts.detach().cpu() if torch.is_tensor(pts) else pts, dtype=np.float32).reshape(-1, 3)


def overlay_quads(completions: dict, n_u: int = 32, n_v: int = 33) -> np.ndarray:
    """All faces (M,4,3) of all active primitives of all K completions."""
    R, p = _viewer(), _cpu(completions)
    return np.concatenate([R.build_superquadric_mesh(p, k, n_u=n_u, n_v=n_v)[0] for k in range(p["scale"].shape[0])])


def axis_limit(*items, margin: float = 1.08) -> float:
    """Half-width that holds every item: point arrays / tensors (..., 3), or param dicts (their mesh)."""
    ext = [np.abs(overlay_quads(x) if isinstance(x, dict) else _np(x)).max() for x in items if x is not None]
    return float(max(ext)) * margin


def row_limit(x_in, surface, completions: dict, max_grow: float = 1.4) -> float:
    """Half-width for one object: holds input, GT surface and completions, but a stray completion can widen it by at
    most ``max_grow`` over what input + GT need (beyond that it is cut off at the panel edge instead of shrinking all)."""
    base = axis_limit(x_in, surface)
    return min(max(base, axis_limit(completions)), max_grow * base)


# ----------------------------------------------------------------------------- correspondence between completions
MATCH_DIST = 0.08                # primitives further apart than this (surface Chamfer, scene units) are not matched


def match_primitives(completions: dict, max_dist: float = MATCH_DIST, n_u: int = 32, n_v: int = 33,
                     n_pts: int = 200):
    """Which primitives of the K completions are the same part. Slot numbers cannot be used (slots are ordered by
    volume), so primitives are matched by surface: one-to-one per completion (Hungarian) against the parts found so
    far, on the symmetric Chamfer distance of their surface points; no match within ``max_dist`` -> a new part.
    Returns (meshes, groups): per completion k the team renderer's (quads, normals, centres, slot ids), and
    {slot: part number}. Anchored primitives are identical across completions, so they always share a part."""
    from scipy.optimize import linear_sum_assignment
    R, p = _viewer(), _cpu(completions)
    meshes = [R.build_superquadric_mesh(p, k, n_u=n_u, n_v=n_v) for k in range(p["scale"].shape[0])]
    pts = []
    for _, _, centres, ids in meshes:
        d = {}
        for m in np.unique(ids):
            c = centres[ids == m]
            d[int(m)] = torch.from_numpy(c[np.linspace(0, len(c) - 1, n_pts).astype(int)]).float()
        pts.append(d)
    reps, groups = [], [{} for _ in meshes]
    for k in sorted(range(len(meshes)), key=lambda k: (-len(pts[k]), k)):       # richest completion first
        slots = list(pts[k])
        cost = np.zeros((len(slots), len(reps)))
        for i, m in enumerate(slots):
            for j, rep in enumerate(reps):
                d = torch.cdist(pts[k][m], rep)
                cost[i, j] = 0.5 * float(d.min(0).values.mean() + d.min(1).values.mean())
        if reps:
            allowed = np.where(cost <= max_dist, cost - 1e3, 0.0)               # as many matches as possible first
            for i, j in zip(*linear_sum_assignment(allowed)):
                if cost[i, j] <= max_dist:
                    groups[k][slots[i]] = int(j)
        for m in slots:
            if m not in groups[k]:
                groups[k][m] = len(reps)
                reps.append(pts[k][m])
    return meshes, groups


def part_colors(ids: np.ndarray, group: dict) -> np.ndarray:
    """(faces, 3) RGB of one completion's faces by part number (tab20, repeating after 20 parts)."""
    cmap = colormaps["tab20"]
    return np.array([cmap(group[int(m)] % 20)[:3] for m in ids], dtype=np.float32).reshape(-1, 3)


# ----------------------------------------------------------------------------- panels
def draw_input_panel(ax, x_in, lim: float, title: str | None = None):
    x = _np(x_in)
    _viewer().setup_3d_ax(ax, title, lim=lim)
    ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=INPUT_COLOR, s=1.5, alpha=0.9, edgecolors="none", depthshade=True)


def draw_overlay_panel(ax, completions: dict, lim: float, title: str | None = None, alpha: float = OVERLAY_ALPHA,
                       color=OVERLAY_COLOR, n_u: int = 32, n_v: int = 33):
    """All K completions on one axes, face opacity ``alpha``, every face in ONE Poly3DCollection so matplotlib
    depth-sorts them together. Corresponding primitives share a colour (match_primitives), unless ``color`` is given.
    Darker = more faces on the line of sight (agreement between completions,
    but also primitives overlapping within one completion). Returns the collection."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    _viewer().setup_3d_ax(ax, title, lim=lim)
    if color is None:
        meshes, groups = match_primitives(completions, n_u=n_u, n_v=n_v)
        quads = np.concatenate([m[0] for m in meshes])
        rgb = np.concatenate([part_colors(m[3], g) for m, g in zip(meshes, groups)])
        faces = np.concatenate([rgb, np.full((len(rgb), 1), float(alpha), np.float32)], 1)
    else:
        quads, faces = overlay_quads(completions, n_u, n_v), [(*to_rgb(color), float(alpha))]
    poly = Poly3DCollection(quads, facecolors=faces,
                            edgecolors="none", linewidths=0.0, antialiased=True, zsort="average")
    ax.add_collection3d(poly)
    return poly


def draw_mesh_panel(ax, params: dict, lim: float, title: str | None = None, i: int = 0):
    """Shaded, per-slot coloured mesh of assembly i (flex_diffusion.viz.draw_params)."""
    FV.draw_params(ax, _cpu(params), i, title, {"lim": lim})


def draw_surface_panel(ax, surface, lim: float, title: str | None = None):
    FV.draw_points(ax, _np(surface), title=title, view={"lim": lim}, s=0.6)


# ----------------------------------------------------------------------------- medoid
@torch.no_grad()
def medoid_index(completions: dict, seed: int = 0, return_distances: bool = False):
    """Completion with the smallest summed pairwise Chamfer-L1, computed with eval.py's own surface sampling
    (superquadrics_to_surf_and_occ, 2048 area-weighted points) and chamfer_l1. The points are random: ``seed`` fixes
    torch's draw (global RNG restored), so a near-tie can still be broken differently from an eval.py run."""
    ev = eval_modules()["eval"]
    out = {k: v.float().contiguous() for k, v in completions.items() if torch.is_tensor(v)}
    K = out["scale"].shape[0]
    D = out["scale"].new_zeros(K, K)
    if K > 1:
        eqs = ev.EqualDistanceSamplerSQ(n_samples=256, D_eta=0.05, D_omega=0.05)
        with torch.random.fork_rng(devices=[out["scale"].device] if out["scale"].is_cuda else []):
            torch.manual_seed(int(seed))
            surf = ev.superquadrics_to_surf_and_occ(out, out["scale"].new_zeros(1, 3), eqs)[0]
        for i in range(K):
            for j in range(i + 1, K):
                D[i, j] = D[j, i] = ev.chamfer_l1(surf[i], surf[j])
    best = int(D.sum(1).argmin())
    return (best, D) if return_distances else best


# ----------------------------------------------------------------------------- figure
def overlay_figure(rows, png=None, alpha: float = OVERLAY_ALPHA, color=OVERLAY_COLOR, lim=None, dpi: int = 200,
                   seed: int = 0):
    """rows: dict or list of dicts with 'x_in' (N,3), 'completions' (outdict, batch K), 'surface' (M,3) and optional
    'label'. One row per object: input | overlay | medoid | GT surface, same limits within a row (row_limit;
    ``lim``: fixed half-width for all rows instead). Returns the matplotlib Figure; saved to ``png`` if given."""
    rows = [rows] if isinstance(rows, dict) else list(rows)
    fig = Figure(figsize=(3.0 * 4, 3.1 * len(rows)), dpi=dpi)
    for r, row in enumerate(rows):
        comp = row["completions"]
        K = comp["scale"].shape[0]
        h = float(lim) if lim else row_limit(row["x_in"], row["surface"], comp)
        best = medoid_index(comp, seed)
        axes = [fig.add_subplot(len(rows), 4, 4 * r + c + 1, projection="3d") for c in range(4)]
        head = r == 0
        draw_input_panel(axes[0], row["x_in"], h, "Partial input" if head else None)
        draw_overlay_panel(axes[1], comp, h, f"All {K} completions" if head else None, alpha, color)
        if color is None:                                    # medoid in the overlay's part colours
            meshes, groups = match_primitives(comp)
            quads, normals, _, ids = meshes[best]
            _viewer().setup_3d_ax(axes[2], "Medoid" if head else None, lim=h)
            _viewer().render_shaded_mesh(axes[2], quads, normals, part_colors(ids, groups[best]))
        else:
            draw_mesh_panel(axes[2], comp, h, "Medoid" if head else None, i=best)
        draw_surface_panel(axes[3], row["surface"], h, "Ground-truth surface" if head else None)
        axes[2].text2D(0.5, 0.08, f"completion {best}", transform=axes[2].transAxes, ha="center", fontsize=8,
                       color="0.3")
        if row.get("label"):
            axes[0].text2D(0.0, 0.5, row["label"], transform=axes[0].transAxes, va="center", ha="right",
                           fontsize=9, fontweight="bold", rotation=90)
    fig.subplots_adjust(left=0.03, right=0.99, top=1 - 0.3 / (3.1 * len(rows)), bottom=0.02, wspace=0.0, hspace=0.04)
    if png:
        Path(png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=dpi, bbox_inches="tight")
    return fig


def run_overlay(model, cache, indices, png, K: int = 10, seed: int = 0, alpha: float = OVERLAY_ALPHA,
                dpi: int = 200, **overrides):
    """Overlay figure for cache objects ``indices``; object i is completed with seed + i (as eval.py --seed).
    model: a loaded DiffusionOnSuperflexSampler; cache: path or load_cache(...) result; overrides: per-call
    settings (t_star, anchor, ...). Returns {index: Completion}."""
    ds = load_cache(cache) if isinstance(cache, (str, Path)) else cache
    dev = next(model.net.parameters()).device
    rows, results = [], {}
    for i in indices:
        obj = get_object(ds, i, dev)
        res = results[i] = model.complete(obj["x_in"], K, seed=seed + i, **overrides)
        rows.append({"x_in": obj["x_in"], "surface": obj["surface"], "completions": res.completions,
                     "label": f"#{i}"})
    overlay_figure(rows, png, alpha=alpha, dpi=dpi, seed=seed)
    return results
