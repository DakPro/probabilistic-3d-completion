"""Signed distance to a SuperFlex completion: the GPIS prior mean m(x).

The superquadric inside-outside function (and the radial "SDF" built on it in
superflex.utils.evaluation.sdfs_from_outdict) is zero on the surface but is not a distance:
far from the surface its scale depends on the primitive's size and exponents. The GP prior
mean needs a real distance, so:

  1. evaluate the union of the active primitives on a res^3 grid over the box and run marching
     cubes at level 0. This gives the outer surface of the union, so primitive faces buried
     inside another primitive are dropped;
  2. sample n_surface points on that mesh, area-weighted;
  3. unsigned distance = nearest surface sample (KD-tree);
     sign = negative where the query is inside the union, using the same test as the team's
     occupancy / IoU code (min over primitives of sdfs_from_outdict <= 0).

The sign is exact (the same occupancy as the metrics). The magnitude is accurate to about half
the sample spacing (~0.002 with the defaults) plus the marching-cubes error (< one cell, ~0.009).
"""
import numpy as np
import torch
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from superflex.utils.evaluation import sdfs_from_outdict

BOUND = 0.55  # ONet-normalised objects fit in [-0.5, 0.5]^3; a small margin


def select_row(outdict, b):
    """Plain single-object outdict (leading dim 1) from a batched one."""
    B = outdict['scale'].shape[0]
    return {k: v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v
            for k, v in outdict.items()}


@torch.no_grad()
def union_field(outdict, points, chunk=131072):
    """(M,) min over active primitives of the radial superquadric SDF; <= 0 means inside.

    outdict: single object (leading dim 1). points: (M, 3) tensor."""
    dev = outdict['scale'].device
    out = []
    for i in range(0, points.shape[0], chunk):
        q = points[i:i + chunk].to(dev, torch.float32)[None]
        out.append(sdfs_from_outdict(outdict, q, device=dev)[0].min(dim=0).values)
    return torch.cat(out)


def grid_points(res=128, bound=BOUND, device='cpu'):
    """(res^3, 3) cell-centre-free grid with endpoints at +-bound, 'ij' order (x slowest)."""
    t = torch.linspace(-bound, bound, res, device=device)
    return torch.stack(torch.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3)


def mesh_from_grid(field, bound=BOUND):
    """Marching cubes at level 0 on a (res, res, res) numpy field from grid_points(res, bound).
    The grid is padded with 'outside' so surfaces cut by the box are closed.
    Returns (verts (V, 3) float32 in box coordinates, faces (F, 3))."""
    if not (field.min() < 0 < field.max()):
        raise ValueError('field has no zero crossing inside the grid box')
    res = field.shape[0]
    step = 2 * bound / (res - 1)
    padded = np.pad(field, 1, constant_values=max(float(field.max()), 1e-3))
    verts, faces, _, _ = marching_cubes(padded, level=0.0, spacing=(step,) * 3)
    return (verts - step - bound).astype(np.float32), faces       # undo pad, shift to box


def sample_mesh(verts, faces, n, rng):
    """n points on a triangle mesh, area-weighted, uniform within each triangle."""
    tri = verts[faces]                                            # (F, 3, 3)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    f = rng.choice(len(faces), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[f]
    return (t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])).astype(np.float32)


class SuperflexSDF:
    """Signed distance to one SuperFlex completion. Build once, query many times.

    sdf = SuperflexSDF(select_row(model(x), 0))
    m = sdf(query)        # (M,) tensor on query's device, negative inside
    """

    def __init__(self, outdict, res=128, bound=BOUND, n_surface=200_000, seed=0, band=0.1, n_coarse=8192):
        self.outdict, self.band = outdict, band
        dev = outdict['scale'].device
        field = union_field(outdict, grid_points(res, bound, dev))
        field = field.clamp(max=1.0).reshape(res, res, res).cpu().numpy()   # inf when no primitive
        self.touches_box = bool((np.concatenate([field[[0, -1]].ravel(), field[:, [0, -1]].ravel(),
                                                 field[:, :, [0, -1]].ravel()]) <= 0).any())
        self.verts, self.faces = mesh_from_grid(field, bound)
        rng = np.random.default_rng(seed)
        self.surface = sample_mesh(self.verts, self.faces, n_surface, rng)
        self.tree = cKDTree(self.surface)
        self.coarse_tree = cKDTree(self.surface[rng.choice(n_surface, min(n_coarse, n_surface), replace=False)])

    def unsigned(self, query):
        """Exact (to the sample spacing) within `band` of the surface; beyond it, distance to a
        coarse subset of the samples (error < ~0.02, irrelevant there: a GP wobble of a few
        hundredths cannot flip the sign of a point >= band away). The cutoff makes grid queries
        ~10x faster, because the KD-tree stops searching beyond `band`."""
        q = (query.detach().cpu().numpy() if torch.is_tensor(query) else np.asarray(query)).reshape(-1, 3)
        d, _ = self.coarse_tree.query(q, k=1, workers=-1)          # cheap, slightly too large
        near = d < self.band + 0.03                                  # coarse error is < 0.03
        if near.any():
            dn, _ = self.tree.query(q[near], k=1, workers=-1, distance_upper_bound=self.band)
            ok = np.isfinite(dn)
            idx = np.flatnonzero(near)
            d[idx[ok]] = dn[ok]
            d[idx[~ok]] = np.maximum(d[idx[~ok]], self.band)
        return d.astype(np.float32)

    def inside(self, query):
        q = query if torch.is_tensor(query) else torch.as_tensor(np.asarray(query), dtype=torch.float32)
        return union_field(self.outdict, q.reshape(-1, 3)) <= 0

    def __call__(self, query):
        dev = query.device if torch.is_tensor(query) else 'cpu'
        d = torch.from_numpy(self.unsigned(query)).to(dev)
        return torch.where(self.inside(query).to(dev), -d, d)


def superflex_signed_distance(outdict, query, **kw):
    """One-shot m(x) for a single-object outdict; build SuperflexSDF yourself to query repeatedly."""
    return SuperflexSDF(outdict, **kw)(query)
