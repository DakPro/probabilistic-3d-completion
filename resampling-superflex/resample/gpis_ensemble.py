"""GPIS resampling around a deterministic SuperFlex: K completions per partial point cloud.

Status (2026-11-26): input_mode 'scan+unseen' (default) is the fix for the issue found in
figs/gpis_demo_wProb_C/: SuperFlex given points on a superquadric-like surface (even its own
completion's) scores ~0.1 IoU below what it scores on the real scan. So each sample's SuperFlex
input is the real scan in seen regions plus the GP sample's surface only where it is unseen (more
than unseen_dist from every scan point). The split follows the sample's own surface: if a
fraction f of its area is unseen, f * n_points come from there and (1 - f) * n_points are scan
points. input_mode 'surface' is the old behaviour (sample surface only). The kernel's long scale
is fixed (sigma_l 0.02, ell_l 0.1, the marginal-likelihood choice on val chair 1) unless
fit_kernel; all mean shapes share one GP factorisation (ExistGpis).

forward(x), x (B, N, 3) partial scans in the cache frame:
  1. robust SuperFlex on x -> baseline completion (= completion 0, the native best guess);
  2. GPIS around it (resample.gpis). With exist=True (default) samples 1..K-1 each get their own
     mean shape: SuperFlex with primitive i kept in round(exist_i * (K-1)) of them (ExistGpis);
     with exist=False all use the plain completion as mean;
  3. each sample's field on a res^3 grid -> marching cubes -> SuperFlex input (input_mode);
  4. each point cloud is normalised like the training inputs (centre on its mean, largest
     coordinate 0.5; superflex.data.dataloader.normalize_points), run through SuperFlex, and the
     primitives mapped back to the scan's frame (as denormalize_outdict).
Returns the out_dict in multi-head SuperFlex's folded layout (rows b*K + k, score_logits (B, K),
uniform with a tiny bonus for completion 0), like PerturbEnsemble, so the team's uncertainty
tools work unchanged. Only the partial scan is used; no ground truth.
"""
import copy
import functools
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from scipy.spatial import cKDTree

from .gpis import GPIS, ExistGpis, GpisConfig
from .sdf import BOUND, SuperflexSDF, grid_points, mesh_from_grid, sample_mesh, select_row, union_field


def default_gpis_config():
    return GpisConfig(sigma_l=0.02, ell_l=0.1)


@dataclass
class GpisEnsembleConfig:
    gpis: GpisConfig = field(default_factory=default_gpis_config)
    exist: bool = True
    res: int = 128                    # grid resolution for a box of +-BOUND (0.55); cell ~0.0087
    auto_box: bool = True             # grow the box (same cell size) if the baseline reaches beyond it
    n_points: int = 4096
    renormalise: bool = True
    input_mode: str = 'scan+unseen'   # or 'surface' (GP sample surface only)
    unseen_dist: float = 0.05         # a surface point is unseen if this far from every scan point
    fit_kernel: bool = False          # fit sigma_l, ell_l per object by marginal likelihood (slow)


@torch.no_grad()
def box_for(od, res=128, margin=0.08):
    """(bound, res): a box that holds the completion od plus a margin, with the same cell size as
    res cells over +-BOUND. Caches normalised by the partial scan put completions up to ~0.65 from
    the centre, past the default +-0.55, where marching cubes would cut them flat."""
    G = grid_points(64, 1.0, od['scale'].device)
    inside = union_field(od, G) <= 0
    ext = float(G[inside].abs().max()) + 2 / 63 if inside.any() else BOUND
    bound = max(BOUND, ext + margin)
    step = 2 * BOUND / (res - 1)
    return bound, int(math.ceil(2 * bound / step)) + 1


def superflex_input(scan, verts, faces, n, rng, mode='scan+unseen', unseen_dist=0.05, tree=None):
    """SuperFlex input for one GP sample: (n, 3) points and the unseen fraction f of its surface.
    'surface': n points on the sample's surface. 'scan+unseen': (1 - f) n scan points + f n points
    of the sample's surface that are more than unseen_dist from every scan point."""
    if mode == 'surface':
        return sample_mesh(verts, faces, n, rng), 1.0
    if mode != 'scan+unseen':
        raise ValueError(mode)
    tree = tree or cKDTree(scan)
    cand = sample_mesh(verts, faces, 4 * n, rng)
    d, _ = tree.query(cand, k=1, workers=-1)
    far = cand[d > unseen_dist]
    f = len(far) / len(cand)
    n_far = min(int(round(f * n)), len(far))
    n_scan = n - n_far
    pick = rng.choice(len(scan), n_scan, replace=n_scan > len(scan))
    return np.concatenate([scan[pick], far[:n_far]]).astype(np.float32), f


def normalise(pts):
    """(N, 3) -> normalised points, translation (3,), scale: as the training data loader."""
    t = pts.mean(0)
    p = pts - t
    s = (2 * p.abs().max()).clamp_min(1e-4)
    return p / s, t, s


def denormalise_outdict(out, t, s):
    """Map a SuperFlex out_dict from the normalised frame back (t (B, 3), s (B,))."""
    out = dict(out)
    s3 = s[:, None, None]
    out['scale'] = out['scale'] * s3
    out['trans'] = out['trans'] * s3 + t[:, None, :]
    if 'bending_k' in out:
        out['bending_k'] = out['bending_k'] / s3
    return out


class GpisEnsemble(nn.Module):
    def __init__(self, model, K, cfg=None, seed=0, chunk=16):
        super().__init__()
        self.model, self.K, self.cfg, self.seed, self.chunk = model, K, cfg or GpisEnsembleConfig(), seed, chunk
        self.last_inputs = None   # list of B*K (N, 3) arrays: SuperFlex inputs of the last forward (scan frame)
        self.last_info = None     # per object: sample labels, fallbacks, timings, fitted kernel

    @torch.no_grad()
    def _sample_clouds(self, x_b, od, seed, q=None):
        """(K-1, n_points, 3) surface points of samples 1..K-1 for one object; with q (M, 3) also
        (K-1, M) bool: is q inside each sample's field (for input-vs-output variety)."""
        c, K, dev = self.cfg, self.K, x_b.device
        t0 = time.time()
        bound, res = box_for(od, c.res) if c.auto_box else (BOUND, c.res)
        sdf_cls = functools.partial(SuperflexSDF, res=res, bound=bound)
        sdf = sdf_cls(od)
        gcfg = copy.deepcopy(c.gpis)
        if c.fit_kernel:
            gcfg.sigma_l = gcfg.ell_l = None
        gp = GPIS(x_b, sdf, gcfg, seed)
        G = grid_points(res, bound, dev)
        if c.exist:
            mix = ExistGpis(x_b, od, K, seed=seed, plain_gp=gp, sdf_cls=sdf_cls)
            F = mix(G)[:, 1:]
            Fq = None if q is None else mix(q)[:, 1:]
            labels = ['baseline'] + [mix.describe(k) for k in range(1, K)]
            self._last_mix = mix
        else:
            S = gp.sample(K - 1)
            F = S(G, m=sdf(G))
            Fq = None if q is None else S(q)
            labels = ['baseline'] + ['plain mean'] * (K - 1)
        t_fields = time.time() - t0
        rng = np.random.default_rng(seed)
        scan = x_b.detach().cpu().numpy().astype(np.float32)
        tree = cKDTree(scan)
        clouds, fallback, unseen = [], [], []
        for k in range(K - 1):
            try:
                v, f = mesh_from_grid(F[:, k].reshape(res, res, res).cpu().numpy(), bound)
                pts, fr = superflex_input(scan, v, f, c.n_points, rng, c.input_mode, c.unseen_dist, tree)
            except ValueError:            # no surface in the box: fall back to the scan (baseline)
                pts, fr = scan[rng.choice(len(scan), c.n_points, replace=len(scan) < c.n_points)], 0.0
                fallback.append(k + 1)
            clouds.append(pts)
            unseen.append(fr)
        info = {'labels': labels, 'fallback_to_scan': fallback, 'unseen_fraction': unseen,
                'input_mode': c.input_mode, 'box': [bound, res], 'sigma_l': gp.cfg.sigma_l, 'ell_l': gp.cfg.ell_l,
                'seconds_fields': t_fields, 'seconds_total': time.time() - t0}
        info['field_inside_q'] = None if Fq is None else (Fq < 0).T
        return torch.from_numpy(np.stack(clouds)).to(dev), info

    def _run(self, xs):
        outs, sizes = [], []
        for i in range(0, xs.shape[0], self.chunk):
            outs.append(self.model(xs[i:i + self.chunk]))
            sizes.append(min(self.chunk, xs.shape[0] - i))
        out = {}
        for key, v0 in outs[0].items():
            per_row = torch.is_tensor(v0) and v0.dim() > 0 and all(
                torch.is_tensor(o[key]) and o[key].shape[0] == s for o, s in zip(outs, sizes))
            out[key] = torch.cat([o[key] for o in outs]) if per_row else v0
        return out

    @torch.no_grad()
    def forward(self, x, q=None):
        """x (B, N, 3); optional q (B, M, 3): also store each GP sample's inside/outside at q in
        last_info[b]['field_inside_q'] ((K-1, M) bool)."""
        B, K = x.shape[0], self.K
        base = self.model(x)
        clouds, infos = [], []
        for b in range(B):
            cl, info = self._sample_clouds(x[b], select_row(base, b), self.seed + b, None if q is None else q[b])
            clouds.append(cl)
            infos.append(info)
        xs = torch.cat(clouds)                                   # (B*(K-1), n_points, 3)
        if self.cfg.renormalise:
            normed = [normalise(p) for p in xs]
            xin = torch.stack([n[0] for n in normed])
            t = torch.stack([n[1] for n in normed])
            s = torch.stack([n[2] for n in normed])
            sam = denormalise_outdict(self._run(xin), t, s)
            for b in range(B):
                infos[b]['renormalise_scale'] = s[b * (K - 1):(b + 1) * (K - 1)].tolist()
        else:
            sam = self._run(xs)
        # fold: row b*K + 0 = baseline, rows b*K + 1..K-1 = samples
        out = {}
        for key, v in base.items():
            if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B and key in sam:
                rows = []
                for b in range(B):
                    rows += [v[b:b + 1], sam[key][b * (K - 1):(b + 1) * (K - 1)]]
                out[key] = torch.cat(rows)
            else:
                out[key] = v
        logits = torch.zeros(B, K, device=x.device)
        logits[:, 0] = 1e-3
        out['score_logits'] = logits
        inputs = []                                              # row b*K + k, numpy (N, 3)
        for b in range(B):
            inputs.append(x[b].cpu().numpy())
            inputs += [p.cpu().numpy() for p in xs[b * (K - 1):(b + 1) * (K - 1)]]
        self.last_inputs = inputs
        self.last_info = infos
        return out
