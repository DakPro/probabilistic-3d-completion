"""Stage 0: turn one partial point cloud into K perturbed variants (training-free).

Every variant is the same observation, perturbed in ways that keep it a plausible partial
scan of the same object:

  subsample  keep a random fraction of the points, then refill to N by resampling
             (frac=1.0 with replacement is the classic bootstrap)
  jitter     Gaussian noise on every point
  occlude    remove the points inside a few random spheres centred on input points
             (extra, small occlusions on top of the real one)

Variant 0 is always the unperturbed input, so "hypothesis 0" of the ensemble is exactly the
deterministic SuperFlex prediction (the baseline).

Layout matches multi-head SuperFlex: (B*K, N, 3), sample-major (row b*K + k = object b,
variant k), so every downstream tool for K-hypothesis outputs works unchanged.
"""
from dataclasses import dataclass, asdict

import torch


@dataclass
class PerturbConfig:
    subsample: float = 0.7     # fraction kept before refilling to N (1.0 = no subsampling)
    replace: bool = False      # sample the kept subset with replacement (classic bootstrap)
    jitter: float = 0.005      # std of Gaussian noise (ShapeNet frame: object fits in ~[-0.5, 0.5]^3)
    n_occluders: int = 1       # extra spherical occluders per variant (0 = none)
    occ_radius: tuple = (0.08, 0.15)  # occluder radius range
    keep_original: bool = True  # variant 0 = unperturbed input

    def describe(self):
        return asdict(self)


PRESETS = {
    'subsample': PerturbConfig(subsample=0.7, jitter=0.0, n_occluders=0),
    'bootstrap': PerturbConfig(subsample=1.0, replace=True, jitter=0.0, n_occluders=0),
    'jitter': PerturbConfig(subsample=1.0, jitter=0.01, n_occluders=0),
    'occlude': PerturbConfig(subsample=1.0, jitter=0.0, n_occluders=2),
    'all': PerturbConfig(),
}


def _refill(pts, n, gen):
    """Resample a (M, 3) cloud to exactly n points (with replacement if M < n)."""
    m = pts.shape[0]
    if m == n:
        return pts
    if m >= n:
        idx = torch.randperm(m, generator=gen, device='cpu')[:n]
    else:
        idx = torch.randint(0, m, (n,), generator=gen, device='cpu')
    return pts[idx.to(pts.device)]


def perturb_cloud(pts, cfg, gen):
    """One perturbed copy of a single (N, 3) cloud."""
    n = pts.shape[0]
    out = pts
    if cfg.n_occluders > 0:
        keep = torch.ones(n, dtype=torch.bool, device=pts.device)
        for _ in range(cfg.n_occluders):
            c = pts[int(torch.randint(0, n, (1,), generator=gen))]
            r = cfg.occ_radius[0] + (cfg.occ_radius[1] - cfg.occ_radius[0]) * float(torch.rand(1, generator=gen))
            keep &= (pts - c).norm(dim=1) > r
        if keep.sum() < n // 4:  # never remove most of the object
            keep[:] = True
        out = out[keep]
    if cfg.subsample < 1.0 or cfg.replace:
        m = out.shape[0]
        k = max(16, int(round(cfg.subsample * m)))
        if cfg.replace:
            idx = torch.randint(0, m, (k,), generator=gen)
        else:
            idx = torch.randperm(m, generator=gen)[:k]
        out = out[idx.to(out.device)]
    out = _refill(out, n, gen)
    if cfg.jitter > 0:
        noise = torch.randn(out.shape, generator=gen) * cfg.jitter
        out = out + noise.to(out.device, out.dtype)
    return out


def make_variants(x, K, cfg, gen=None):
    """(B, N, 3) -> (B*K, N, 3), sample-major. Variant 0 is x itself if cfg.keep_original."""
    gen = gen or torch.Generator().manual_seed(0)
    rows = []
    for b in range(x.shape[0]):
        for k in range(K):
            rows.append(x[b] if (k == 0 and cfg.keep_original) else perturb_cloud(x[b], cfg, gen))
    return torch.stack(rows)
