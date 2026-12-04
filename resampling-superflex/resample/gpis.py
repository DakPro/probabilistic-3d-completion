"""Gaussian process implicit surface (GPIS) around a SuperFlex completion.

Status (2026-11-26): GPIS fit and sampling done and checked on one occluded chair
(figs/gpis_samples_noProb/), including per-sample mean shapes from SuperFlex's exist scores
(ExistGpis, figs/gpis_check_1_wProb_NC/). ExistGpis shares one factorisation between all mean
shapes (only the targets change). Not done: symmetry (mirrored scan points as weak evidence),
thickness-aware amplitude (only if thin parts vanishing turns out to matter).

Field f(x): negative inside, zero on the surface, positive outside. f = m + r with
  m(x)  signed distance to the deterministic SuperFlex completion (resample.sdf), fixed;
  r(x)  correction, a zero-mean GP with a two-scale kernel
        k(x, x') = s_s^2 exp(-|x-x'|^2 / 2 l_s^2) + s_l^2 exp(-|x-x'|^2 / 2 l_l^2)
        (short scale: detail near the scan; long scale: smooth variation in unseen regions).
Data (partial scan only, no ground truth): each scan point p with estimated normal n gives
  f(p) = 0,  f(p + eps n) = +eps,  f(p - eps n) = -eps,
so the GP is fitted to the residual targets t = y - m(X).

Normals: PCA over the k nearest scan points (smallest-eigenvalue direction), oriented so that m
increases along n (outwards from SuperFlex's shape).

Hyperparameters: s_l and l_l by exact log marginal likelihood over a small grid (or fixed);
s_s, l_s and the noise are fixed.

Samples (whole functions, evaluable anywhere):
  'pathwise' (default; Wilson et al. 2020): draw a prior function g from random Fourier
      features (RFF) of both kernels, then correct it exactly at the data:
          f_k(x) = m(x) + g(x) + k(x, X) (K + S)^-1 (t - g(X) - e),  e ~ N(0, S).
      Exact at the data; the RFF error only affects the prior part.
  'weight': plain RFF Bayesian linear regression (posterior over the RFF weights). Cheaper but
      can fail to interpolate the data with few features; kept for comparison.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial import cKDTree


@dataclass
class GpisConfig:
    n_scan: int = 2048            # scan points used (subsampled); data = 3 * n_scan
    eps: float = 0.01             # offset along the normals
    k_normals: int = 16
    sigma_s: float = 0.01         # short-scale amplitude
    ell_s: float = 0.025          # short-scale lengthscale
    sigma_l: float | None = None  # long-scale amplitude (None: fit by marginal likelihood)
    ell_l: float | None = None    # long-scale lengthscale (None: fit)
    noise: float = 0.003          # observation noise std
    sigma_l_grid: tuple = (0.01, 0.02, 0.04, 0.08)
    ell_l_grid: tuple = (0.1, 0.15, 0.2)
    d_short: int = 2000           # RFF features per kernel
    d_long: int = 1000
    mode: str = 'pathwise'        # or 'weight'
    fit_log: list = field(default_factory=list)


def pca_normals(points, k=16):
    """(N, 3) unit normals from the k nearest neighbours (unoriented). numpy in, numpy out."""
    _, idx = cKDTree(points).query(points, k=k)
    nb = points[idx] - points[idx].mean(1, keepdims=True)        # (N, k, 3)
    cov = np.einsum('nki,nkj->nij', nb, nb)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, :, 0]                                          # smallest eigenvalue


def rbf2(A, B, s_s, l_s, s_l, l_l):
    d2 = torch.cdist(A, B).square()
    return s_s ** 2 * torch.exp(-d2 / (2 * l_s ** 2)) + s_l ** 2 * torch.exp(-d2 / (2 * l_l ** 2))


class GPIS:
    """gp = GPIS(scan_points, superflex_sdf, cfg); fields = gp.sample(K); fields(q) -> (M, K)."""

    def __init__(self, points, sdf, cfg=None, seed=0):
        self.cfg = cfg = cfg or GpisConfig()
        self.sdf = sdf
        self.dev = points.device
        self.gen = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed)

        p = points.detach().cpu().numpy().astype(np.float64)
        if len(p) > cfg.n_scan:
            p = p[rng.choice(len(p), cfg.n_scan, replace=False)]
        n = pca_normals(p, cfg.k_normals)
        # orient: m should increase along n
        h = 0.005
        P = torch.from_numpy(p).float().to(self.dev)
        Nn = torch.from_numpy(n).float().to(self.dev)
        dm = (sdf(P + h * Nn) - sdf(P - h * Nn)).cpu().numpy()
        n[dm < 0] *= -1
        self.orient_ambiguous = float((np.abs(dm) < 0.2 * 2 * h).mean())  # m nearly flat along n
        self.scan, self.normals = p.astype(np.float32), n.astype(np.float32)

        e = cfg.eps
        X = np.concatenate([p, p + e * n, p - e * n])
        y = np.concatenate([np.zeros(len(p)), np.full(len(p), e), np.full(len(p), -e)])
        self.X = torch.from_numpy(X).float().to(self.dev)
        self.y = torch.from_numpy(y)                                # data values (float64, cpu)
        self.m_X = sdf(self.X).double().cpu()
        self.t = self.y - self.m_X                    # residual targets (float64, cpu)

        if cfg.sigma_l is None or cfg.ell_l is None:
            self._fit_long()
        self._factor()
        self._make_features()

    # ----------------------------------------------------------------- fitting
    def _kxx(self, s_l, l_l):
        Xd = self.X.double().cpu()
        K = rbf2(Xd, Xd, self.cfg.sigma_s, self.cfg.ell_s, s_l, l_l)
        K.diagonal().add_(self.cfg.noise ** 2)
        return K

    def _log_ml(self, s_l, l_l):
        L = torch.linalg.cholesky(self._kxx(s_l, l_l))
        a = torch.cholesky_solve(self.t[:, None], L)[:, 0]
        n = len(self.t)
        return float(-0.5 * self.t @ a - L.diagonal().log().sum() - 0.5 * n * math.log(2 * math.pi))

    def _fit_long(self):
        best = None
        for s in self.cfg.sigma_l_grid:
            for l in self.cfg.ell_l_grid:
                ll = self._log_ml(s, l)
                self.cfg.fit_log.append({'sigma_l': s, 'ell_l': l, 'log_ml': ll})
                if best is None or ll > best[0]:
                    best = (ll, s, l)
        if self.cfg.sigma_l is None:
            self.cfg.sigma_l = best[1]
        if self.cfg.ell_l is None:
            self.cfg.ell_l = best[2]

    def _factor(self):
        c = self.cfg
        K = self._kxx(c.sigma_l, c.ell_l)
        self.L = torch.linalg.cholesky(K)                                     # float64 cpu
        self.alpha_mean = torch.cholesky_solve(self.t[:, None], self.L)[:, 0]
        self._Linv = None
        self.alpha_mean_f = self.alpha_mean.float().to(self.dev)

    def _kern(self, A, B):
        c = self.cfg
        return rbf2(A, B, c.sigma_s, c.ell_s, c.sigma_l, c.ell_l)

    # ----------------------------------------------------------- RFF features
    def _make_features(self):
        c, g = self.cfg, self.gen
        Ws = torch.randn(c.d_short, 3, generator=g) / c.ell_s
        Wl = torch.randn(c.d_long, 3, generator=g) / c.ell_l
        self.W = torch.cat([Ws, Wl]).to(self.dev)
        self.b = (torch.rand(c.d_short + c.d_long, generator=g) * 2 * math.pi).to(self.dev)
        self.scale = torch.cat([torch.full((c.d_short,), c.sigma_s * math.sqrt(2 / c.d_short)),
                                torch.full((c.d_long,), c.sigma_l * math.sqrt(2 / c.d_long))]).to(self.dev)

    def features(self, q):
        """(M, D) RFF features; prior sample = features(q) @ w, w ~ N(0, I)."""
        return torch.cos(q @ self.W.T + self.b) * self.scale

    # ---------------------------------------------------------------- queries
    @torch.no_grad()
    def mean(self, q, chunk=16384):
        """Posterior mean of f at q (M, 3) -> (M,)."""
        r = torch.cat([self._kern(q[i:i + chunk], self.X) @ self.alpha_mean_f for i in range(0, len(q), chunk)])
        return self.sdf(q) + r

    @torch.no_grad()
    def std(self, q, chunk=8192):
        """Exact posterior std of f at q -> (M,)."""
        if self._Linv is None:
            eye = torch.eye(len(self.L), dtype=self.L.dtype)
            self._Linv = torch.linalg.solve_triangular(self.L, eye, upper=False).float().to(self.dev)
        prior = self.cfg.sigma_s ** 2 + self.cfg.sigma_l ** 2
        out = []
        for i in range(0, len(q), chunk):
            V = self._Linv @ self._kern(self.X, q[i:i + chunk])
            out.append((prior - V.square().sum(0)).clamp_min(0).sqrt())
        return torch.cat(out)

    @torch.no_grad()
    def sample(self, n, targets=None):
        """n posterior function samples; returns a callable q (M, 3) -> (M, n).
        targets: optional (n_data, n) float64 residual targets, one column per sample, for samples
        around other mean shapes m_k (column k = y - m_k(X)); the data locations, kernel and
        factorisation are shared, so this costs one triangular solve, not one GP fit, per sample.
        Pass the matching m_k(q) as an (M, n) m when evaluating the samples."""
        c, g = self.cfg, self.gen
        D = self.W.shape[0]
        if c.mode == 'pathwise':
            t = self.t[:, None] if targets is None else targets
            w = torch.randn(D, n, generator=g).to(self.dev)
            gX = (self.features(self.X) @ w).double().cpu()
            e = torch.randn(len(self.t), n, generator=g, dtype=torch.float64) * c.noise
            beta = torch.cholesky_solve(t - gX - e, self.L).float().to(self.dev)
            return _PathwiseSamples(self, w, beta)
        if targets is not None:
            raise NotImplementedError('per-sample targets need mode="pathwise"')
        if c.mode == 'weight':
            Phi = self.features(self.X).double().cpu()
            A = torch.eye(D, dtype=torch.float64) + Phi.T @ Phi / c.noise ** 2
            LA = torch.linalg.cholesky(A)
            mu = torch.cholesky_solve((Phi.T @ self.t / c.noise ** 2)[:, None], LA)
            z = torch.randn(D, n, generator=g, dtype=torch.float64)
            w = mu + torch.linalg.solve_triangular(LA.T, z, upper=True)
            return _WeightSamples(self, w.float().to(self.dev), mu.float().to(self.dev))
        raise ValueError(c.mode)


class _PathwiseSamples:
    def __init__(self, gp, w, beta):
        self.gp, self.w, self.beta = gp, w, beta

    @torch.no_grad()
    def __call__(self, q, chunk=16384, m=None):
        """(M, n). Pass m = sdf(q) (M,) to reuse a precomputed prior mean (e.g. on a grid), or an
        (M, n) m with one mean per sample (sample(n, targets=...))."""
        gp = self.gp
        r = torch.cat([gp.features(q[i:i + chunk]) @ self.w + gp._kern(q[i:i + chunk], gp.X) @ self.beta
                       for i in range(0, len(q), chunk)])
        m = gp.sdf(q) if m is None else m
        return (m[:, None] if m.dim() == 1 else m) + r


class _WeightSamples:
    def __init__(self, gp, w, mu):
        self.gp, self.w, self.mu = gp, w, mu

    @torch.no_grad()
    def __call__(self, q, chunk=16384, m=None):
        gp = self.gp
        r = torch.cat([gp.features(q[i:i + chunk]) @ self.w for i in range(0, len(q), chunk)])
        return (gp.sdf(q) if m is None else m)[:, None] + r

    @torch.no_grad()
    def mean(self, q):
        return self.gp.sdf(q) + (self.gp.features(q) @ self.mu)[:, 0]


# --------------------------------------------------------------------------- #
# Mean shapes from SuperFlex's own existence scores
# --------------------------------------------------------------------------- #
def exist_masks(exist, K, seed=0):
    """(K, P) bool primitive masks. Row 0 = plain SuperFlex (exist > 0.5). Rows 1..K-1: each
    primitive is kept in exactly round(exist * (K - 1)) of them, the rows chosen at random
    independently per primitive (so all combinations of uncertain parts can occur)."""
    exist = torch.as_tensor(exist, dtype=torch.float64).cpu()
    P, n = len(exist), K - 1
    g = torch.Generator().manual_seed(seed)
    masks = torch.zeros(K, P, dtype=torch.bool)
    masks[0] = exist > 0.5
    for i in range(P):
        c = int(torch.round(exist[i] * n))
        masks[1 + torch.randperm(n, generator=g)[:c], i] = True
    return masks


def masked_outdict(outdict, mask):
    """Single-object outdict whose active primitives are exactly `mask` (P,) bool."""
    out = dict(outdict)
    out['exist'] = mask.to(outdict['exist'].device, outdict['exist'].dtype).reshape(outdict['exist'].shape)
    return out


class ExistGpis:
    """K field samples; sample k has its own mean shape m_k = signed distance to SuperFlex with
    primitives masks[k] (exist_masks), plus one posterior sample of the GP correction fitted with
    the residual targets y - m_k(X).

    All K share the plain completion's GP: the same data locations (scan points and +-eps offsets
    along normals oriented by the plain completion), kernel settings and Cholesky factor; only the
    targets differ. (Until 2026-11-25 every distinct mean shape got its own GPIS refit, with
    normals oriented by its own m_k; same model, ~10x slower.)
    Call: q (M, 3) -> (M, K)."""

    def __init__(self, points, outdict, K, cfg=None, seed=0, sdf_cls=None, plain_gp=None):
        from .sdf import SuperflexSDF
        sdf_cls = sdf_cls or SuperflexSDF
        self.exist = outdict['exist'][0, :, 0].detach().cpu()
        self.masks = exist_masks(self.exist, K, seed)
        if plain_gp is None:
            plain_gp = GPIS(points, sdf_cls(outdict), cfg, seed)
        self.gp, self.cfg = plain_gp, plain_gp.cfg
        plain_key = tuple((self.exist > 0.5).tolist())
        self.sdfs, self.which, self.empty = {plain_key: plain_gp.sdf}, [], []
        for k in range(K):
            key = tuple(self.masks[k].tolist())
            if key not in self.sdfs:
                try:
                    self.sdfs[key] = sdf_cls(masked_outdict(outdict, self.masks[k]))
                except ValueError:        # no surface left in the box: use the plain completion
                    self.masks[k] = torch.tensor(plain_key)
                    self.empty.append(k)
                    key = plain_key
            self.which.append(key)
        m_X = {key: s(plain_gp.X).double().cpu() for key, s in self.sdfs.items()}
        T = torch.stack([plain_gp.y - m_X[key] for key in self.which], 1)
        self.samples = plain_gp.sample(K, targets=T)

    def describe(self, k):
        """Parts dropped (-i) / added (+i) relative to plain SuperFlex, e.g. '-12 +4'."""
        plain = self.exist > 0.5
        d = [f'-{i}' for i in range(len(plain)) if plain[i] and not self.masks[k, i]]
        a = [f'+{i}' for i in range(len(plain)) if not plain[i] and self.masks[k, i]]
        return ' '.join(d + a) or 'plain'

    def means(self, q):
        """(M, K) prior mean of every sample at q."""
        m = {key: s(q) for key, s in self.sdfs.items() if key in self.which}
        return torch.stack([m[key] for key in self.which], 1)

    @torch.no_grad()
    def __call__(self, q, chunk=16384):
        return self.samples(q, chunk=chunk, m=self.means(q))
