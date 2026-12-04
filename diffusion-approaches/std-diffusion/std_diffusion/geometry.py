"""Geometry of standard superquadrics (paper §3, Eq. 1-2 and App. B).

Conventions (identical to SuperFlex/SuperDec): a primitive has semi-axes a=(a1,a2,a3), exponents eps=(e1,e2),
rotation R (3x3, columns = local axes in world) and translation t. World point p has local coordinates
x = R^T (p - t). The parametric surface is
    x = a1 c(eta)^e1 c(omega)^e2,  y = a2 c(eta)^e1 s(omega)^e2,  z = a3 s(eta)^e1
and the inside-outside function (Eq. 1) is
    F(x) = ((x/a1)^(2/e2) + (y/a2)^(2/e2))^(e2/e1) + (z/a3)^(2/e1),   F<1 inside, F=1 surface, F>1 outside.

Param dicts use SuperFlex outdict keys: scale (B,K,3), shape (B,K,2), rotate (B,K,3,3), trans (B,K,3),
exist (B,K,1).
"""
import math

import numpy as np
import torch

from . import import_superflex

A_MIN = 1e-3
EPS_MIN, EPS_MAX = 0.1, 1.9


# ----------------------------------------------------------------------------- rotations
def rot6d_from_R(R: torch.Tensor) -> torch.Tensor:
    """Continuous 6D representation (Zhou et al. 2019): the first two COLUMNS of R, concatenated [a1 | a2]."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def R_from_rot6d(r6: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Gram-Schmidt: b1 = n(a1), b2 = n(a2 - (b1.a2) b1), b3 = b1 x b2; R = [b1 b2 b3] (columns)."""
    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp_min(eps)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp_min(eps)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def euler_zyx_from_R(R: torch.Tensor) -> torch.Tensor:
    """R = Rz(yaw) Ry(pitch) Rx(roll) -> (yaw, pitch, roll). Used only by the Euler ablation (A0/A1)."""
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    pitch = torch.asin((-R[..., 2, 0]).clamp(-1.0, 1.0))
    roll = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    return torch.stack([yaw, pitch, roll], dim=-1)


def R_from_euler_zyx(e: torch.Tensor) -> torch.Tensor:
    y, p, r = e[..., 0], e[..., 1], e[..., 2]
    cy, sy, cp, sp, cr, sr = y.cos(), y.sin(), p.cos(), p.sin(), r.cos(), r.sin()
    row0 = torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1)
    row1 = torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1)
    row2 = torch.stack([-sp, cp * sr, cp * cr], -1)
    return torch.stack([row0, row1, row2], dim=-2)


# ----------------------------------------------------------------------------- volume (Eq. 2)
def _lbeta(x, y):
    return torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)


def sq_volume(scale: torch.Tensor, shape: torch.Tensor, form: str = "paper") -> torch.Tensor:
    """Closed-form superquadric volume, batched over leading dims.
    paper  (Eq. 2): V = 2 a1a2a3 e1e2 B(e1/2, e1+1) B(e2/2, e2/2+1)
    jaklic        : V = 2 a1a2a3 e1e2 B(e1/2+1, e1) B(e2/2, e2/2)       (identical; both are unit-tested)
    """
    a = scale.clamp_min(1e-12)
    e1, e2 = shape[..., 0], shape[..., 1]
    if form == "paper":
        lb = _lbeta(e1 / 2, e1 + 1) + _lbeta(e2 / 2, e2 / 2 + 1)
    elif form == "jaklic":
        lb = _lbeta(e1 / 2 + 1, e1) + _lbeta(e2 / 2, e2 / 2)
    else:
        raise ValueError(form)
    return 2.0 * a.prod(-1) * e1 * e2 * torch.exp(lb)


def log_sq_volume(scale, shape):
    """log V (paper form); numerically safer ordering key."""
    a = scale.clamp_min(1e-12)
    e1, e2 = shape[..., 0], shape[..., 1]
    return (math.log(2.0) + a.log().sum(-1) + e1.log() + e2.log()
            + _lbeta(e1 / 2, e1 + 1) + _lbeta(e2 / 2, e2 / 2 + 1))


def mc_volume(scale, shape, n: int = 2_000_000, seed: int = 0) -> torch.Tensor:
    """Monte-Carlo volume of single primitives (..., 3)/(..., 2) in their bounding box (test reference)."""
    g = torch.Generator().manual_seed(seed)
    a = scale.reshape(-1, 3).double()
    e = shape.reshape(-1, 2).double()
    out = []
    for i in range(a.shape[0]):
        u = (torch.rand(n, 3, generator=g, dtype=torch.float64) * 2 - 1) * a[i]
        F = _F_local(u, a[i], e[i])
        out.append((F < 1).double().mean() * 8 * a[i].prod())
    return torch.stack(out).reshape(scale.shape[:-1])


def mesh_volume(scale, shape, n_eta: int = 801, n_omega: int = 1600) -> torch.Tensor:
    """Divergence-theorem volume of the closed parametric mesh (test reference). The eta grid is uniform in
    sin(eta)^e1-space-agnostic angle; poles are included so the mesh is closed."""
    a = scale.reshape(-1, 3).double()
    e = shape.reshape(-1, 2).double()
    eta = torch.linspace(-math.pi / 2, math.pi / 2, n_eta, dtype=torch.float64)
    om = torch.linspace(-math.pi, math.pi, n_omega + 1, dtype=torch.float64)
    E, O = torch.meshgrid(eta, om, indexing="ij")
    vols = []
    for i in range(a.shape[0]):
        V = _param_local(E, O, a[i], e[i])                              # (n_eta, n_omega+1, 3)
        p00, p10, p11, p01 = V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]
        vol = (p00 * torch.cross(p10, p11, dim=-1)).sum(-1) + (p00 * torch.cross(p11, p01, dim=-1)).sum(-1)
        vols.append(vol.sum().abs() / 6.0)
    return torch.stack(vols).reshape(scale.shape[:-1])


def _fexp(x, p):
    return torch.sign(x) * torch.abs(x) ** p


def _param_local(eta, omega, a, e):
    ce, se, co, so = torch.cos(eta), torch.sin(eta), torch.cos(omega), torch.sin(omega)
    x = a[0] * _fexp(ce, e[0]) * _fexp(co, e[1])
    y = a[1] * _fexp(ce, e[0]) * _fexp(so, e[1])
    z = a[2] * _fexp(se, e[0])
    return torch.stack([x, y, z], -1)


def _F_local(x, a, e):
    """Inside-outside function for local points x (..., 3), broadcastable a (...,3), e (...,2)."""
    e1, e2 = e[..., 0], e[..., 1]
    ax = (x[..., 0] / a[..., 0]).abs()
    ay = (x[..., 1] / a[..., 1]).abs()
    az = (x[..., 2] / a[..., 2]).abs()
    return (ax ** (2 / e2) + ay ** (2 / e2)) ** (e2 / e1) + az ** (2 / e1)


def inside_outside(points: torch.Tensor, params: dict) -> torch.Tensor:
    """F of every primitive at world points. points (B, M, 3) -> F (B, K, M). Computed in float64 so the
    large exponents (2/0.1 = 20) overflow to +inf (= outside) instead of producing NaN."""
    p = points.double()
    R = params["rotate"].double()
    t = params["trans"].double()
    a = params["scale"].double().clamp_min(A_MIN)
    e = params["shape"].double().clamp(EPS_MIN, EPS_MAX)
    x = torch.einsum("bkji,bkmj->bkmi", R, p[:, None] - t[:, :, None])  # R^T (p - t)
    return _F_local(x, a[:, :, None], e[:, :, None])


# ----------------------------------------------------------------------------- surface sampling
_SAMPLERS = {}


def _equal_distance_angles(scale: torch.Tensor, shape: torch.Tensor, per_prim: int):
    """(eta, omega) (B, K, per_prim) from SuperFlex's EqualDistanceSamplerSQ (Cython fast_sampler; the
    equal-distance / arc-length sampler of Paschalidou et al. as used by Liu et al. 2022). Falls back to a
    regular grid when the Cython extension is not built."""
    try:
        import_superflex()
        from superflex.loss.sampler import EqualDistanceSamplerSQ
        key = per_prim
        if key not in _SAMPLERS:
            _SAMPLERS[key] = EqualDistanceSamplerSQ(n_samples=per_prim, D_eta=0.05, D_omega=0.05)
        et, om = _SAMPLERS[key].sample_on_batch(scale.detach().cpu().float().numpy().astype(np.float32),
                                                 shape.detach().cpu().float().numpy().astype(np.float32))
        return torch.from_numpy(np.asarray(et)).to(scale), torch.from_numpy(np.asarray(om)).to(scale)
    except ImportError:
        B, K = scale.shape[:2]
        n_e = max(2, int(round(math.sqrt(per_prim / 2))))
        n_o = max(2, per_prim // n_e)
        eta = torch.linspace(-math.pi / 2, math.pi / 2, n_e, dtype=scale.dtype, device=scale.device)
        om = torch.linspace(-math.pi, math.pi, n_o, dtype=scale.dtype, device=scale.device)
        E, O = torch.meshgrid(eta, om, indexing="ij")
        E = E.reshape(-1)[:per_prim]
        O = O.reshape(-1)[:per_prim]
        return E.expand(B, K, -1).contiguous(), O.expand(B, K, -1).contiguous()


def surface_points(params: dict, per_prim: int = 1000) -> torch.Tensor:
    """World-space surface samples of every slot: (B, K, per_prim, 3). Uses SuperFlex's
    parametric_to_points_extended with zero tapering/bending (rigid SQ)."""
    import_superflex()
    from superflex.loss.utils import parametric_to_points_extended
    a = params["scale"].float().clamp_min(A_MIN)
    e = params["shape"].float().clamp(EPS_MIN, EPS_MAX)
    B, K = a.shape[:2]
    et, om = _equal_distance_angles(a, e, per_prim)
    z = a.new_zeros(B, K, 3)
    return parametric_to_points_extended(params["trans"].float(), params["rotate"].float(), a, e,
                                         a.new_zeros(B, K, 2), z, z, et, om)


def fps(points: torch.Tensor, n: int, start: int = 0) -> torch.Tensor:
    """Pure-torch farthest point sampling. points (B, M, 3) -> indices (B, n). Starts at index `start`."""
    B, M, _ = points.shape
    idx = torch.zeros(B, n, dtype=torch.long, device=points.device)
    dist = torch.full((B, M), float("inf"), device=points.device, dtype=points.dtype)
    far = torch.full((B,), start, dtype=torch.long, device=points.device)
    ar = torch.arange(B, device=points.device)
    for i in range(n):
        idx[:, i] = far
        c = points[ar, far][:, None]
        dist = torch.minimum(dist, ((points - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


def valid_mask(params: dict, tau: float = 0.5) -> torch.Tensor:
    return params["exist"].reshape(params["exist"].shape[0], -1) > tau


@torch.no_grad()
def decode_points(params: dict, n_points: int = 2048, per_prim: int = 1000, overlap_filter: bool = True,
                  return_labels: bool = False, chunk: int = 64, device=None):
    """Paper App. B decoding: equal-distance surface samples per valid primitive -> drop samples inside any other
    valid primitive (keep p in P_k iff F_j(p) >= 1 for all j != k) -> FPS to n_points.
    Returns (B, n_points, 3) float32 on CPU [, primitive labels (B, n_points)]. Runs on CUDA when available
    (`device`), the equal-distance angles always come from the CPU Cython sampler."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    outs, labs = [], []
    B = params["scale"].shape[0]
    for s in range(0, B, chunk):
        sub = {k: v[s:s + chunk].to(device) for k, v in params.items() if torch.is_tensor(v)}
        o, l = _decode_chunk(sub, n_points, per_prim, overlap_filter)
        outs.append(o.cpu())
        labs.append(l.cpu())
    pts, lab = torch.cat(outs), torch.cat(labs)
    return (pts, lab) if return_labels else pts


def _decode_chunk(params, n_points, per_prim, overlap_filter):
    valid = valid_mask(params)                                     # (B, K)
    B, K = valid.shape
    P = surface_points(params, per_prim)                           # (B, K, S, 3)
    S = P.shape[2]
    dev = P.device
    keep = valid[:, :, None].expand(B, K, S).clone()
    if overlap_filter:
        flat = P.reshape(B, K * S, 3)
        F = inside_outside(flat, params).reshape(B, K, K, S)       # F[b, j, k, s]: F_j at sample s of prim k
        F = torch.where(valid[:, :, None, None], F, torch.full_like(F, float("inf")))  # invalid j never removes
        eye = torch.eye(K, dtype=torch.bool, device=F.device)[None, :, :, None]
        F = F.masked_fill(eye, float("inf"))                       # j == k excluded
        keep &= (F >= 1.0).all(dim=1)
    pools, pool_lab = [], []
    for b in range(B):
        m = keep[b]
        if not m.any():                                            # everything filtered: fall back to unfiltered
            m = valid[b][:, None].expand(K, S)
        if not m.any():                                            # empty assembly: use slot 0
            m = torch.zeros(K, S, dtype=torch.bool, device=dev)
            m[0] = True
        pools.append(P[b][m])
        pool_lab.append(torch.arange(K, device=dev)[:, None].expand(K, S)[m])
    Mmax = max(p.shape[0] for p in pools)
    pad = torch.stack([torch.cat([p, p[:1].expand(Mmax - p.shape[0], 3)]) for p in pools])  # pad with point 0
    padl = torch.stack([torch.cat([l, l[:1].expand(Mmax - l.shape[0])]) for l in pool_lab])
    idx = fps(pad.float(), n_points)
    out = torch.gather(pad.float(), 1, idx[..., None].expand(-1, -1, 3))
    lab = torch.gather(padl, 1, idx)
    return out, lab


# ----------------------------------------------------------------------------- misc
def normalize_unit(points: torch.Tensor) -> torch.Tensor:
    """LION-style per-shape normalisation: centre the bbox, scale to unit max-abs. (B, N, 3)."""
    lo, hi = points.min(1, keepdim=True).values, points.max(1, keepdim=True).values
    c = (lo + hi) / 2
    p = points - c
    s = p.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return p / s


def to_numpy_params(params: dict) -> dict:
    return {k: v.detach().cpu().numpy() for k, v in params.items() if torch.is_tensor(v)}


def index_params(params: dict, idx) -> dict:
    return {k: v[idx] for k, v in params.items() if torch.is_tensor(v)}


def cat_params(ps) -> dict:
    return {k: torch.cat([p[k] for p in ps]) for k in ps[0]}
