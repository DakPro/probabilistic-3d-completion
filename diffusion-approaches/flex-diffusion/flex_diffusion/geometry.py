"""Geometry of flexible superquadrics (SuperFlex): rotations, closed-form volumes, mesh volume, surface sampling,
sdf-based overlap filter, FPS and ``decode_points``.

Parameter dicts use the SuperFlex outdict convention (batch B, slots P):
    scale (B,P,3), shape (B,P,2), rotate (B,P,3,3) local->world, trans (B,P,3), exist (B,P,1) in {0,1},
    tapering (B,P,2) = (kx, ky), bending_k (B,P,3), bending_a (B,P,3) in channel order (z, x, y).
The deformations themselves are SuperFlex's own code (``superflex.loss.utils.parametric_to_points_extended`` and
``sdf_batch``), imported, not re-implemented. Everything geometric runs in float64: SuperFlex's bending has 1/k
terms and is ill-conditioned for small k in fp32 (~1e-4 noise).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import import_superflex

PARAM_KEYS = ("scale", "shape", "rotate", "trans", "exist", "tapering", "bending_k", "bending_a")
SHAPE_LO, SHAPE_HI = 0.1, 1.9
SCALE_MIN = 1e-3
TAPER_MAX = 0.999
K_FRAC = 0.999          # decode clamp: k <= K_FRAC / min_radius  (heads.bending_k_activation with sigmoid -> 1)
K_SKIP = 1e-3           # SuperFlex skips a bend when k < 1e-3 (parametric_to_points_extended)


def _U():
    return import_superflex()["utils"]


# ============================================================================ param-dict helpers
def to_torch(p: dict, dtype=torch.float64, device=None) -> dict:
    """numpy / torch param dict -> torch (float keys cast to dtype). Non-array entries are kept."""
    out = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray) and v.dtype.kind in "fcbiu":
            v = torch.as_tensor(v if v.flags.writeable else v.copy())
        if torch.is_tensor(v):
            if v.dtype == torch.bool:
                v = v.to(dtype)
            if v.is_floating_point():
                v = v.to(dtype)
            if device is not None:
                v = v.to(device)
        out[k] = v
    return out


def clone(p: dict) -> dict:
    return {k: (v.clone() if torch.is_tensor(v) else (v.copy() if isinstance(v, np.ndarray) else v))
            for k, v in p.items()}


def index(p: dict, idx) -> dict:
    """Select objects (first dim) from a param dict (torch or numpy entries)."""
    out = {}
    for k, v in p.items():
        out[k] = v[idx] if (torch.is_tensor(v) or isinstance(v, np.ndarray)) else v
    return out


def cat(ps: list) -> dict:
    out = {}
    for k, v in ps[0].items():
        if torch.is_tensor(v):
            out[k] = torch.cat([p[k] for p in ps], 0)
        elif isinstance(v, np.ndarray):
            out[k] = np.concatenate([p[k] for p in ps], 0)
    return out


def active_mask(p: dict, thr: float = 0.5) -> torch.Tensor:
    return p["exist"].reshape(p["scale"].shape[0], -1) > thr


def outdict(p: dict) -> dict:
    """Only the SuperFlex outdict keys; exist (B,P,1) float; missing deformations filled with zeros."""
    s = p["scale"]
    B, P = s.shape[:2]
    out = {k: p[k] for k in PARAM_KEYS if k in p}
    out["exist"] = p["exist"].reshape(B, P, 1).to(s.dtype)
    for k, d in (("tapering", 2), ("bending_k", 3), ("bending_a", 3)):
        if k not in out:
            out[k] = s.new_zeros(B, P, d)
    return out


def rigidify(p: dict, slots=None) -> dict:
    """Zero tapering and bending (all slots, or a (B,P) bool mask / list of slot indices)."""
    q = clone(outdict(p))
    if slots is None:
        q["tapering"] = torch.zeros_like(q["tapering"])
        q["bending_k"] = torch.zeros_like(q["bending_k"])
    else:
        m = _slot_mask(slots, q["scale"])
        q["tapering"] = torch.where(m[..., None], torch.zeros_like(q["tapering"]), q["tapering"])
        q["bending_k"] = torch.where(m[..., None], torch.zeros_like(q["bending_k"]), q["bending_k"])
    return q


def _slot_mask(slots, like):
    B, P = like.shape[:2]
    if torch.is_tensor(slots) and slots.dtype == torch.bool:
        return slots.to(like.device).expand(B, P)
    m = torch.zeros(B, P, dtype=torch.bool, device=like.device)
    m[:, list(slots)] = True
    return m


# ============================================================================ rotations
def rot6d_from_mat(R: torch.Tensor) -> torch.Tensor:
    """(...,3,3) -> (...,6): first two COLUMNS of R (Zhou et al. 2019; DoSs Eq. 6)."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def mat_from_rot6d(d6: torch.Tensor) -> torch.Tensor:
    """(...,6) -> (...,3,3) by Gram-Schmidt: b1=n(a1), b2=n(a2-(b1.a2)b1), b3=b1 x b2 (columns)."""
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-12)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-12)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def euler_zyx_from_mat(R: torch.Tensor) -> torch.Tensor:
    """R = Rz(c) Ry(b) Rx(a) -> (a, b, c). Used only by the A0/A1 ablations."""
    b = torch.asin((-R[..., 2, 0]).clamp(-1.0, 1.0))
    a = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    c = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    return torch.stack([a, b, c], -1)


def mat_from_euler_zyx(e: torch.Tensor) -> torch.Tensor:
    a, b, c = e[..., 0], e[..., 1], e[..., 2]
    ca, sa, cb, sb, cc, sc = torch.cos(a), torch.sin(a), torch.cos(b), torch.sin(b), torch.cos(c), torch.sin(c)
    r0 = torch.stack([cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa], -1)
    r1 = torch.stack([sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa], -1)
    r2 = torch.stack([-sb, cb * sa, cb * ca], -1)
    return torch.stack([r0, r1, r2], -2)


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


# ============================================================================ closed-form volumes (PLAN 2.3)
def _lbeta(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)


def _t64(x):
    return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float64)


def sq_volume(scale, shape) -> torch.Tensor:
    """Paper Eq. 2: V = 2 a1a2a3 e1e2 B(e1/2, e1+1) B(e2/2, e2/2+1). (...,3),(...,2) -> (...)."""
    a, e = _t64(scale), _t64(shape)
    e1, e2 = e[..., 0], e[..., 1]
    logv = (math.log(2.0) + torch.log(a).sum(-1) + torch.log(e1) + torch.log(e2)
            + _lbeta(e1 / 2, e1 + 1) + _lbeta(e2 / 2, e2 / 2 + 1))
    return torch.exp(logv)


def sq_volume_jaklic(scale, shape) -> torch.Tensor:
    """Jaklic et al. form: V = 2 a1a2a3 e1e2 B(e1/2+1, e1) B(e2/2, e2/2). Identical to Eq. 2 (unit-tested)."""
    a, e = _t64(scale), _t64(shape)
    e1, e2 = e[..., 0], e[..., 1]
    logv = (math.log(2.0) + torch.log(a).sum(-1) + torch.log(e1) + torch.log(e2)
            + _lbeta(e1 / 2 + 1, e1) + _lbeta(e2 / 2, e2 / 2))
    return torch.exp(logv)


def sq_mzz(scale, shape) -> torch.Tensor:
    """Second moment along local z: M_zz = int z^2 dV = 2 a1 a2 a3^3 e1e2 B(3e1/2, e1+1) B(e2/2, e2/2+1)."""
    a, e = _t64(scale), _t64(shape)
    e1, e2 = e[..., 0], e[..., 1]
    logm = (math.log(2.0) + torch.log(a[..., 0]) + torch.log(a[..., 1]) + 3 * torch.log(a[..., 2])
            + torch.log(e1) + torch.log(e2) + _lbeta(1.5 * e1, e1 + 1) + _lbeta(e2 / 2, e2 / 2 + 1))
    return torch.exp(logm)


def flex_volume(scale, shape, tapering=None, bending_k=None, bending_a=None) -> torch.Tensor:
    """Closed-form flexible volume (PLAN 2.3), exact for taper + the first (y-axis) bend:
        V_flex = V + kx ky M_zz / a3^2 - k_y cos(alpha_y) (kx + ky) M_zz / a3.
    The later x and z bends change the volume only at second order and are ignored. A bend with k < 1e-3 is
    skipped, exactly as SuperFlex does. Batched, float64, log-space Beta functions (torch.lgamma)."""
    a, e = _t64(scale), _t64(shape)
    V = sq_volume(a, e)
    if tapering is None:
        return V
    tau = _t64(tapering).to(V)
    kx, ky = tau[..., 0], tau[..., 1]
    M = sq_mzz(a, e)
    a3 = a[..., 2]
    V = V + kx * ky * M / a3 ** 2
    if bending_k is not None:
        k = _t64(bending_k).to(V)[..., 2]
        al = _t64(bending_a).to(V)[..., 2]
        k = torch.where(k.abs() >= K_SKIP, k, torch.zeros_like(k))
        V = V - k * torch.cos(al) * (kx + ky) * M / a3
    return V


def params_flex_volume(p: dict) -> torch.Tensor:
    """(B,P) closed-form flexible volume of every slot."""
    q = outdict(p)
    return flex_volume(q["scale"], q["shape"], q["tapering"], q["bending_k"], q["bending_a"])


def params_sq_volume(p: dict) -> torch.Tensor:
    return sq_volume(p["scale"], p["shape"])


# ============================================================================ bending bound (heads.py)
def bend_min_radius(scale: torch.Tensor, taper: torch.Tensor) -> torch.Tensor:
    """SuperFlex's lower bound on the bending radius (heads.bending_k_activation), channel order (z, x, y):
    max(thickness of the cross-section, loop limit s/pi) with taper-inflated extents."""
    sx, sy, sz = scale[..., 0:1], scale[..., 1:2], scale[..., 2:3]
    sx_e = sx * (1 + taper[..., 0:1].abs())
    sy_e = sy * (1 + taper[..., 1:2].abs())
    sz_e = sz
    thick = torch.cat([torch.maximum(sy_e, sz_e), torch.maximum(sx_e, sz_e), torch.maximum(sx_e, sy_e)], -1)
    loop = torch.cat([sx_e, sy_e, sz_e], -1) / math.pi
    r = torch.maximum(thick, loop)
    return torch.cat([r[..., 2:3], r[..., 0:1], r[..., 1:2]], -1)


def bend_axis_scale(scale: torch.Tensor) -> torch.Tensor:
    """Semi-axis along each bend axis, channel order (z, x, y): (a3, a1, a2)."""
    return scale[..., [2, 0, 1]]


def sanitize(p: dict) -> dict:
    """Clamp to SuperFlex's valid ranges, orthonormalise rotations, zero bends below SuperFlex's skip threshold
    (geometry unchanged; makes the inverse bend in sdf_batch consistent with the forward one)."""
    q = clone(outdict(p))
    q["scale"] = q["scale"].clamp_min(SCALE_MIN)
    q["shape"] = q["shape"].clamp(SHAPE_LO, SHAPE_HI)
    q["tapering"] = q["tapering"].clamp(-TAPER_MAX, TAPER_MAX)
    q["rotate"] = mat_from_rot6d(rot6d_from_mat(q["rotate"]))
    cap = K_FRAC / bend_min_radius(q["scale"], q["tapering"])
    k = torch.minimum(q["bending_k"].clamp_min(0), cap)
    q["bending_k"] = torch.where(k < K_SKIP, torch.zeros_like(k), k)
    q["bending_a"] = wrap_angle(q["bending_a"])
    for k2, v in p.items():
        if k2 not in q:
            q[k2] = v
    return q


# ============================================================================ surface points
def _superellipse_angles(phi: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """Parameter angle theta whose superellipse point (fexp(cos), fexp(sin)) lies on the ray at polar angle phi
    (unit-normalised). Equal steps in phi resolve the corners of box-like (small eps) primitives."""
    c, s = torch.cos(phi), torch.sin(phi)
    p = (1.0 / eps).clamp_min(1.0)   # eps >= 1: plain uniform angles (the 1/eps < 1 power is not smooth at 0)
    return torch.atan2(torch.sign(s) * s.abs() ** p, torch.sign(c) * c.abs() ** p)


def param_grid(p: dict, n_eta: int, n_omega: int, grid: str = "angular", closed: bool = True):
    """Per-slot (eta, omega) grids (B,P,n_eta*n_omega). closed=True includes both poles and the omega seam (for
    the divergence theorem). grid: 'uniform' | 'angular' (ray-angle reparametrisation per slot)."""
    s = p["scale"]
    B, P = s.shape[:2]
    dt, dev = s.dtype, s.device
    if closed:
        u = torch.linspace(-math.pi / 2, math.pi / 2, n_eta, dtype=dt, device=dev)
        v = torch.linspace(-math.pi, math.pi, n_omega, dtype=dt, device=dev)
    else:
        d = 1e-3
        u = torch.linspace(-math.pi / 2 + d, math.pi / 2 - d, n_eta, dtype=dt, device=dev)
        v = -math.pi + (torch.arange(n_omega, dtype=dt, device=dev) + 0.5) * (2 * math.pi / n_omega)
    u = u.view(1, 1, -1, 1).expand(B, P, n_eta, n_omega)
    v = v.view(1, 1, 1, -1).expand(B, P, n_eta, n_omega)
    if grid == "angular":
        e1 = p["shape"][..., 0].view(B, P, 1, 1)
        e2 = p["shape"][..., 1].view(B, P, 1, 1)
        u = _superellipse_angles(u, e1)
        v = _superellipse_angles(v, e2)
    elif grid != "uniform":
        raise ValueError(grid)
    if closed:  # weld the omega seam: evaluate the very same angle at both ends (fexp(sin(+-pi)) != 0 in fp)
        v = torch.cat([v[..., :-1], v[..., :1]], -1)
    return u.reshape(B, P, -1), v.reshape(B, P, -1)


def surface_points_grid(p: dict, n_eta: int = 32, n_omega: int = 32, grid: str = "uniform",
                        closed: bool = False) -> torch.Tensor:
    """(B,P,n_eta*n_omega,3) world surface points on a fixed parameter grid (SuperFlex
    parametric_to_points_extended: taper -> bends y, x, z -> R, t)."""
    q = outdict(p)
    etas, omegas = param_grid(q, n_eta, n_omega, grid=grid, closed=closed)
    return _U().parametric_to_points_extended(q["trans"], q["rotate"], q["scale"], q["shape"], q["tapering"],
                                              q["bending_k"], q["bending_a"], etas, omegas)


def mesh_volume(p: dict, n_eta: int = 256, n_omega: int = 512, grid: str = "angular", chunk: int = 8,
                local: bool = True, richardson: bool = False) -> torch.Tensor:
    """(B,P) volume of every slot's deformed surface by the divergence theorem on a closed parametric quad mesh
    (batched torch port of tests/volcheck_numpy.py; the surface is SuperFlex's parametric_to_points_extended).

    grid='angular' (default) spaces (eta, omega) uniformly in the polar angle of the unit superellipse for eps < 1
    (and uniformly in the parameter angle for eps >= 1, where that is already smooth). The plain
    uniform (eta, omega) grid of volcheck_numpy.py puts almost all vertices on the edges of box-like (eps~0.1)
    primitives and spans each flat face with ~3 quads; once such a face is bent the chords cut the arc and the
    volume is off by up to 15% on real chairs. The polyhedral error is O(h^2) (~1e-4 relative at 256x512);
    richardson=True also evaluates the half grid and extrapolates (r^2 V_h - V_2h)/(r^2-1) (~1e-6).
    local=True evaluates in the primitive frame (volume is pose-invariant)."""
    if richardson:
        fine = mesh_volume(p, n_eta, n_omega, grid, chunk, local, False)
        coarse = mesh_volume(p, n_eta // 2 + 1, n_omega // 2 + 1, grid, chunk, local, False)
        # grid spacing ratio (n-1)/(n/2) ~ 2
        r2 = ((n_eta - 1) / (n_eta // 2)) ** 2
        return (r2 * fine - coarse) / (r2 - 1)
    q = to_torch(outdict(p), torch.float64)
    B, P = q["scale"].shape[:2]
    flat = {k: v.reshape(1, B * P, *v.shape[2:]) for k, v in q.items()}
    if local:
        dev = flat["scale"].device   # identity pose on the params' device (mesh_volumes runs on CUDA)
        flat["rotate"] = torch.eye(3, dtype=torch.float64, device=dev).expand(1, B * P, 3, 3)
        flat["trans"] = torch.zeros(1, B * P, 3, dtype=torch.float64, device=dev)
    U = _U()
    out = []
    for i in range(0, B * P, chunk):
        c = {k: v[:, i:i + chunk] for k, v in flat.items()}
        etas, omegas = param_grid(c, n_eta, n_omega, grid=grid, closed=True)
        pts = U.parametric_to_points_extended(c["trans"], c["rotate"], c["scale"], c["shape"], c["tapering"],
                                              c["bending_k"], c["bending_a"], etas, omegas)
        G = pts.reshape(pts.shape[1], n_eta, n_omega, 3)
        # fexp(cos(+-pi/2), e) = (6e-17)^e is not 0 for small e (0.024 at e=0.1): the poles are tiny rings.
        # Collapse each pole ring to its centroid so the mesh is closed.
        G = torch.cat([G[:, :1].mean(2, keepdim=True).expand(-1, 1, n_omega, 3), G[:, 1:-1],
                       G[:, -1:].mean(2, keepdim=True).expand(-1, 1, n_omega, 3)], 1)
        p00, p10, p01, p11 = G[:, :-1, :-1], G[:, 1:, :-1], G[:, :-1, 1:], G[:, 1:, 1:]
        v = (p00 * torch.cross(p10, p11, dim=-1)).sum(-1) + (p00 * torch.cross(p11, p01, dim=-1)).sum(-1)
        out.append((v.sum((1, 2)) / 6.0).abs())
    return torch.cat(out).reshape(B, P)


def sample_surface(p: dict, per_prim: int = 1000):
    """Equal-distance surface samples per slot (SuperFlex EqualDistanceSamplerSQ on the undeformed SQ, then
    parametric_to_points_extended). -> (B,P,per_prim,3) float64."""
    mods = import_superflex()
    q = to_torch(outdict(p), torch.float64)
    sampler = mods["sampler"].EqualDistanceSamplerSQ(n_samples=per_prim, D_eta=0.05, D_omega=0.05)
    etas, omegas = sampler.sample_on_batch(np.ascontiguousarray(q["scale"].cpu().numpy(), dtype=np.float32),
                                           np.ascontiguousarray(q["shape"].cpu().numpy(), dtype=np.float32))
    etas = torch.as_tensor(etas, dtype=torch.float64, device=q["scale"].device)
    omegas = torch.as_tensor(omegas, dtype=torch.float64, device=q["scale"].device)
    etas = torch.where(etas == 0, etas + 1e-6, etas)
    omegas = torch.where(omegas == 0, omegas + 1e-6, omegas)
    return mods["utils"].parametric_to_points_extended(q["trans"], q["rotate"], q["scale"], q["shape"],
                                                       q["tapering"], q["bending_k"], q["bending_a"], etas, omegas)


def sdf(points: torch.Tensor, p: dict) -> torch.Tensor:
    """SuperFlex sdf_batch (inverts bends z, x, y, then taper): points (B,M,3) -> (B,P,M), float64.
    Sign convention (unit-tested): < 0 inside, ~0 on the surface, > 0 outside."""
    q = to_torch(outdict(p), torch.float64)
    return _U().sdf_batch(points.to(torch.float64), q)


# ============================================================================ FPS + decoding
def fps(x: torch.Tensor, n: int, mask: Optional[torch.Tensor] = None, generator=None) -> torch.Tensor:
    """Farthest point sampling, pure torch (no torch_cluster). x (B,N,3), mask (B,N) bool of usable points ->
    indices (B,n). Start point: random usable point. Objects with fewer than n usable points cycle through their
    FPS prefix. Distances in float32."""
    B, N, _ = x.shape
    dev = x.device
    mask = torch.ones(B, N, dtype=torch.bool, device=dev) if mask is None else mask.to(dev)
    xs = x.float().transpose(1, 2).contiguous()                       # (B,3,N)
    x0, x1, x2 = xs[:, 0], xs[:, 1], xs[:, 2]
    # unusable points start at -1 and stay there under min(), so they are never selected
    dist = torch.where(mask, torch.full((B, N), float("inf"), device=dev), torch.full((B, N), -1.0, device=dev))
    idx = torch.empty(B, n, dtype=torch.long, device=dev)
    r = torch.rand(B, N, generator=generator, device="cpu" if generator is None else generator.device).to(dev)
    cur = torch.where(mask, r, torch.full_like(r, -1.0)).argmax(1)
    ar = torch.arange(B, device=dev)
    for i in range(n):
        idx[:, i] = cur
        c0, c1, c2 = x0[ar, cur][:, None], x1[ar, cur][:, None], x2[ar, cur][:, None]
        d = (x0 - c0).square_().add_((x1 - c1).square_()).add_((x2 - c2).square_())
        torch.minimum(dist, d, out=dist)
        cur = dist.argmax(1)
    n_ok = mask.sum(1)
    short = n_ok < n
    if short.any():
        a = torch.arange(n, device=dev)
        for b in torch.nonzero(short).flatten().tolist():
            k = max(int(n_ok[b]), 1)
            idx[b] = idx[b, a % k]
    return idx


@torch.no_grad()
def overlap_keep(pts: torch.Tensor, p: dict, chunk: int = 8) -> torch.Tensor:
    """Overlap filter (DoSs 'keep p in P_k iff F_j(p) >= 1 for all j != k', flexible analogue via sdf_batch):
    pts (B,P,N,3) surface samples -> (B,P,N) bool keep = active(k) and sdf_j(p) > 0 for every active j != k."""
    B, P, N, _ = pts.shape
    act = active_mask(p)
    keep = torch.zeros(B, P, N, dtype=torch.bool, device=pts.device)
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        q = index(outdict(p), sl)
        b = pts[sl].shape[0]
        d = sdf(pts[sl].reshape(b, P * N, 3), q).reshape(b, P, P, N)    # (b, j, k, n)
        a = act[sl]
        other = a[:, :, None, None] & ~torch.eye(P, dtype=torch.bool, device=pts.device)[None, :, :, None]
        inside_other = ((d <= 0) & other).any(1)                       # (b, k, n)
        keep[sl] = a[:, :, None] & ~inside_other
    return keep


@torch.no_grad()
def decode_points(p: dict, n_points: int = 2048, per_prim: int = 1000, overlap: bool = True, generator=None,
                  return_labels: bool = False):
    """Params -> (B, n_points, 3) float32 point clouds (DoSs decoding protocol): equal-distance samples per active
    primitive -> overlap filter (drop points inside any other active primitive) -> FPS to n_points.
    If the filter removes everything (degenerate), falls back to the unfiltered samples."""
    q = sanitize(to_torch(p, torch.float64))
    B, P = q["scale"].shape[:2]
    pts = sample_surface(q, per_prim)                                   # (B,P,N,3)
    act = active_mask(q)
    none = ~act.any(1)
    if none.any():                                                      # no active slot: use the most likely one
        e = q["exist"].reshape(B, P)
        act = act | (none[:, None] & (torch.arange(P)[None] == e.argmax(1, keepdim=True)))
        q["exist"] = act.to(q["scale"].dtype)[..., None]
    keep = overlap_keep(pts, q) if overlap else act[:, :, None].expand(B, P, per_prim)
    empty = ~keep.reshape(B, -1).any(1)
    if empty.any():
        keep[empty] = act[empty][:, :, None].expand(-1, P, per_prim)
    flat = pts.reshape(B, P * per_prim, 3)
    idx = fps(flat, n_points, keep.reshape(B, -1), generator=generator)
    out = torch.gather(flat, 1, idx[..., None].expand(-1, -1, 3)).float()
    if return_labels:
        lab = (idx // per_prim)
        return out, lab
    return out
