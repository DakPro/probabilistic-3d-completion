"""Differentiable geometry of deformable superquadrics, following SuperFlex conventions.

Parameter dict (all torch tensors, batch B, primitives P):
    scale      (B,P,3)   half-extents a1,a2,a3
    shape      (B,P,2)   exponents e1,e2 in (0.1, 1.9)
    rotate     (B,P,3,3) rotation matrix (local -> world)
    trans      (B,P,3)
    exist      (B,P) or (B,P,1)   (optional; 1 = primitive exists)
    tapering   (B,P,2)   (kx, ky), |k| < 1   (optional)
    bending_k  (B,P,3)   curvature >= 0, channel order (z, x, y)   (optional)
    bending_a  (B,P,3)   bend direction angle, same order            (optional)

Forward deformation order (local frame): taper -> bend about y -> bend about x -> bend about z -> rigid.
The implicit function inverts this in reverse order.
"""

import math, torch
from typing import Dict
import numpy as np

BEND_AXES = ("z", "x", "y")
_EPS = 1e-6
_K_MIN = 1e-3  # curvature below this is treated as zero (as in SuperFlex)


# --------------------------------------------------------------------------- helpers
def _spow(base, p, max_val=1e4):
    """|base|**p with a clamped base and clamped output (finite float32 values and gradients)."""
    logb = torch.log(base.abs().clamp_min(_EPS))
    return torch.exp((p * logb).clamp(max=math.log(max_val)))


def _fexp(x, p):
    return torch.sign(x) * x.abs().clamp_min(1e-9).pow(p)


def _uvw(x, y, z, axis):
    if axis == "z":
        return x, y, z
    if axis == "x":
        return y, z, x
    return z, x, y  # "y"


def _xyz(u, v, w, axis):
    if axis == "z":
        return u, v, w
    if axis == "x":
        return w, u, v
    return v, w, u  # "y"


def bend_min_radius(scale: torch.Tensor, taper: torch.Tensor) -> torch.Tensor:
    """SuperFlex's lower bound on the bending radius, channel order (z, x, y). Shape (..., 3).

    Valid curvatures satisfy 0 <= k < 1 / min_radius (SuperFlex uses k = sigmoid(.) / min_radius).
    """
    sx, sy, sz = scale[..., 0:1], scale[..., 1:2], scale[..., 2:3]
    sx_e = sx * (1 + taper[..., 0:1].abs())
    sy_e = sy * (1 + taper[..., 1:2].abs())
    sz_e = sz
    t_x = torch.maximum(sy_e, sz_e)
    t_y = torch.maximum(sx_e, sz_e)
    t_z = torch.maximum(sx_e, sy_e)
    thickness = torch.cat([t_x, t_y, t_z], dim=-1)
    loop = torch.cat([sx_e, sy_e, sz_e], dim=-1) / math.pi
    r_xyz = torch.maximum(thickness, loop)
    return torch.cat([r_xyz[..., 2:3], r_xyz[..., 0:1], r_xyz[..., 1:2]], dim=-1)


def bend_forward(x, y, z, k, alpha, axis):
    """Bend (x,y,z) about `axis` with curvature k and direction alpha. k, alpha broadcast against x."""
    u, v, w = _uvw(x, y, z, axis)
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    r = u * ca + v * sa
    active = k.abs() >= _K_MIN
    ks = torch.where(active, k, torch.full_like(k, _K_MIN))
    inv = 1.0 / ks
    gamma = w * ks
    rho = inv - r
    d = rho * (1.0 - torch.cos(gamma))
    u2 = torch.where(active, u + d * ca, u)
    v2 = torch.where(active, v + d * sa, v)
    w2 = torch.where(active, rho * torch.sin(gamma), w)
    return _xyz(u2, v2, w2, axis)


def bend_inverse(x, y, z, k, alpha, axis):
    """Exact inverse of `bend_forward` (numerically stable form)."""
    u, v, w = _uvw(x, y, z, axis)
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    rp = u * ca + v * sa
    active = k.abs() >= _K_MIN
    ks = torch.where(active, k, torch.full_like(k, _K_MIN))
    inv = 1.0 / ks
    dd = inv - rp
    gamma = torch.atan2(w, dd)
    root = torch.sqrt(w * w + dd * dd)
    r = (rp * (2.0 * inv - rp) - w * w) / (inv + root)  # == inv - root, without cancellation
    d = rp - r
    u2 = torch.where(active, u - d * ca, u)
    v2 = torch.where(active, v - d * sa, v)
    w2 = torch.where(active, gamma / ks, w)
    return _xyz(u2, v2, w2, axis)


def _has_deform(params):
    return "tapering" in params, ("bending_k" in params and "bending_a" in params)


# --------------------------------------------------------------------------- explicit surface
def surface_points(params, etas, omegas):
    """World-space points at superquadric angles (eta, omega).

    etas/omegas: tensors broadcastable to (B,P,N). Returns (B,P,N,3).
    """
    s, e = params["scale"], params["shape"]
    a1, a2, a3 = s[..., 0:1], s[..., 1:2], s[..., 2:3]
    e1, e2 = e[..., 0:1], e[..., 1:2]
    ce, se = torch.cos(etas), torch.sin(etas)
    co, so = torch.cos(omegas), torch.sin(omegas)
    x = a1 * _fexp(ce, e1) * _fexp(co, e2)
    y = a2 * _fexp(ce, e1) * _fexp(so, e2)
    z = a3 * _fexp(se, e1)
    has_taper, has_bend = _has_deform(params)
    if has_taper:
        tp = params["tapering"]
        zn = z / a3
        x = x * (1.0 + tp[..., 0:1] * zn)
        y = y * (1.0 + tp[..., 1:2] * zn)
    if has_bend:
        bk, ba = params["bending_k"], params["bending_a"]
        for axis, i in (("y", 2), ("x", 1), ("z", 0)):
            x, y, z = bend_forward(x, y, z, bk[..., i:i + 1], ba[..., i:i + 1], axis)
    pts = torch.stack([x, y, z], dim=-1)
    world = torch.einsum("bpij,bpnj->bpni", params["rotate"], pts)
    return world + params["trans"][:, :, None, :]


# --------------------------------------------------------------------------- implicit / SDF
def sdf(points, params):
    """Approximate signed distance of `points` (B,M,3) to each primitive -> (B,P,M).

    Same construction as SuperFlex: s = r0 * (1 - F^(-e1/2)) with F the inside-outside function
    evaluated after undoing bending (z, x, y) and tapering. Negative inside, zero on the surface.
    """
    scale, shape = params["scale"], params["shape"]
    d = points[:, None, :, :] - params["trans"][:, :, None, :]            # (B,P,M,3)
    X = torch.einsum("bpji,bpmj->bpmi", params["rotate"], d)              # R^T (p - t)
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    eps = 1e-6
    x = torch.where(x >= 0, 1.0, -1.0) * x.abs().clamp_min(eps)
    y = torch.where(y >= 0, 1.0, -1.0) * y.abs().clamp_min(eps)
    z = torch.where(z >= 0, 1.0, -1.0) * z.abs().clamp_min(eps)
    r0 = torch.sqrt(x * x + y * y + z * z)

    sx, sy, sz = (scale[..., i:i + 1] for i in range(3))                  # (B,P,1)
    e1, e2 = shape[..., 0:1], shape[..., 1:2]
    has_taper, has_bend = _has_deform(params)
    if has_bend:
        bk, ba = params["bending_k"], params["bending_a"]
        for axis, i in (("z", 0), ("x", 1), ("y", 2)):
            x, y, z = bend_inverse(x, y, z, bk[..., i:i + 1], ba[..., i:i + 1], axis)
    if has_taper:
        tp = params["tapering"]
        fx = tp[..., 0:1] * z / sz + 1.0
        fy = tp[..., 1:2] * z / sz + 1.0
        fx = torch.where(fx >= 0, 1.0, -1.0) * fx.abs().clamp_min(eps)
        fy = torch.where(fy >= 0, 1.0, -1.0) * fy.abs().clamp_min(eps)
        x = x / fx
        y = y / fy

    t1 = _spow(x / sx, 2.0 / e2)
    t2 = _spow(y / sy, 2.0 / e2)
    t3 = _spow(z / sz, 2.0 / e1)
    inner = _spow((t1 + t2).clamp_min(_EPS), e2 / e1)
    f = _spow((inner + t3).clamp_min(_EPS), -e1 / 2.0)
    return r0 * (1.0 - f)


def _existence_weights(params):
    ex = params.get("exist")
    if ex is None:
        return None
    if ex.dim() == 3:
        ex = ex[..., 0]
    return ex.to(params["scale"].dtype)


def union_sdf(points, params, tau=0.01, big=1.0):
    """Soft union of the existing primitives: -tau * logsumexp(-sdf / tau) -> (B,M).

    Non-existent primitives are pushed away by adding `big * (1 - exist)`; `exist` may be soft in [0,1].
    """
    s = sdf(points, params)                                               # (B,P,M)
    w = _existence_weights(params)
    if w is not None:
        s = s + big * (1.0 - w.clamp(0, 1))[:, :, None]
    return -tau * torch.logsumexp(-s / tau, dim=1)


# --------------------------------------------------------------------------- point-cloud decoding
def farthest_point_sampling(pts: torch.Tensor, n: int, start: int = 0) -> torch.Tensor:
    """Indices of n points chosen by farthest-point sampling from pts (N,3)."""
    N = pts.shape[0]
    if N <= n:
        return torch.arange(N, device=pts.device)
    idx = torch.empty(n, dtype=torch.long, device=pts.device)
    dist = torch.full((N,), float("inf"), dtype=pts.dtype, device=pts.device)
    cur = start
    for i in range(n):
        idx[i] = cur
        dist = torch.minimum(dist, ((pts - pts[cur]) ** 2).sum(-1))
        cur = int(dist.argmax())
    return idx


@torch.no_grad()
def decode_points(params, n_points=2048, n_eta=40, n_omega=80, inside_tol=-5e-3,
                  exist_threshold=0.5, generator=None):
    """Sample a surface point cloud of the union of existing primitives. Returns (B, n_points, 3).

    Samples a regular (eta, omega) grid on every existing primitive, drops points that lie inside another
    primitive, then FPS-downsamples. Objects without existing primitives yield zeros.
    """
    scale = params["scale"]
    B, P = scale.shape[:2]
    dev, dt = scale.device, scale.dtype
    ex = _existence_weights(params)
    ex = torch.ones(B, P, device=dev) if ex is None else ex
    eta = torch.linspace(-math.pi / 2 + 1e-3, math.pi / 2 - 1e-3, n_eta, device=dev, dtype=dt)
    omg = torch.linspace(-math.pi, math.pi, n_omega + 1, device=dev, dtype=dt)[:-1]
    ee, oo = torch.meshgrid(eta, omg, indexing="ij")
    ee, oo = ee.reshape(1, 1, -1), oo.reshape(1, 1, -1)
    out = torch.zeros(B, n_points, 3, device=dev, dtype=dt)
    for b in range(B):
        idx = torch.nonzero(ex[b] > exist_threshold).flatten()
        if idx.numel() == 0:
            continue
        sub = {k: v[b:b + 1, idx] for k, v in params.items() if k != "exist" and v.dim() >= 3}
        pts = surface_points(sub, ee, oo)[0]                              # (Pe, G, 3)
        Pe, G, _ = pts.shape
        flat = pts.reshape(1, Pe * G, 3)
        s = sdf(flat, sub)[0]                                             # (Pe, Pe*G)
        owner = torch.arange(Pe, device=dev).repeat_interleave(G)
        s[owner, torch.arange(Pe * G, device=dev)] = float("inf")         # ignore own primitive
        keep = s.min(0).values > inside_tol
        cand = flat[0][keep] if keep.any() else flat[0]
        sel = farthest_point_sampling(cand, n_points)
        cand = cand[sel]
        if cand.shape[0] < n_points:
            extra = torch.randint(0, cand.shape[0], (n_points - cand.shape[0],), device=dev, generator=generator)
            cand = torch.cat([cand, cand[extra]], 0)
        out[b] = cand
    return out


"""
-------------------------------6D-CONVERSION------------------------------
"""

import torch.nn.functional as F
def mat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) rotation matrix -> (..., 6): its first two columns, concatenated."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)

def rot6d_to_mat(d6: torch.Tensor) -> torch.Tensor:
    """(..., 6) -> (..., 3, 3) proper rotation via Gram-Schmidt (columns b1, b2, b3)."""
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    a2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(a2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


"""
-------------------------------VOLUME------------------------------
"""

def _lbeta(a, b):
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)

def volume(scale: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """Computes the volume of a superquadric."""
    e1, e2 = shape[..., 0], shape[..., 1]
    log_v = (
        torch.log(torch.tensor(2.0, dtype=scale.dtype, device=scale.device))
        + torch.log(scale).sum(-1) + torch.log(e1) + torch.log(e2)
        + _lbeta(e1 / 2 + 1, e1) + _lbeta(e2 / 2, e2 / 2)
    )
    return torch.exp(log_v)


"""
-------------------------------ENCODING------------------------------

    [ t(3) | r6(6) | log a(3) | eps(2) | tau(2) | b_z(2) b_x(2) b_y(2) | e(1) ]

* t        translation
* r6       rotation vectors
* log a    log of the half-extents
* eps      superquadric exponents
* tau      tapering (kx, ky), |tau| < 1
* b_*      bending : k and alpha for  k * s_axis * (cos alpha, sin alpha) for axes (z, x, y).
* e        existence in {-1, +1}.

Empty slots are all-zero rows with e = -1.
Primitives are ordered by (desc) volume.
"""

TOKEN_DIM = 23
SLICES = {
    "trans": slice(0, 3),
    "rot6": slice(3, 9),
    "logscale": slice(9, 12),
    "shape": slice(12, 14),
    "taper": slice(14, 16),
    "bend": slice(16, 22),
    "exist": slice(22, 23),
}
GROUPS = {  # for per-group loss logging / weighting
    "pose": [0, 9],
    "size": [9, 12],
    "shape": [12, 14],
    "deform": [14, 22],
    "exist": [22, 23],
}
_SHAPE_LO, _SHAPE_HI = 0.1 + 1e-3, 1.9 - 1e-3
_TAPER_MAX = 0.999
_K_FRAC = 0.999  # k < 1 / min_radius


def _to_t(x, dtype=torch.float32):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x), dtype=dtype)


class TokenCodec:
    """Maps parameter dicts <-> normalised token matrices (B, K, 23)."""

    def __init__(self, K: int = 16, min_std: float = 0.1, deadzone_taper: float = 0.02,
                 deadzone_bend: float = 0.02):
        self.K = K
        self.min_std = min_std
        self.deadzone_taper = deadzone_taper
        self.deadzone_bend = deadzone_bend
        self.mean = torch.zeros(TOKEN_DIM)
        self.std = torch.ones(TOKEN_DIM)
        self.lo = torch.full((TOKEN_DIM,), -float("inf"))
        self.hi = torch.full((TOKEN_DIM,), float("inf"))
        self.fitted = False

    # ------------------------------------------------------------------ raw <-> params
    @staticmethod
    def params_to_raw(p: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Parameter dict (B,P,...) -> un-normalised tokens (B,P,23). Missing deformations count as zero."""
        scale = _to_t(p["scale"])
        B, P = scale.shape[:2]
        z2 = scale.new_zeros(B, P, 2)
        tap = _to_t(p["tapering"]) if "tapering" in p else z2
        bk = _to_t(p["bending_k"]) if "bending_k" in p else scale.new_zeros(B, P, 3)
        ba = _to_t(p["bending_a"]) if "bending_a" in p else scale.new_zeros(B, P, 3)
        s_axis = scale[..., [2, 0, 1]]                               # scale along bending axes (z, x, y)
        mag = bk * s_axis                                            # dimensionless curvature
        bvec = torch.stack([mag * torch.cos(ba), mag * torch.sin(ba)], dim=-1).reshape(B, P, 6)
        ex = _to_t(p["exist"]) if "exist" in p else scale.new_ones(B, P)
        if ex.dim() == 3:
            ex = ex[..., 0]
        ex = (ex > 0.5).to(scale.dtype) * 2.0 - 1.0
        return torch.cat([
            _to_t(p["trans"]), mat_to_rot6d(_to_t(p["rotate"])), torch.log(scale),
            _to_t(p["shape"]), tap, bvec, ex.unsqueeze(-1),
        ], dim=-1)

    @staticmethod
    def volumes(p: Dict[str, torch.Tensor]) -> torch.Tensor:
        return volume(_to_t(p["scale"]), _to_t(p["shape"]))

    # ------------------------------------------------------------------ fit / encode
    def _ordered_raw(self, p) -> torch.Tensor:
        """Raw tokens (B,K,23): existing slots sorted by volume, empties as zero rows with e=-1."""
        raw = self.params_to_raw(p)
        B, P, D = raw.shape
        exists = raw[..., 22] > 0
        vol = self.volumes(p).masked_fill(~exists, -1.0)
        order = torch.argsort(vol, dim=1, descending=True)[:, : self.K]
        gathered = torch.gather(raw, 1, order[..., None].expand(-1, -1, D))
        keep = torch.gather(exists, 1, order)
        out = torch.zeros(B, self.K, D, dtype=raw.dtype)
        n = gathered.shape[1]
        out[:, :n] = torch.where(keep[..., None], gathered, torch.zeros_like(gathered))
        out[:, n:, 22] = -1.0
        out[:, :n, 22] = torch.where(keep, torch.ones_like(gathered[..., 22]), -torch.ones_like(gathered[..., 22]))
        return out

    def fit(self, p) -> "TokenCodec":
        """Estimate per-channel statistics over existing slots of a parameter dict."""
        raw = self._ordered_raw(p)
        m = raw[..., 22] > 0
        vals = raw[m]                                                # (n_slots, 23)
        mean, std = vals.mean(0), vals.std(0)
        std = std.clamp_min(self.min_std)
        lo, hi = vals.min(0).values, vals.max(0).values
        margin = 0.1 * (hi - lo)
        self.mean, self.std = mean, std
        self.mean[22], self.std[22] = 0.0, 1.0                       # existence is not standardised
        self.lo, self.hi = lo - margin, hi + margin
        self.lo[3:9] = -float("inf"); self.hi[3:9] = float("inf")
        self.lo[22] = -float("inf"); self.hi[22] = float("inf")
        self.fitted = True
        return self

    def encode(self, p) -> torch.Tensor:
        """Parameter dict -> normalised ordered tokens (B,K,23). Empty slots are zero rows with e=-1."""
        raw = self._ordered_raw(p)
        exists = raw[..., 22:23] > 0
        tok = (raw - self.mean.to(raw)) / self.std.to(raw)
        tok = torch.where(exists, tok, torch.zeros_like(tok))
        tok[..., 22] = raw[..., 22]
        return tok

    # ------------------------------------------------------------------ decode
    def decode(self, tok: torch.Tensor, deadzone: bool = True, clip: bool = True) -> Dict[str, torch.Tensor]:
        """Normalised tokens (..., K, 23) -> parameter dict. Differentiable w.r.t. `tok`.

        deadzone: snap tiny taper / bend to exactly zero (rigid sub-case); disable during guidance.
        Existence is returned soft in `exist_prob` and hard in `exist` (e > 0).
        """
        lead = tok.shape[:-2]
        tok = tok.reshape(-1, *tok.shape[-2:])
        B, K, _ = tok.shape
        raw = tok * self.std.to(tok) + self.mean.to(tok)
        if clip:
            raw = torch.maximum(torch.minimum(raw, self.hi.to(tok)), self.lo.to(tok))
        e = tok[..., 22]
        trans = raw[..., 0:3]
        R = rot6d_to_mat(raw[..., 3:9])
        scale = torch.exp(raw[..., 9:12])
        shape = raw[..., 12:14].clamp(_SHAPE_LO, _SHAPE_HI)
        taper = raw[..., 14:16].clamp(-_TAPER_MAX, _TAPER_MAX)
        if deadzone:
            taper = torch.where(taper.abs() < self.deadzone_taper, torch.zeros_like(taper), taper)
        bvec = raw[..., 16:22].reshape(B, K, 3, 2)
        mag = torch.sqrt((bvec ** 2).sum(-1) + 1e-12)                # (B,K,3) = k * s_axis
        alpha = torch.atan2(bvec[..., 1], bvec[..., 0] + 1e-9)
        s_axis = scale[..., [2, 0, 1]]
        k = mag / s_axis
        k_max = _K_FRAC / bend_min_radius(scale, taper)
        k = torch.minimum(k, k_max)
        if deadzone:
            k = torch.where(mag < self.deadzone_bend, torch.zeros_like(k), k)
        out = {
            "trans": trans, "rotate": R, "scale": scale, "shape": shape, "tapering": taper,
            "bending_k": k, "bending_a": alpha,
            "exist": (e > 0).to(tok.dtype), "exist_prob": ((e + 1.0) / 2.0).clamp(0, 1),
        }
        if lead != (B,):
            out = {n: v.reshape(*lead, *v.shape[1:]) for n, v in out.items()}
        return out

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> Dict[str, np.ndarray]:
        return {
            "codec_K": np.array(self.K), "codec_mean": self.mean.numpy(), "codec_std": self.std.numpy(),
            "codec_lo": self.lo.numpy(), "codec_hi": self.hi.numpy(),
            "codec_min_std": np.array(self.min_std),
            "codec_deadzone_taper": np.array(self.deadzone_taper),
            "codec_deadzone_bend": np.array(self.deadzone_bend),
        }

    @classmethod
    def from_state_dict(cls, d) -> "TokenCodec":
        c = cls(K=int(d["codec_K"]), min_std=float(d["codec_min_std"]),
                deadzone_taper=float(d["codec_deadzone_taper"]), deadzone_bend=float(d["codec_deadzone_bend"]))
        c.mean = torch.as_tensor(np.asarray(d["codec_mean"]), dtype=torch.float32)
        c.std = torch.as_tensor(np.asarray(d["codec_std"]), dtype=torch.float32)
        c.lo = torch.as_tensor(np.asarray(d["codec_lo"]), dtype=torch.float32)
        c.hi = torch.as_tensor(np.asarray(d["codec_hi"]), dtype=torch.float32)
        c.fitted = True
        return c
