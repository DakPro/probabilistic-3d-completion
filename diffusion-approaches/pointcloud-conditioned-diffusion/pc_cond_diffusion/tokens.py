"""Superquadric parameters <-> 23-dim slot tokens, frame transforms, differentiable geometry, Chamfer.

Outdict convention (the eval / SuperFlex keys), batch B, P = 16 primitive slots:
    scale (B,P,3) half-extents | shape (B,P,2) exponents e1,e2 | rotate (B,P,3,3) local->world | trans (B,P,3)
    exist (B,P,1) | tapering (B,P,2) (kx, ky) | bending_k (B,P,3), bending_a (B,P,3), channel order (z, x, y)
The pseudo-GT npz stores `bending` interleaved (k_z, a_z, k_x, a_x, k_y, a_y) (superflex predictions_handler).

Token layout:
    0-2 log scale | 3-4 exponents | 5-7 translation | 8-13 rot6d (first two columns of R) | 14-15 tapering |
    16-21 bending k*s_axis*(cos a, sin a) for axes (z, x, y) | 22 exist in {-1, +1} (not standardised)
Normalisation: (raw - median) / max(1.4826 MAD, min_std) over active slots; inactive slots have zero geometry
(= the channel median) and exist = -1.

Ported from dan-diffusion (git show HEAD:dan-diffusion/model/superquadric.py): rot6d, bend_min_radius,
bend_forward/inverse, surface_points, sdf, volume, and the codec's bending / exist encodings.
"""
import csv
import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

TOKEN_DIM = 23
K_SLOTS = 16
SL = {"logscale": slice(0, 3), "shape": slice(3, 5), "trans": slice(5, 8), "rot6": slice(8, 14),
      "taper": slice(14, 16), "bend": slice(16, 22), "exist": slice(22, 23)}
GROUPS = {"size": (0, 3), "shape": (3, 5), "pose": (5, 14), "deform": (14, 22), "exist": (22, 23)}
EVAL_KEYS = ("scale", "shape", "rotate", "trans", "exist", "tapering", "bending_k", "bending_a")
SHAPE_LO, SHAPE_HI = 0.1, 1.9
TAPER_MAX = 0.999
_EPS = 1e-6
_K_MIN = 1e-3


# =========================================================================== pseudo-GT I/O
def load_pseudo_gt(npz, metrics_csv=None, category: Optional[str] = "03001627", iou_thr: Optional[float] = 0.8):
    """Rows of a pseudo-GT npz for one category with fit IoU >= iou_thr (selected by csv row index and
    `category`, never through a name->row dict: some chair ids are also filed as tables).

    Returns {names, scale, exponents, translation, rotation, exist, tapering, bending, rows, iou} (numpy).
    """
    d = np.load(str(npz), allow_pickle=True)
    n = len(d["names"])
    keep = np.ones(n, dtype=bool)
    iou = np.full(n, np.nan)
    if metrics_csv is None:
        metrics_csv = str(npz).replace(".npz", "_metrics.csv")
    try:
        with open(metrics_csv) as f:
            for r in csv.DictReader(f):
                i = int(r["index"])
                iou[i] = float(r["iou"])
                if category is not None and str(r["category"]) != str(category):
                    keep[i] = False
    except FileNotFoundError:
        if category is not None or iou_thr is not None:
            raise
    if iou_thr is not None:
        keep &= iou >= iou_thr
    rows = np.nonzero(keep)[0]
    out = {k: d[k][rows] for k in d.files}
    out["rows"], out["iou"] = rows, iou[rows]
    return out


def npz_rows_to_outdict(d, idx=None, device="cpu", dtype=torch.float32) -> Dict[str, torch.Tensor]:
    """Pseudo-GT arrays (load_pseudo_gt / np.load) -> outdict with the eval keys."""
    sel = (lambda a: a) if idx is None else (lambda a: a[idx])
    t = lambda a: torch.as_tensor(np.asarray(sel(a)), dtype=dtype, device=device)
    bend = t(d["bending"])
    ex = t(d["exist"])
    return {"scale": t(d["scale"]), "shape": t(d["exponents"]), "rotate": t(d["rotation"]),
            "trans": t(d["translation"]), "exist": ex if ex.dim() == 3 else ex[..., None],
            "tapering": t(d["tapering"]), "bending_k": bend[..., 0::2].contiguous(),
            "bending_a": bend[..., 1::2].contiguous()}


def gt_keys_to_outdict(d, bend_scale=None) -> Dict[str, torch.Tensor]:
    """`gt_*` keys of a CachedShapeNet item/batch -> outdict. `bend_scale` (B,) or float multiplies bending_k:
    the cache builder moves scale/trans into the partial frame but leaves bending_k in the ONet frame
    (superflex/data/dataloader.py:_add_occupancy_and_gt), so the correct partial-frame k is k * s."""
    bend = d["gt_bending"].float()
    k = bend[..., 0::2].contiguous()
    if bend_scale is not None:
        bs = torch.as_tensor(bend_scale, dtype=k.dtype, device=k.device)
        k = k * (bs.reshape(*bs.shape, *([1] * (k.dim() - bs.dim()))) if bs.dim() else bs)
    ex = d["gt_exist"].float()
    return {"scale": d["gt_scale"].float(), "shape": d["gt_shape"].float(), "rotate": d["gt_rotate"].float(),
            "trans": d["gt_trans"].float(), "exist": ex if ex.shape[-1] == 1 else ex[..., None],
            "tapering": d["gt_tapering"].float(), "bending_k": k, "bending_a": bend[..., 1::2].contiguous()}


def index_outdict(p, idx):
    return {k: v[idx] for k, v in p.items()}


def cat_outdicts(ps):
    return {k: torch.cat([p[k] for p in ps], 0) for k in ps[0]}


# =========================================================================== rotations / frames
def mat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 6): first two columns."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def rot6d_to_mat(d6: torch.Tensor) -> torch.Tensor:
    """(..., 6) -> (..., 3, 3) proper rotation by Gram-Schmidt (columns b1, b2, b3)."""
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    a2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(a2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def polar_rotation(M: torch.Tensor) -> torch.Tensor:
    """Closest rotation to M (..., 3, 3) (polar factor via SVD, det fixed to +1)."""
    U, _, Vh = torch.linalg.svd(M.float() if M.dtype == torch.float16 else M)
    d = torch.det(U @ Vh).sign()
    D = torch.ones_like(U[..., 0, :])
    D[..., -1] = d
    return (U * D[..., None, :]) @ Vh


def yaw_matrix(theta: torch.Tensor) -> torch.Tensor:
    """Rotations about the ONet up axis (y). theta (B,) -> (B,3,3)."""
    c, s = torch.cos(theta), torch.sin(theta)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1),
                        torch.stack([-s, z, c], -1)], -2)


def transform_params(p, mu=None, s=None, A=None):
    """Map an outdict through x' = (A x - mu) / s.

    A (B,3,3) or (3,3): optional linear augmentation (yaw times anisotropic scale). For each primitive
    M = A R; the new rotation is the polar factor of M and the half-extents scale by its column norms (exact
    when the primitive's axes are aligned with the scaling axes, which holds for most chair parts; a close
    approximation otherwise). Bending curvature scales by 1 / (stretch of the bending axis).
    mu (B,3), s (B,) or scalars: normalisation (normalize_points semantics): trans=(t-mu)/s, scale/=s, k*=s.
    """
    out = dict(p)
    R, t, a = p["rotate"], p["trans"], p["scale"]
    bk = p.get("bending_k")
    if A is not None:
        A = A.to(t)
        Ab = A[:, None] if A.dim() == 3 else A
        M = Ab @ R
        c = M.norm(dim=-2)                                  # column norms (B,P,3)
        out["rotate"] = polar_rotation(M).to(R.dtype)
        out["trans"] = (Ab @ t[..., None])[..., 0]
        out["scale"] = a * c
        if bk is not None:
            out["bending_k"] = bk / c[..., [2, 0, 1]]
        t, a, bk = out["trans"], out["scale"], out.get("bending_k")
    if mu is not None or s is not None:
        mu = torch.zeros(3, dtype=t.dtype, device=t.device) if mu is None else torch.as_tensor(mu).to(t)
        s = torch.ones((), dtype=t.dtype, device=t.device) if s is None else torch.as_tensor(s).to(t)
        mu_b = mu[:, None, :] if mu.dim() == 2 else mu
        s_b = s.reshape(-1, 1, 1) if s.dim() == 1 else s
        out["trans"] = (t - mu_b) / s_b
        out["scale"] = a / s_b
        if bk is not None:
            out["bending_k"] = bk * s_b
    return out


def transform_points(x, mu=None, s=None, A=None):
    """Same map as transform_params for points (B,N,3)."""
    if A is not None:
        A = A.to(x)
        x = x @ (A.transpose(-1, -2) if A.dim() == 3 else A.T)
    if mu is not None:
        mu = torch.as_tensor(mu).to(x)
        x = x - (mu[:, None, :] if mu.dim() == 2 else mu)
    if s is not None:
        s = torch.as_tensor(s).to(x)
        x = x / (s.reshape(-1, 1, 1) if s.dim() == 1 else s)
    return x


# =========================================================================== geometry (Dan's port)
def bend_min_radius(scale: torch.Tensor, taper: torch.Tensor) -> torch.Tensor:
    """SuperFlex's lower bound on the bending radius (heads.bending_k_activation), order (z, x, y)."""
    sx, sy, sz = scale[..., 0:1], scale[..., 1:2], scale[..., 2:3]
    sx_e = sx * (1 + taper[..., 0:1].abs())
    sy_e = sy * (1 + taper[..., 1:2].abs())
    thickness = torch.cat([torch.maximum(sy_e, sz), torch.maximum(sx_e, sz), torch.maximum(sx_e, sy_e)], -1)
    loop = torch.cat([sx_e, sy_e, sz], dim=-1) / math.pi
    r = torch.maximum(thickness, loop)
    return torch.cat([r[..., 2:3], r[..., 0:1], r[..., 1:2]], dim=-1)


def _uvw(x, y, z, axis):
    return (x, y, z) if axis == "z" else ((y, z, x) if axis == "x" else (z, x, y))


def _xyz(u, v, w, axis):
    return (u, v, w) if axis == "z" else ((w, u, v) if axis == "x" else (v, w, u))


def bend_forward(x, y, z, k, alpha, axis):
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
    u, v, w = _uvw(x, y, z, axis)
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    rp = u * ca + v * sa
    active = k.abs() >= _K_MIN
    ks = torch.where(active, k, torch.full_like(k, _K_MIN))
    inv = 1.0 / ks
    dd = inv - rp
    gamma = torch.atan2(w, dd)
    root = torch.sqrt(w * w + dd * dd)
    r = (rp * (2.0 * inv - rp) - w * w) / (inv + root)
    d = rp - r
    u2 = torch.where(active, u - d * ca, u)
    v2 = torch.where(active, v - d * sa, v)
    w2 = torch.where(active, gamma / ks, w)
    return _xyz(u2, v2, w2, axis)


def _fexp(x, p):
    return torch.sign(x) * x.abs().clamp_min(1e-9).pow(p)


def _spow(base, p, max_val=1e4):
    logb = torch.log(base.abs().clamp_min(_EPS))
    return torch.exp((p * logb).clamp(max=math.log(max_val)))


def grid_angles(n_eta=24, n_omega=48, device="cpu", dtype=torch.float32):
    eta = torch.linspace(-math.pi / 2 + 1e-3, math.pi / 2 - 1e-3, n_eta, device=device, dtype=dtype)
    omg = torch.linspace(-math.pi, math.pi, n_omega + 1, device=device, dtype=dtype)[:-1]
    ee, oo = torch.meshgrid(eta, omg, indexing="ij")
    return ee.reshape(1, 1, -1), oo.reshape(1, 1, -1)


def surface_points(p, n_eta=24, n_omega=48, etas=None, omegas=None) -> torch.Tensor:
    """Differentiable surface samples on a fixed (eta, omega) grid -> (B,P,G,3), G = n_eta * n_omega.
    Same deformation order as superflex.loss.utils.parametric_to_points_extended (taper, bend y, x, z, rigid)."""
    s, e = p["scale"], p["shape"]
    if etas is None:
        etas, omegas = grid_angles(n_eta, n_omega, s.device, s.dtype)
    a1, a2, a3 = s[..., 0:1], s[..., 1:2], s[..., 2:3]
    e1, e2 = e[..., 0:1], e[..., 1:2]
    ce, se_ = torch.cos(etas), torch.sin(etas)
    co, so = torch.cos(omegas), torch.sin(omegas)
    x = a1 * _fexp(ce, e1) * _fexp(co, e2)
    y = a2 * _fexp(ce, e1) * _fexp(so, e2)
    z = a3 * _fexp(se_, e1)
    if "tapering" in p:
        tp = p["tapering"]
        zn = z / a3
        x = x * (1.0 + tp[..., 0:1] * zn)
        y = y * (1.0 + tp[..., 1:2] * zn)
    if "bending_k" in p:
        bk, ba = p["bending_k"], p["bending_a"]
        for axis, i in (("y", 2), ("x", 1), ("z", 0)):
            x, y, z = bend_forward(x, y, z, bk[..., i:i + 1], ba[..., i:i + 1], axis)
    pts = torch.stack([x, y, z], dim=-1)
    return torch.einsum("bpij,bpnj->bpni", p["rotate"], pts) + p["trans"][:, :, None, :]


def sdf(points, p) -> torch.Tensor:
    """Approximate signed distance of points (B,M,3) to each primitive -> (B,P,M) (SuperFlex construction)."""
    scale, shape = p["scale"], p["shape"]
    d = points[:, None, :, :] - p["trans"][:, :, None, :]
    X = torch.einsum("bpji,bpmj->bpmi", p["rotate"], d)
    x, y, z = (torch.where(X[..., i] >= 0, 1.0, -1.0).to(X) * X[..., i].abs().clamp_min(_EPS) for i in range(3))
    r0 = torch.sqrt(x * x + y * y + z * z)
    sx, sy, sz = (scale[..., i:i + 1] for i in range(3))
    e1, e2 = shape[..., 0:1], shape[..., 1:2]
    if "bending_k" in p:
        bk, ba = p["bending_k"], p["bending_a"]
        for axis, i in (("z", 0), ("x", 1), ("y", 2)):
            x, y, z = bend_inverse(x, y, z, bk[..., i:i + 1], ba[..., i:i + 1], axis)
    if "tapering" in p:
        tp = p["tapering"]
        fx = tp[..., 0:1] * z / sz + 1.0
        fy = tp[..., 1:2] * z / sz + 1.0
        fx = torch.where(fx >= 0, 1.0, -1.0).to(fx) * fx.abs().clamp_min(_EPS)
        fy = torch.where(fy >= 0, 1.0, -1.0).to(fy) * fy.abs().clamp_min(_EPS)
        x, y = x / fx, y / fy
    t1, t2, t3 = _spow(x / sx, 2.0 / e2), _spow(y / sy, 2.0 / e2), _spow(z / sz, 2.0 / e1)
    inner = _spow((t1 + t2).clamp_min(_EPS), e2 / e1)
    f = _spow((inner + t3).clamp_min(_EPS), -e1 / 2.0)
    return r0 * (1.0 - f)


def occupancy(points, p, thr=0.5) -> torch.Tensor:
    """Union occupancy of the active primitives at points (B,M,3) -> (B,M) bool."""
    s = sdf(points, p)
    act = p["exist"].reshape(s.shape[0], -1) > thr
    return ((s < 0) & act[:, :, None]).any(1)


def volume(scale: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    lb = lambda a, b: torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    e1, e2 = shape[..., 0], shape[..., 1]
    return torch.exp(math.log(2.0) + torch.log(scale).sum(-1) + torch.log(e1) + torch.log(e2)
                     + lb(e1 / 2 + 1, e1) + lb(e2 / 2, e2 / 2))


# =========================================================================== symmetry canonicalisation
def _flip(axis, dtype, device):
    d = {"x": (1., -1., -1.), "y": (-1., 1., -1.), "z": (-1., -1., 1.)}[axis]
    return torch.diag(torch.tensor(d, dtype=dtype, device=device))


def apply_flip(p, axis: str, sel: torch.Tensor):
    """Re-express the primitives where `sel` (B,P) is True in a local frame rotated by pi about `axis`.
    z: exact for every primitive (taper unchanged; a_z -> a_z + pi, a_x -> pi - a_x, a_y -> -a_y).
    x / y: exact only for rigid primitives (callers must restrict `sel` to those)."""
    out = dict(p)
    Fm = _flip(axis, p["rotate"].dtype, p["rotate"].device)
    m = sel[..., None, None]
    out["rotate"] = torch.where(m, p["rotate"] @ Fm, p["rotate"])
    if axis == "z" and "bending_a" in p:
        a = p["bending_a"]
        na = torch.stack([a[..., 0] + math.pi, math.pi - a[..., 1], -a[..., 2]], -1)
        out["bending_a"] = torch.where(sel[..., None], torch.remainder(na + math.pi, 2 * math.pi) - math.pi, a)
    return out


def slot_mean_rotations(p) -> torch.Tensor:
    """Chordal mean rotation per slot over active primitives -> (P,3,3)."""
    act = (p["exist"][..., 0] > 0.5).to(p["rotate"].dtype)
    M = (p["rotate"] * act[..., None, None]).sum(0)
    return polar_rotation(M + 1e-9 * torch.eye(3, dtype=M.dtype, device=M.device))


def canonicalize_flips(p, ref_R: torch.Tensor, rigid_tol: float = 1e-3):
    """Pick, per primitive, the exact symmetry-equivalent local frame closest (chordal) to the slot's reference
    rotation ref_R (P,3,3). Group: {I, Rz(pi)} always; {Rx(pi), Ry(pi)} too for rigid primitives."""
    R = p["rotate"]
    rigid = (p["tapering"].abs().amax(-1) < rigid_tol) & ((p["bending_k"] * p["scale"][..., [2, 0, 1]]).abs()
                                                           .amax(-1) < rigid_tol)
    ref = ref_R.to(R)[None]
    best = (R * ref).sum((-1, -2))                          # trace(R^T ref): larger = closer
    choice = torch.zeros(R.shape[:2], dtype=torch.long, device=R.device)
    for c, axis in enumerate(("z", "x", "y"), start=1):
        score = ((R @ _flip(axis, R.dtype, R.device)) * ref).sum((-1, -2))
        ok = score > best + 1e-9
        if axis != "z":
            ok = ok & rigid
        best = torch.where(ok, score, best)
        choice = torch.where(ok, torch.full_like(choice, c), choice)
    out = p
    for c, axis in enumerate(("z", "x", "y"), start=1):
        out = apply_flip(out, axis, choice == c)
    return out


@torch.no_grad()
def flip_report(p) -> Dict[str, list]:
    """Per-slot fraction of active primitives whose local frame is closer to the slot mean after a pi flip
    about local z (a bimodality measure) and active rate per slot."""
    ref = slot_mean_rotations(p)
    R = p["rotate"]
    act = p["exist"][..., 0] > 0.5
    d0 = (R * ref[None]).sum((-1, -2))
    dz = ((R @ _flip("z", R.dtype, R.device)) * ref[None]).sum((-1, -2))
    flipped = (dz > d0) & act
    n = act.sum(0).clamp_min(1)
    return {"flip_frac": (flipped.sum(0) / n).tolist(), "active_rate": act.float().mean(0).tolist()}


# =========================================================================== codec
def raw_tokens(p) -> torch.Tensor:
    """Outdict -> un-normalised tokens (B,P,23) in the token layout above. exist -> {-1,+1} by exist > 0.5."""
    scale = p["scale"]
    B, P = scale.shape[:2]
    tap = p.get("tapering", scale.new_zeros(B, P, 2))
    bk = p.get("bending_k", scale.new_zeros(B, P, 3))
    ba = p.get("bending_a", scale.new_zeros(B, P, 3))
    mag = bk * scale[..., [2, 0, 1]]
    bvec = torch.stack([mag * torch.cos(ba), mag * torch.sin(ba)], -1).reshape(B, P, 6)
    ex = p.get("exist", scale.new_ones(B, P, 1)).reshape(B, P)
    ex = (ex > 0.5).to(scale.dtype) * 2.0 - 1.0
    return torch.cat([torch.log(scale.clamp_min(1e-8)), p["shape"], p["trans"], mat_to_rot6d(p["rotate"]),
                      tap, bvec, ex[..., None]], -1)


class TokenCodec:
    """Outdicts <-> normalised token matrices (B,16,23). Robust per-channel stats over active slots.

    Slots keep SuperFlex's query order (the slot reader ties query i to slot i).
    flip_ref (P,3,3) or None: canonicalise pi-flips toward per-slot reference rotations.
    spread: 'mad_wstd' (default: max(1.4826 MAD, winsorised std)) or 'mad' (pure MAD).
    """

    def __init__(self, K=K_SLOTS, min_std=0.1, q=0.001, margin=0.1, spread="mad_wstd"):
        self.K, self.min_std, self.q, self.margin = K, min_std, q, margin
        self.spread_kind = spread
        self.center = torch.zeros(TOKEN_DIM)
        self.spread = torch.ones(TOKEN_DIM)
        self.lo = torch.full((TOKEN_DIM,), -1e4)
        self.hi = torch.full((TOKEN_DIM,), 1e4)
        self.lo[22], self.hi[22] = -1.0, 1.0
        self.flip_ref = None
        self.fitted = False

    # ---------------------------------------------------------------- fit
    def prepare(self, p):
        if self.flip_ref is not None:
            p = canonicalize_flips(p, self.flip_ref)
        return p

    def ordered_raw(self, p) -> torch.Tensor:
        return raw_tokens(self.prepare(p))

    def fit(self, raw_active: torch.Tensor) -> "TokenCodec":
        """raw_active (n,23): raw tokens of active slots (ordered_raw rows with exist > 0)."""
        v = raw_active.double().cpu()
        if v.shape[0] > 2_000_000:
            v = v[torch.randperm(v.shape[0])[:2_000_000]]
        med = v.median(0).values
        mad = (v - med).abs().median(0).values * 1.4826
        qlo = torch.quantile(v, self.q, dim=0)
        qhi = torch.quantile(v, 1 - self.q, dim=0)
        if self.spread_kind == "mad":
            spread = mad
        else:   # 'mad_wstd': MAD degenerates on multimodal channels (rot6d entries near 0 / +-1, slot-dependent
            #     translations), so floor it with the std of the values winsorised at the [q, 1-q] quantiles
            wstd = torch.minimum(torch.maximum(v, qlo), qhi).std(0)
            spread = torch.maximum(mad, wstd)
        spread = spread.clamp_min(self.min_std)
        m = self.margin * (qhi - qlo)
        lo, hi = qlo - m, qhi + m
        lo[8:14], hi[8:14] = lo[8:14].clamp_min(-1.0), hi[8:14].clamp_max(1.0)
        med[22], spread[22], lo[22], hi[22] = 0.0, 1.0, -1.0, 1.0
        self.center, self.spread, self.lo, self.hi = med.float(), spread.float(), lo.float(), hi.float()
        self.fitted = True
        return self

    # ---------------------------------------------------------------- encode / decode
    def encode(self, p) -> torch.Tensor:
        raw = self.ordered_raw(p)
        act = raw[..., 22:23] > 0
        tok = (raw - self.center.to(raw)) / self.spread.to(raw)
        tok = torch.where(act, tok, torch.zeros_like(tok))
        tok[..., 22] = raw[..., 22]
        return tok

    def bounds(self, device=None, dtype=torch.float32):
        lo = (self.lo - self.center) / self.spread
        hi = (self.hi - self.center) / self.spread
        lo[22], hi[22] = -1.0, 1.0
        return lo.to(device=device, dtype=dtype), hi.to(device=device, dtype=dtype)

    def decode(self, tok: torch.Tensor, clip: bool = True) -> Dict[str, torch.Tensor]:
        """Normalised tokens (B,K,23) -> outdict (eval keys + exist_prob). Differentiable in tok."""
        raw = tok * self.spread.to(tok) + self.center.to(tok)
        if clip:
            raw = torch.maximum(torch.minimum(raw, self.hi.to(tok)), self.lo.to(tok))
        e = tok[..., 22]
        scale = torch.exp(raw[..., 0:3])
        shape = raw[..., 3:5].clamp(SHAPE_LO, SHAPE_HI)
        taper = raw[..., 14:16].clamp(-TAPER_MAX, TAPER_MAX)
        bvec = raw[..., 16:22].reshape(*raw.shape[:-1], 3, 2)
        mag = torch.sqrt((bvec ** 2).sum(-1) + 1e-30)
        alpha = torch.atan2(bvec[..., 1], bvec[..., 0])
        k = mag / scale[..., [2, 0, 1]]
        k = torch.minimum(k, 1.0 / bend_min_radius(scale, taper))
        return {"scale": scale, "shape": shape, "rotate": rot6d_to_mat(raw[..., 8:14]), "trans": raw[..., 5:8],
                "exist": (e > 0).to(tok.dtype)[..., None], "tapering": taper, "bending_k": k, "bending_a": alpha,
                "exist_prob": ((e + 1.0) / 2.0).clamp(0, 1)[..., None]}

    # ---------------------------------------------------------------- persistence
    def state_dict(self):
        return {"K": self.K, "min_std": self.min_std, "q": self.q, "margin": self.margin, "sort": "native",
                "spread_kind": self.spread_kind,
                "center": self.center.clone(), "spread": self.spread.clone(), "lo": self.lo.clone(),
                "hi": self.hi.clone(), "flip_ref": None if self.flip_ref is None else self.flip_ref.clone()}

    @classmethod
    def from_state_dict(cls, d) -> "TokenCodec":
        if d.get("sort", "native") != "native":
            raise ValueError(f"codec slot order {d['sort']!r}: only SuperFlex's native order is supported")
        c = cls(K=d["K"], min_std=d["min_std"], q=d["q"], margin=d["margin"],
                spread=d.get("spread_kind", "mad_wstd"))
        c.center, c.spread = d["center"].float(), d["spread"].float()
        c.lo, c.hi = d["lo"].float(), d["hi"].float()
        c.flip_ref = d.get("flip_ref")
        c.fitted = True
        return c

    def save(self, path):
        import os
        os.makedirs(os.path.dirname(os.path.abspath(str(path))), exist_ok=True)
        torch.save(self.state_dict(), str(path))

    @classmethod
    def load(cls, path) -> "TokenCodec":
        return cls.from_state_dict(torch.load(str(path), map_location="cpu", weights_only=False))


# =========================================================================== checks
@torch.no_grad()
def roundtrip_check(p, codec: TokenCodec, n_query=2048, use_superflex_sdf=False, seed=0) -> Dict[str, float]:
    """encode -> decode in float64; max |delta sdf| over active primitives at points near their surfaces,
    plus max errors of rotation / exist. Exact up to clipping (decode(clip=False) here)."""
    p = {k: v.double() for k, v in p.items()}
    if codec.flip_ref is not None:
        raise ValueError("roundtrip_check compares slot-by-slot: use a codec without flips")
    tok = codec.encode(p)
    q = codec.decode(tok, clip=False)
    q = {k: v for k, v in q.items() if k in EVAL_KEYS}
    g = torch.Generator().manual_seed(seed)
    surf = surface_points(p, 16, 32)
    B, P, G, _ = surf.shape
    idx = torch.randint(0, P * G, (B, n_query), generator=g)
    pts = torch.gather(surf.reshape(B, P * G, 3), 1, idx[..., None].expand(-1, -1, 3))
    pts = pts + 0.02 * torch.randn(pts.shape, generator=g, dtype=pts.dtype)
    if use_superflex_sdf:
        from superflex.loss.utils import sdf_batch
        s0, s1 = sdf_batch(pts, p), sdf_batch(pts, q)
    else:
        s0, s1 = sdf(pts, p), sdf(pts, q)
    a2 = p["exist"][..., 0] > 0.5
    act = a2[:, :, None].expand_as(s0)
    dsdf = (s0 - s1).abs()[act]
    occ0 = ((s0 < 0) & act).any(1)
    occ1 = ((s1 < 0) & act).any(1)
    dk = ((p["bending_k"] - q["bending_k"]).abs() / p["bending_k"].abs().clamp_min(1e-12))[a2]
    return {"max_dsdf": float(dsdf.max()), "mean_dsdf": float(dsdf.mean()),
            "max_drot": float((p["rotate"] - q["rotate"]).abs()[a2].max()),
            "max_rel_dk": float(dk.max()),
            "max_dtrans": float((p["trans"] - q["trans"]).abs()[a2].max()),
            "exist_mismatch": int(((p["exist"] > 0.5) != (q["exist"] > 0.5)).sum()),
            "occ_agree": float((occ0 == occ1).double().mean())}


# =========================================================================== Chamfer
def _nn_dist(a, b, b_pen=None):
    """For each point of a (B,N,3): min over b (B,M,3) of ||a-b|| (+ b_pen (B,M))."""
    d = torch.cdist(a, b)
    if b_pen is not None:
        d = d + b_pen[:, None, :]
    return d.min(-1).values


def one_sided(a, b, wb=None, penalty=1.0, wa=None):
    """Mean over a of the distance to the nearest b. wb (B,M) in [0,1] soft-weights b's points (a point of weight
    0 is pushed `penalty` away). wa (B,N) optionally weights the mean over a. Returns (B,)."""
    d = _nn_dist(a, b, None if wb is None else penalty * (1.0 - wb.to(a)))
    if wa is None:
        return d.mean(-1)
    wa = wa.to(a)
    return (d * wa).sum(-1) / wa.sum(-1).clamp_min(1e-6)


def chamfer(a, b, wa=None, penalty=1.0):
    """Symmetric Chamfer-L1 (mean Euclidean NN distance, eval convention) between a (B,N,3) and b (B,M,3).
    wa (B,N) soft weights of a's points (e.g. existence of the primitive they come from). Returns (B,)."""
    return 0.5 * (one_sided(a, b, wa=wa) + one_sided(b, a, wb=wa, penalty=penalty))
