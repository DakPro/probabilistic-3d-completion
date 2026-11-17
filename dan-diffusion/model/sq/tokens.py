"""Encoding of SuperFlex primitives into the K x 23 "object matrix" that the diffusion model denoises.

Token layout (D = 23), one row per primitive slot:

    [ t(3) | r6(6) | log a(3) | eps(2) | tau(2) | b_z(2) b_x(2) b_y(2) | e(1) ]

* t        translation (world / dataset frame)
* r6       first two columns of the rotation matrix (continuous 6D representation)
* log a    log of the half-extents
* eps      superquadric exponents (SuperFlex range 0.1 .. 1.9)
* tau      tapering (kx, ky), |tau| < 1
* b_*      bending as a 2-vector  k * s_axis * (cos alpha, sin alpha)  for axes (z, x, y).
           k*s_axis is dimensionless, and the vector form removes the periodicity of alpha and its
           undefined value when k ~ 0.  Decoded as k = |b| / s_axis, alpha = atan2(b2, b1).
* e        existence in {-1, +1}. Empty slots are all-zero rows with e = -1.

All channels except `e` are standardised with statistics of the *existing* training slots.
Slots are ordered by decreasing (undeformed) volume, as in DoS; empty slots come last.
"""
import math
from typing import Dict, Optional

import numpy as np
import torch

from .geometry import bend_min_radius
from .rotation import matrix_to_rot6d, rot6d_to_matrix
from .volume import sq_volume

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
            _to_t(p["trans"]), matrix_to_rot6d(_to_t(p["rotate"])), torch.log(scale),
            _to_t(p["shape"]), tap, bvec, ex.unsqueeze(-1),
        ], dim=-1)

    @staticmethod
    def volumes(p: Dict[str, torch.Tensor]) -> torch.Tensor:
        return sq_volume(_to_t(p["scale"]), _to_t(p["shape"]))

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
        R = rot6d_to_matrix(raw[..., 3:9])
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
