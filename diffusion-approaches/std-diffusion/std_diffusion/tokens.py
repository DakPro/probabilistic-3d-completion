"""TokenCodec: superquadric params <-> fixed-size token tensor (paper Eq. 6, §3.2).

Token per slot, in this order:  [ t (3) | r (6D: 6, or Euler ZYX: 3) | a (3) | eps (2) | e (1, optional) ]
  - standard:  15 dims  (t, r6, a, eps, e)
  - Euler (A0/A1 ablation): 12 dims;  no existence (A0): 14 / 11 dims.
Slots are sorted by the ordering key (default: decreasing closed-form volume, Eq. 2) and zero-padded to K_max.

Normalisation [unspecified in the paper beyond "normalised token dimensions"]: per-channel z-score of the
geometric channels, statistics over VALID slots of the train set; padding rows stay exactly 0 after
normalisation; e stays in {0, 1} (not normalised).  a and eps are stored raw (unconstrained) and clamped only
at decode (a >= 1e-3, eps in [0.1, 1.9]).
"""
from __future__ import annotations

import torch

from . import geometry as G

ORDERS = ("volume", "y", "random", "native")


def as_params(p: dict) -> dict:
    """Accept either a SuperFlex outdict-style dict (scale, shape, rotate, trans, exist) or a pseudo-GT npz-style
    dict (scale, exponents, rotation, translation, exist); return torch float64 outdict-style."""
    def T(x):
        return x.detach().double() if torch.is_tensor(x) else torch.as_tensor(x).double()
    if "rotate" in p:
        out = {k: T(p[k]) for k in ("scale", "shape", "rotate", "trans", "exist")}
    else:
        out = {"scale": T(p["scale"]), "shape": T(p["exponents"]), "rotate": T(p["rotation"]),
               "trans": T(p["translation"]), "exist": T(p["exist"])}
    out["exist"] = out["exist"].reshape(*out["scale"].shape[:2], 1)
    return out


class TokenCodec:
    def __init__(self, K_max: int = 16, rot: str = "6d", order: str = "volume", existence: bool = True,
                 normalize: bool = True, exist_values=(0.0, 1.0), seed: int = 0, tie_rel: float = 1e-6):
        assert rot in ("6d", "euler"), rot
        assert order in ORDERS, order
        self.K_max, self.rot, self.order, self.existence = int(K_max), rot, order, bool(existence)
        self.normalize = bool(normalize)
        self.exist_values = (float(exist_values[0]), float(exist_values[1]))
        self.seed, self.tie_rel = int(seed), float(tie_rel)
        self.mean = torch.zeros(self.geo_dim, dtype=torch.float64)
        self.std = torch.ones(self.geo_dim, dtype=torch.float64)
        self.fitted = False

    # ------------------------------------------------------------------ layout
    @property
    def rot_dim(self):
        return 6 if self.rot == "6d" else 3

    @property
    def geo_dim(self):
        return 3 + self.rot_dim + 3 + 2

    @property
    def token_dim(self):
        return self.geo_dim + (1 if self.existence else 0)

    @property
    def slices(self):
        r = self.rot_dim
        s = {"t": slice(0, 3), "r": slice(3, 3 + r), "a": slice(3 + r, 6 + r), "eps": slice(6 + r, 8 + r)}
        if self.existence:
            s["e"] = slice(8 + r, 9 + r)
        return s

    @property
    def tau_e(self):
        """Existence threshold: midpoint of the two existence values (0.5 for the paper's {0,1})."""
        return 0.5 * (self.exist_values[0] + self.exist_values[1])

    # ------------------------------------------------------------------ ordering
    def order_key(self, p: dict) -> torch.Tensor:
        """Per-slot sort permutation (N, K_src): valid slots first in the configured order, invalid last."""
        valid = p["exist"][..., 0] > 0.5
        N, K = valid.shape
        ty = p["trans"][..., 1]
        if self.order == "native":
            return torch.arange(K).expand(N, K).clone()
        if self.order == "volume":
            # descending volume; key rounded to tie_rel (relative), ties broken by ascending t_y
            lv = G.log_sq_volume(p["scale"], p["shape"])
            primary = -torch.round(lv / self.tie_rel) * self.tie_rel
        elif self.order == "y":
            primary = ty
        else:  # random (fixed per object via the codec seed) [unspecified]
            g = torch.Generator().manual_seed(self.seed)
            primary = torch.rand(N, K, generator=g, dtype=torch.float64)
        primary = torch.where(valid, primary, torch.full_like(primary, float("inf")))
        # lexicographic (primary, t_y): stable sort by secondary then by primary
        perm = torch.argsort(ty, dim=1, stable=True)
        perm = torch.gather(perm, 1, torch.argsort(torch.gather(primary, 1, perm), dim=1, stable=True))
        return perm

    def sort(self, params: dict) -> dict:
        """Params permuted into slot order (K_src slots, invalid last), without truncation or padding."""
        p = as_params(params)
        perm = self.order_key(p)
        return {k: _gather_slots(v, perm) for k, v in p.items()}

    # ------------------------------------------------------------------ raw tokens
    def _raw_rows(self, p: dict) -> torch.Tensor:
        r = G.rot6d_from_R(p["rotate"]) if self.rot == "6d" else G.euler_zyx_from_R(p["rotate"])
        return torch.cat([p["trans"], r, p["scale"], p["shape"]], dim=-1)

    def fit_stats(self, params: dict):
        p = as_params(params)
        rows = self._raw_rows(p)
        v = p["exist"][..., 0] > 0.5
        x = rows[v]
        if self.normalize:
            self.mean = x.mean(0)
            self.std = x.std(0).clamp_min(1e-6)
        self.fitted = True
        return self

    # ------------------------------------------------------------------ encode / decode
    def encode(self, params: dict, return_perm: bool = False, generator: torch.Generator | None = None):
        """params (N, K_src, ...) -> tokens (N, K_max, D) float32. Valid slots sorted, then zero rows."""
        p = as_params(params)
        N, K_src = p["scale"].shape[:2]
        perm = self.order_key(p)
        q = {k: _gather_slots(v, perm) for k, v in p.items()}
        valid = q["exist"][..., 0] > 0.5
        rows = self._raw_rows(q)
        if self.normalize:
            rows = (rows - self.mean) / self.std
        if not self.existence:
            return self._encode_no_existence(rows, valid, generator, perm, return_perm)
        # valid slots come first, so truncation to K_max (only if K_src > K_max) drops the last ones in order
        lo, hi = self.exist_values
        e = torch.where(valid, torch.tensor(hi, dtype=rows.dtype), torch.tensor(lo, dtype=rows.dtype))
        rows = torch.where(valid[..., None], rows, torch.zeros_like(rows))     # padding rows exactly 0
        tok = _fit_slots(torch.cat([rows, e[..., None]], dim=-1), self.K_max, fill=0.0)
        if K_src < self.K_max:
            tok[:, K_src:, -1] = lo
        tok = tok.float()
        return (tok, perm) if return_perm else tok

    def _encode_no_existence(self, rows, valid, generator, perm, return_perm):
        """A0: no existence channel. Valid prims are placed first (in the configured order) and the remaining
        slots are filled with copies of randomly chosen existing primitives [paper: 'pad with copies']."""
        N = rows.shape[0]
        g = generator or torch.Generator().manual_seed(self.seed)
        out = torch.zeros(N, self.K_max, rows.shape[-1], dtype=rows.dtype)
        for i in range(N):
            r = rows[i][valid[i]][: self.K_max]
            if r.shape[0] == 0:
                continue
            extra = self.K_max - r.shape[0]
            if extra > 0:
                r = torch.cat([r, r[torch.randint(0, r.shape[0], (extra,), generator=g)]])
            out[i] = r
        out = out.float()
        return (out, perm) if return_perm else out

    def decode(self, tokens: torch.Tensor) -> dict:
        """tokens (N, K, D) -> params dict (float32): scale, shape, rotate, trans, exist (N, K, 1) in {0, 1}."""
        x = tokens.double()
        s = self.slices
        geo = x[..., : self.geo_dim]
        if self.normalize:
            geo = geo * self.std + self.mean
        if self.existence:
            valid = x[..., s["e"]][..., 0] > self.tau_e
        else:
            valid = torch.ones(x.shape[:2], dtype=torch.bool)
        r = geo[..., s["r"]]
        R = G.R_from_rot6d(r) if self.rot == "6d" else G.R_from_euler_zyx(r)
        out = {"scale": geo[..., s["a"]].clamp_min(G.A_MIN), "shape": geo[..., s["eps"]].clamp(G.EPS_MIN, G.EPS_MAX),
               "rotate": R, "trans": geo[..., s["t"]], "exist": valid[..., None].double()}
        return {k: v.float() for k, v in out.items()}

    # ------------------------------------------------------------------ (de)serialisation
    def state_dict(self) -> dict:
        return {"K_max": self.K_max, "rot": self.rot, "order": self.order, "existence": self.existence,
                "normalize": self.normalize, "exist_values": list(self.exist_values), "seed": self.seed,
                "tie_rel": self.tie_rel, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "fitted": self.fitted}

    @classmethod
    def from_state(cls, d: dict) -> "TokenCodec":
        c = cls(K_max=d["K_max"], rot=d["rot"], order=d["order"], existence=d["existence"],
                normalize=d["normalize"], exist_values=d["exist_values"], seed=d["seed"], tie_rel=d["tie_rel"])
        c.mean = torch.tensor(d["mean"], dtype=torch.float64)
        c.std = torch.tensor(d["std"], dtype=torch.float64)
        c.fitted = d.get("fitted", True)
        return c

    @classmethod
    def from_cfg(cls, cfg) -> "TokenCodec":
        g = (lambda k, dflt: cfg.get(k, dflt)) if hasattr(cfg, "get") else (lambda k, dflt: getattr(cfg, k, dflt))
        return cls(K_max=g("K_max", 16), rot=g("rot", "6d"), order=g("order", "volume"),
                   existence=g("existence", True), normalize=g("normalize", True),
                   exist_values=tuple(g("exist_values", (0.0, 1.0))), seed=g("seed", 0))

    def clip_box(self, tokens: torch.Tensor, margin: float = 0.0):
        """Per-channel (lo, hi) of a token tensor (for optional x0 clipping during sampling)."""
        flat = tokens.reshape(-1, tokens.shape[-1])
        lo, hi = flat.min(0).values, flat.max(0).values
        w = (hi - lo) * margin
        return lo - w, hi + w

    def __repr__(self):
        return (f"TokenCodec(K_max={self.K_max}, rot={self.rot}, order={self.order}, existence={self.existence}, "
                f"normalize={self.normalize}, D={self.token_dim})")


def _gather_slots(v: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    idx = perm.reshape(*perm.shape, *([1] * (v.dim() - 2))).expand(*perm.shape, *v.shape[2:])
    return torch.gather(v, 1, idx)


def _fit_slots(tok: torch.Tensor, K_max: int, fill: float = 0.0) -> torch.Tensor:
    N, K, D = tok.shape
    if K >= K_max:
        return tok[:, :K_max]
    return torch.cat([tok, torch.full((N, K_max - K, D), fill, dtype=tok.dtype)], dim=1)


def adjacent_near_ties(params: dict, rel: float = 0.01) -> dict:
    """How many adjacent valid pairs in volume order differ by < rel in volume (a known weakness of volume
    ordering: near-ties swap slots under tiny parameter changes)."""
    p = as_params(params)
    codec = TokenCodec(order="volume")
    q = codec.sort(p)
    V = G.sq_volume(q["scale"], q["shape"])
    valid = q["exist"][..., 0] > 0.5
    pair_valid = valid[:, 1:] & valid[:, :-1]
    r = (V[:, :-1] - V[:, 1:]).abs() / V[:, :-1].clamp_min(1e-12)
    near = (r < rel) & pair_valid
    return {"pairs": int(pair_valid.sum()), "near_ties": int(near.sum()),
            "objects_with_near_tie": int(near.any(1).sum()), "objects": int(valid.shape[0]), "rel": rel}
