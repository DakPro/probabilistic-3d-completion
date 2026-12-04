"""TokenCodec: SuperFlex param dicts <-> (B, K_max, D) token tensors (PLAN 2.2; std-diffusion PLAN 1-2).

Default layout (23 dims, DoSs Eq. 6 extended):  [t 3 | r6 6 | a 3 | eps 2 | tau 2 | b 6 | e 1]
    t      translation (raw)
    r6     first two columns of R (Zhou et al.)              ablation: Euler ZYX (3)
    a, eps raw; clamped at decode (a >= 1e-3, eps in [0.1, 1.9])
    tau    taper (kx, ky), raw in (-1, 1); clamp +-0.999       ablation F5: atanh(tau)
    b      bending per axis j in (z, x, y): k_j s_j (cos a_j, sin a_j), s_j = semi-axis along the bend axis
                                                              ablations F1: raw (k, a); F2: k (cos a, sin a)
    e      existence {0, 1}, tau_e = 0.5, not normalised      ablation: +-1; A0: no e channel
Slots are sorted by decreasing volume (key ``order``), padded with zero rows to K_max; the geometric channels are
z-scored with statistics over VALID slots of the train set; padding rows stay exactly zero after normalisation.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch

from . import geometry as G

ORDERS = ("volume_flex", "volume_mesh", "volume_sq", "y", "random", "native")


class TokenCodec:
    def __init__(self, K_max: int = 16, rotation: str = "6d", bend_enc: str = "ks", taper_enc: str = "raw",
                 existence: bool = True, exist_pm1: bool = False, normalize: bool = True,
                 order: str = "volume_flex", order_seed: int = 0, min_std: float = 1e-6, tie_rel: float = 1e-6):
        assert rotation in ("6d", "euler") and bend_enc in ("ks", "k", "raw") and taper_enc in ("raw", "atanh")
        assert order in ORDERS, order
        self.K_max, self.rotation, self.bend_enc, self.taper_enc = int(K_max), rotation, bend_enc, taper_enc
        self.existence, self.exist_pm1, self.normalize = bool(existence), bool(exist_pm1), bool(normalize)
        self.order, self.order_seed, self.min_std, self.tie_rel = order, int(order_seed), float(min_std), float(tie_rel)
        layout = [("t", 3), ("rot", 6 if rotation == "6d" else 3), ("a", 3), ("eps", 2), ("tau", 2), ("b", 6)]
        if self.existence:
            layout.append(("e", 1))
        self.slices: Dict[str, slice] = {}
        i = 0
        for name, d in layout:
            self.slices[name] = slice(i, i + d)
            i += d
        self.dim = i
        self.n_geo = self.dim - (1 if self.existence else 0)          # geometric channels come first
        self.mean = torch.zeros(self.dim, dtype=torch.float64)
        self.std = torch.ones(self.dim, dtype=torch.float64)
        self.fitted = False

    # ------------------------------------------------------------------ config
    @classmethod
    def from_cfg(cls, cfg) -> "TokenCodec":
        g = (lambda k, d: cfg.get(k, d)) if hasattr(cfg, "get") else (lambda k, d: getattr(cfg, k, d))
        return cls(K_max=g("K_max", 16), rotation=g("rotation", "6d"), bend_enc=g("bend_enc", "ks"),
                   taper_enc=g("taper_enc", "raw"), existence=g("existence", True), exist_pm1=g("exist_pm1", False),
                   normalize=g("normalize", True), order=g("order", "volume_flex"), order_seed=g("order_seed", 0),
                   min_std=g("min_std", 1e-6))

    def config(self) -> dict:
        return dict(K_max=self.K_max, rotation=self.rotation, bend_enc=self.bend_enc, taper_enc=self.taper_enc,
                    existence=self.existence, exist_pm1=self.exist_pm1, normalize=self.normalize, order=self.order,
                    order_seed=self.order_seed, min_std=self.min_std, tie_rel=self.tie_rel)

    def state_dict(self) -> dict:
        return {"config": self.config(), "mean": self.mean.clone(), "std": self.std.clone(), "fitted": self.fitted}

    @classmethod
    def from_state_dict(cls, d: dict) -> "TokenCodec":
        c = cls(**d["config"])
        c.mean = torch.as_tensor(d["mean"], dtype=torch.float64)
        c.std = torch.as_tensor(d["std"], dtype=torch.float64)
        c.fitted = bool(d.get("fitted", True))
        return c

    @property
    def e_on(self) -> float:
        return 1.0

    @property
    def e_off(self) -> float:
        return -1.0 if self.exist_pm1 else 0.0

    @property
    def e_thr(self) -> float:
        return 0.0 if self.exist_pm1 else 0.5

    # ------------------------------------------------------------------ raw (unnormalised, native slot order)
    def encode_raw(self, p: dict) -> torch.Tensor:
        """(B,P,D) raw tokens in native slot order (dtype of p['scale'])."""
        q = G.outdict(p)
        s = q["scale"]
        B, P = s.shape[:2]
        R = q["rotate"]
        rot = G.rot6d_from_mat(R) if self.rotation == "6d" else G.euler_zyx_from_mat(R)
        tau = q["tapering"].to(s)
        if self.taper_enc == "atanh":
            tau = torch.atanh(tau.clamp(-G.TAPER_MAX, G.TAPER_MAX))
        k, al = q["bending_k"].to(s), q["bending_a"].to(s)
        if self.bend_enc == "raw":
            b = torch.stack([k, G.wrap_angle(al)], -1).reshape(B, P, 6)
        else:
            mag = k * G.bend_axis_scale(s) if self.bend_enc == "ks" else k
            b = torch.stack([mag * torch.cos(al), mag * torch.sin(al)], -1).reshape(B, P, 6)
        parts = [q["trans"].to(s), rot.to(s), s, q["shape"].to(s), tau, b]
        if self.existence:
            act = G.active_mask(q).to(s.dtype)[..., None]
            parts.append(act * self.e_on + (1 - act) * self.e_off)
        return torch.cat(parts, -1)

    def decode_raw(self, raw: torch.Tensor) -> dict:
        """(B,K,D) raw tokens -> param dict (clamped to SuperFlex's valid ranges)."""
        sl = self.slices
        t = raw[..., sl["t"]]
        R = G.mat_from_rot6d(raw[..., sl["rot"]]) if self.rotation == "6d" else G.mat_from_euler_zyx(raw[..., sl["rot"]])
        a = raw[..., sl["a"]].clamp_min(G.SCALE_MIN)
        eps = raw[..., sl["eps"]].clamp(G.SHAPE_LO, G.SHAPE_HI)
        tau = raw[..., sl["tau"]]
        tau = torch.tanh(tau) if self.taper_enc == "atanh" else tau
        tau = tau.clamp(-G.TAPER_MAX, G.TAPER_MAX)
        b = raw[..., sl["b"]].reshape(*raw.shape[:-1], 3, 2)
        if self.bend_enc == "raw":
            k, al = b[..., 0].clamp_min(0), G.wrap_angle(b[..., 1])
        else:
            mag = torch.sqrt((b ** 2).sum(-1))
            small = mag == 0
            al = torch.atan2(torch.where(small, torch.zeros_like(b[..., 1]), b[..., 1]),
                             torch.where(small, torch.ones_like(b[..., 0]), b[..., 0]))
            k = mag / G.bend_axis_scale(a) if self.bend_enc == "ks" else mag
        k = torch.where(k < G.K_SKIP, torch.zeros_like(k), k)          # = |b| < 1e-3 s for 'ks'
        k = torch.minimum(k, G.K_FRAC / G.bend_min_radius(a, tau))
        if self.existence:
            ex = (raw[..., sl["e"]] > self.e_thr).to(raw.dtype)
        else:
            ex = torch.ones_like(raw[..., :1])
        return {"trans": t, "rotate": R, "scale": a, "shape": eps, "tapering": tau, "bending_k": k,
                "bending_a": al, "exist": ex}

    # ------------------------------------------------------------------ ordering
    def order_keys(self, p: dict, keys: Optional[torch.Tensor] = None, generator=None) -> torch.Tensor:
        """(B,P) sort key, larger first ('y' is negated so that ascending t_y comes first)."""
        q = G.outdict(p)
        if self.order == "volume_flex":
            return G.params_flex_volume(q)
        if self.order == "volume_sq":
            return G.params_sq_volume(q)
        if self.order == "volume_mesh":
            return keys.to(torch.float64) if keys is not None else G.mesh_volume(q)
        if self.order == "y":
            return -q["trans"][..., 1].to(torch.float64)
        if self.order == "random":
            B, P = q["scale"].shape[:2]
            return torch.rand(B, P, generator=generator, dtype=torch.float64)
        return None

    def permutation(self, p: dict, keys: Optional[torch.Tensor] = None, generator=None) -> torch.Tensor:
        """(B,P) slot permutation: valid slots by decreasing key, then invalid slots. 'native' keeps the slots.
        Tie-breaking (PLAN 2.3): stable sort on the key rounded to 1e-6 relative, ties by ascending t_y."""
        q = G.outdict(p)
        B, P = q["scale"].shape[:2]
        if self.order == "native":
            return torch.arange(P).expand(B, P).clone()
        act = G.active_mask(q).cpu()
        key = self.order_keys(q, keys, generator).cpu().to(torch.float64)
        ty = q["trans"][..., 1].cpu().to(torch.float64)
        if self.order.startswith("volume"):
            qk = torch.round(torch.log(key.clamp_min(1e-30)) / self.tie_rel)
        else:
            qk = key
        qk = torch.where(act, qk, torch.full_like(qk, -float("inf")))
        o1 = torch.sort(ty, dim=1, stable=True).indices                        # secondary: ascending t_y
        o2 = torch.sort(-qk.gather(1, o1), dim=1, stable=True).indices         # primary: decreasing key
        return o1.gather(1, o2)

    # ------------------------------------------------------------------ normalisation
    def fit(self, p: dict) -> "TokenCodec":
        """z-score statistics of the geometric channels over valid slots (float64)."""
        raw = self.encode_raw(G.to_torch(p, torch.float64))
        act = G.active_mask(G.to_torch(p, torch.float64))
        vals = raw[act][:, :self.n_geo]
        if self.normalize:
            self.mean[:self.n_geo] = vals.mean(0)
            self.std[:self.n_geo] = vals.std(0).clamp_min(self.min_std)
        self.fitted = True
        return self

    def normalize_raw(self, raw: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        m, s = self.mean.to(raw), self.std.to(raw)
        tok = raw.clone()
        g = (raw[..., :self.n_geo] - m[:self.n_geo]) / s[:self.n_geo]
        tok[..., :self.n_geo] = torch.where(act[..., None], g, torch.zeros_like(g))
        return tok

    def unnormalize(self, tok: torch.Tensor) -> torch.Tensor:
        m, s = self.mean.to(tok), self.std.to(tok)
        raw = tok.clone()
        raw[..., :self.n_geo] = tok[..., :self.n_geo] * s[:self.n_geo] + m[:self.n_geo]
        return raw

    # ------------------------------------------------------------------ public API
    def encode(self, p: dict, keys: Optional[torch.Tensor] = None, generator=None, return_perm: bool = False):
        """param dict (B,P,...) -> tokens (B, K_max, D) float32 (float64 if p is float64): sorted, normalised,
        padded. ``keys``: precomputed order key (e.g. cached mesh volumes, (B,P))."""
        q = G.outdict(p)
        s = q["scale"]
        dt = s.dtype if s.dtype in (torch.float32, torch.float64) else torch.float32
        q = G.to_torch(q, dt)
        B, P = q["scale"].shape[:2]
        assert P <= self.K_max, (P, self.K_max)
        perm = self.permutation(q, keys, generator).to(q["scale"].device)
        raw = self.encode_raw(q)
        act = G.active_mask(q)
        raw = raw.gather(1, perm[..., None].expand(-1, -1, self.dim))
        act = act.gather(1, perm)
        if not self.existence:                                    # A0: pad with copies of existing primitives
            raw, act = self._fill_with_copies(raw, act, generator)
        tok = self.normalize_raw(raw, act)
        if P < self.K_max:
            pad = tok.new_zeros(B, self.K_max - P, self.dim)
            if self.existence:
                pad[..., self.slices["e"]] = self.e_off
            tok = torch.cat([tok, pad], 1)
            if not self.existence:
                tok, _ = self._fill_with_copies(tok, torch.cat([act, act.new_zeros(B, self.K_max - P)], 1),
                                                generator)
        return (tok, perm) if return_perm else tok

    def _fill_with_copies(self, raw, act, generator):
        """Replace inactive rows by copies of random active rows, then shuffle (A0 ablation)."""
        B, K, D = raw.shape
        out = raw.clone()
        g = generator
        for b in range(B):
            idx = torch.nonzero(act[b]).flatten()
            if len(idx) == 0:
                continue
            miss = torch.nonzero(~act[b]).flatten()
            if len(miss):
                pick = idx[torch.randint(0, len(idx), (len(miss),), generator=g)]
                out[b, miss] = raw[b, pick]
            out[b] = out[b, torch.randperm(K, generator=g)]
        return out, torch.ones_like(act)

    def decode(self, tok: torch.Tensor, dedupe_tol: float = 1e-2) -> dict:
        """tokens (B,K,D) -> param dict (exist binarised at tau_e). Without an existence channel (A0) every slot is
        a primitive and near-duplicate slots (normalised L2 < dedupe_tol) are dropped."""
        raw = self.unnormalize(tok)
        p = self.decode_raw(raw)
        if not self.existence:
            ex = torch.ones(tok.shape[:2], dtype=torch.bool, device=tok.device)
            d = torch.cdist(tok, tok)
            K = tok.shape[1]
            tri = torch.triu(torch.ones(K, K, dtype=torch.bool, device=tok.device), 1)
            dup = ((d < dedupe_tol * math.sqrt(self.dim)) & tri[None]).any(1)   # j duplicates some i < j
            ex = ex & ~dup
            p["exist"] = ex.to(tok.dtype)[..., None]
        return p

    def valid_mask(self, tok: torch.Tensor) -> torch.Tensor:
        if not self.existence:
            return torch.ones(tok.shape[:2], dtype=torch.bool, device=tok.device)
        return tok[..., self.slices["e"]].squeeze(-1) > self.e_thr

    def channel_names(self) -> list:
        names = []
        for n, sl in self.slices.items():
            d = sl.stop - sl.start
            names += [n] if d == 1 else [f"{n}{i}" for i in range(d)]
        return names


def near_ties(keys: torch.Tensor, perm: torch.Tensor, act: torch.Tensor, rel: float = 0.01) -> dict:
    """Adjacent valid slot pairs (in sorted order) whose keys differ by < rel (relative). keys/act (B,P)."""
    ks = keys.gather(1, perm)
    a = act.gather(1, perm)
    pair = a[:, 1:] & a[:, :-1]
    close = ((ks[:, :-1] - ks[:, 1:]).abs() / ks[:, :-1].abs().clamp_min(1e-30) < rel) & pair
    return {"pairs": int(pair.sum()), "close_pairs": int(close.sum()),
            "objects_with_close_pair": int(close.any(1).sum()), "objects": int(keys.shape[0]), "rel": rel}
