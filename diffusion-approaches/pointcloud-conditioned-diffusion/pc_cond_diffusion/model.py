"""Networks: point encoder (frozen SuperFlex PVCNN), slot reader (robust SuperFlex's decoder), conditioner
(time + CFG null notes) and the 1D U-Net denoiser over the 16 primitive slots.

The SlotReader reads the scan once with SuperFlex's 16 per-slot queries into notes (B,16,notes_dim) that are
concatenated to x_t along channels. The U-Net has no cross-attention and emb carries only the timestep.

Ported / adapted from dan-diffusion (git show HEAD:dan-diffusion/model/nets/*): timestep_embedding, mlp, Attention,
Conditioner (CFG null masking), UNet1D.
"""
import math
from contextlib import nullcontext
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import SF_ROOT, resolve, use_superflex
from .tokens import K_SLOTS, TOKEN_DIM


# =========================================================================== building blocks
def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def mlp(dims, act=nn.SiLU, last_act=False, dropout=0.0):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            layers.append(act())
            if dropout and i < len(dims) - 2:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class Attention(nn.Module):
    """Multi-head self-attention via scaled_dot_product_attention. fp32=True computes the attention itself in
    float32 (T4 fp16 safety); the projections still run under autocast."""

    def __init__(self, dim: int, heads: int = 8, fp32: bool = True):
        super().__init__()
        self.h, self.fp32 = heads, fp32
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x):
        B, L, C = x.shape
        q = self.q(x).reshape(B, L, self.h, C // self.h).transpose(1, 2)
        k, v = self.kv(x).reshape(B, L, 2, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        dt = q.dtype
        if self.fp32:
            q, k, v = q.float(), k.float(), v.float()
        y = F.scaled_dot_product_attention(q, k, v).to(dt)
        return self.o(y.transpose(1, 2).reshape(B, L, C))


# =========================================================================== point encoder
def load_superflex_encoder(sf_cfg, sf_ckpt=None):
    """SuperFlex StackedPVConv built from a SuperFlex config.yaml (`superflex.point_encoder`), with weights
    `point_encoder.*` of `model_state_dict` from sf_ckpt (paths relative to latent-variable-superflex)."""
    use_superflex()
    from omegaconf import OmegaConf
    from superflex.models.point_encoder import StackedPVConv
    cfg = OmegaConf.load(str(resolve(sf_cfg, SF_ROOT)))
    enc = StackedPVConv(cfg.superflex.point_encoder)
    if sf_ckpt:
        ck = torch.load(str(resolve(sf_ckpt, SF_ROOT)), map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck)
        sd = {k[len("point_encoder."):]: v for k, v in sd.items() if k.startswith("point_encoder.")}
        enc.load_state_dict(sd, strict=True)
    return enc, int(cfg.superflex.point_encoder.l3.out_channels)


class PointEncoder(nn.Module):
    """x_in (B,N,3) -> per-point features (B,N,C) from SuperFlex's PVCNN.

    kind: 'pvcnn' (frozen) or 'pvcnn_ft' (frozen, then unfrozen by the trainer at model.encoder.unfreeze_step).
    A custom per-point encoder (B,N,3)->(B,N,C) can be passed as `point_encoder`, e.g. a light stub for CPU tests."""

    def __init__(self, kind="pvcnn", sf_cfg="checkpoints/robust/config.yaml", sf_ckpt="checkpoints/robust/ckpt.pt",
                 point_encoder: Optional[nn.Module] = None, load_pretrained: bool = True):
        super().__init__()
        if kind not in ("pvcnn", "pvcnn_ft"):
            raise ValueError(f"unknown encoder kind {kind!r} (pvcnn | pvcnn_ft)")
        self.kind = kind
        if point_encoder is not None:
            self.feat = point_encoder
        else:
            self.feat, _ = load_superflex_encoder(sf_cfg, sf_ckpt if load_pretrained else None)
        self.frozen = False
        self.set_frozen(True)

    def set_frozen(self, frozen: bool):
        self.frozen = frozen
        for p in self.feat.parameters():
            p.requires_grad_(not frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.feat.eval()
        return self

    def point_features(self, pts):
        """Per-point encoder features (B,N,C) (no gradient while frozen)."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            return self.feat(pts)

    forward = point_features


# =========================================================================== slot reader
def sinusoidal_positions(n: int, d: int) -> torch.Tensor:
    """(n,d) table, the same formula as superflex.models.decoder.SinusoidalPositionalEncoding (built on the CPU
    here: SuperFlex's own class hard-codes device='cuda')."""
    pe = torch.zeros(n, d)
    position = torch.arange(0, n, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def load_superflex_decoder(sf_cfg, sf_ckpt=None, dropout: float = 0.1):
    """SuperFlex's decoder layer as a plain nn.TransformerDecoderLayer (post-norm, ReLU), weights
    `layers.layers.0.*` of `model_state_dict` from sf_ckpt. SuperFlex applies this one layer n_layers times
    (the state dict lists it once per application, with identical tensors).

    Returns (layer, meta) with meta = {d, n_layers, n_queries}."""
    use_superflex()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(str(resolve(sf_cfg, SF_ROOT))).superflex
    dc = cfg.decoder
    if dc.get("pos_encoding_type", "sinusoidal") != "sinusoidal":
        raise ValueError(f"SlotReader needs sinusoidal query positions, got {dc.pos_encoding_type!r}")
    if dc.get("masked_attention", False) or dc.get("swapped_attention", False):
        raise ValueError("SlotReader supports masked_attention=false, swapped_attention=false only")
    if getattr(cfg, "latent", None):
        raise ValueError("SlotReader expects a deterministic SuperFlex config (no `latent`)")
    d = int(cfg.point_encoder.l3.out_channels)
    layer = nn.TransformerDecoderLayer(d, int(dc.n_heads), int(dc.dim_feedforward), dropout=dropout,
                                       batch_first=True)
    meta = {"d": d, "n_layers": int(dc.n_layers), "n_queries": int(dc.n_queries)}
    if sf_ckpt:
        ck = torch.load(str(resolve(sf_ckpt, SF_ROOT)), map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck)
        pre = "layers.layers.0."
        sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        layer.load_state_dict(sub, strict=True)
        for i in range(1, meta["n_layers"]):                     # shared weights: every copy must be identical
            pi = f"layers.layers.{i}."
            for k, v in sub.items():
                if pi + k in sd and not torch.equal(sd[pi + k], v):
                    raise ValueError(f"{sf_ckpt}: decoder layer {i} differs from layer 0 at {k}")
    return layer, meta


class SlotReader(nn.Module):
    """Reads the scan once into per-slot notes (B,K,out_dim): row i is about primitive slot i.

    Robust SuperFlex's decoder (one TransformerDecoderLayer applied n_layers times with shared weights) on its
    fixed sinusoidal queries, memory = per-point PVCNN features (B,N,128). All 17 queries run through the layers
    (the 17th takes part in self-attention, as in SuperFlex); its output row is dropped.
    Then notes = Linear(LayerNorm(read)) -> out_dim."""

    def __init__(self, out_dim=64, K=K_SLOTS, sf_cfg="checkpoints/robust/config.yaml",
                 sf_ckpt="checkpoints/robust/ckpt.pt", load_pretrained=True, attn_fp32=True, freeze=False):
        super().__init__()
        self.K, self.fp32 = K, attn_fp32
        self.layer, meta = load_superflex_decoder(sf_cfg, sf_ckpt if load_pretrained else None)
        if meta["n_queries"] != K:
            raise ValueError(f"SuperFlex has {meta['n_queries']} queries, the denoiser {K} slots")
        self.n_layers, d = meta["n_layers"], meta["d"]
        self.register_buffer("queries", sinusoidal_positions(K + 1, d), persistent=False)   # (K+1,d)
        self.read_dim = d
        # TODO: this LayerNorm is redundant. SuperFlex's decoder layer is post-norm, so its output is already
        # LayerNorm(.) with affine (gamma3, beta3), and that affine is absorbed exactly by self.proj. Removing it
        # changes the state dict (256 params), so existing checkpoints would no longer load strictly: do it with a
        # retrain.
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out_dim)
        self.out_dim = out_dim
        self.frozen = False
        if freeze:
            self.set_frozen(True)

    def pretrained_parameters(self):
        """Parameters loaded from SuperFlex (trained at reader_lr_mult x lr, or frozen)."""
        return list(self.layer.parameters())

    def set_frozen(self, frozen: bool):
        self.frozen = frozen
        for p in self.pretrained_parameters():
            p.requires_grad_(not frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.layer.eval()                     # frozen = SuperFlex's eval behaviour (no dropout)
        return self

    def read(self, memory):
        """Per-point features -> (B,K,read_dim), before the norm and projection (SuperFlex's refined primitive
        queries, the input of its heads)."""
        B = memory.shape[0]
        ac = torch.autocast(memory.device.type, enabled=False) if self.fp32 else nullcontext()
        with ac:
            mem = memory.float() if self.fp32 else memory
            q = self.queries.to(mem.dtype)[None].expand(B, -1, -1)
            for _ in range(self.n_layers):
                q = self.layer(q, mem)
        return q[:, :-1]

    def forward(self, memory):
        return self.proj(self.norm(self.read(memory)))


# =========================================================================== conditioner
class Conditioner(nn.Module):
    """(t, cond) -> emb (B,E), notes (B,K,n).

    cond: {'points': (B,N,3)} or pre-encoded {'notes'} (from `encode`), plus 'drop' (B,) bool for CFG. A dropped
    (or missing) condition uses the learned null notes. The notes do not depend on x_t or t, so sampling computes
    them once per batch of scans and reuses them for every step."""

    def __init__(self, emb_dim: int, points: PointEncoder, reader: SlotReader, t_dim: int = 128):
        super().__init__()
        self.t_dim = t_dim
        self.time = mlp([t_dim, emb_dim, emb_dim])
        self.points = points
        self.reader = reader
        self.notes_dim = reader.out_dim
        self.null_notes = nn.Parameter(torch.randn(1, reader.K, reader.out_dim) * 0.02)

    def encode(self, points) -> Dict[str, torch.Tensor]:
        return {"notes": self.reader(self.points.point_features(points))}

    def forward(self, t, cond=None):
        cond = cond or {}
        B = t.shape[0]
        emb = self.time(timestep_embedding(t, self.t_dim))
        drop = cond.get("drop")
        drop = torch.zeros(B, dtype=torch.bool, device=t.device) if drop is None else drop.to(t.device).bool()
        if "notes" not in cond and "points" in cond:
            cond = dict(cond, **self.encode(cond["points"]))
        null = self.null_notes.expand(B, -1, -1)
        if "notes" not in cond:                                                   # unconditional
            notes = null
        else:
            notes = cond["notes"]
            notes = torch.where(drop[:, None, None], null.to(notes.dtype), notes)
        return emb, notes


# =========================================================================== UNet1D denoiser
def _gn(c):
    return nn.GroupNorm(min(32, c // 4), c)


class _ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv1d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)
        self.n2, self.c2 = _gn(cout), nn.Conv1d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.emb(F.silu(emb))[..., None].chunk(2, dim=1)
        h = self.c2(self.drop(F.silu(self.n2(h) * (1 + s) + b)))
        return h + self.skip(x)


class _AttnBlock(nn.Module):
    """Self-attention over slots."""

    def __init__(self, c, heads, fp32=True):
        super().__init__()
        self.n1, self.sa = nn.LayerNorm(c), Attention(c, heads, fp32=fp32)
        nn.init.zeros_(self.sa.o.weight); nn.init.zeros_(self.sa.o.bias)

    def forward(self, x):
        h = x.transpose(1, 2)
        h = h + self.sa(self.n1(h))
        return h.transpose(1, 2)


class UNet1D(nn.Module):
    """1D U-Net along the slot axis (16 -> 8 -> 4), DoS-style, with self-attention at the coarse levels.
    forward(x_t (B,16,23), t (B,), cond) -> v_hat (B,16,23).

    The conditioner's slot notes (B,K,cond_ch) are concatenated to x_t along channels before the input conv."""

    def __init__(self, conditioner: Conditioner, token_dim=TOKEN_DIM, K=K_SLOTS, base=32, mults=(1, 2, 4),
                 blocks=2, attn_levels=(1, 2), heads=4, emb_dim=512, dropout=0.0, attn_fp32=True):
        super().__init__()
        assert K % (2 ** (len(mults) - 1)) == 0
        self.cond = conditioner
        self.cond_ch = cond_ch = conditioner.notes_dim
        self.inp = nn.Conv1d(token_dim + cond_ch, base, 3, padding=1)
        self.down = nn.ModuleList()
        chans, c = [base], base
        for lvl, m in enumerate(mults):
            for _ in range(blocks):
                mods = nn.ModuleList([_ResBlock(c, base * m, emb_dim, dropout)])
                c = base * m
                if lvl in attn_levels:
                    mods.append(_AttnBlock(c, heads, attn_fp32))
                self.down.append(mods)
                chans.append(c)
            if lvl < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv1d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
        self.mid = nn.ModuleList([_ResBlock(c, c, emb_dim, dropout), _AttnBlock(c, heads, attn_fp32),
                                  _ResBlock(c, c, emb_dim, dropout)])
        self.up = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(mults))):
            for i in range(blocks + 1):
                mods = nn.ModuleList([_ResBlock(c + chans.pop(), base * m, emb_dim, dropout)])
                c = base * m
                if lvl in attn_levels:
                    mods.append(_AttnBlock(c, heads, attn_fp32))
                if lvl > 0 and i == blocks:
                    mods.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    mods.append(nn.Conv1d(c, c, 3, padding=1))
                self.up.append(mods)
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv1d(c, token_dim, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def encode_cond(self, points):
        return self.cond.encode(points)

    @staticmethod
    def _run(mods, h, emb):
        for mod in mods:
            h = mod(h, emb) if isinstance(mod, _ResBlock) else mod(h)
        return h

    def forward(self, x, t, cond=None):
        emb, notes = self.cond(t, cond)
        x = torch.cat([x, notes.to(x.dtype)], -1)
        h = self.inp(x.transpose(1, 2))
        hs = [h]
        for mods in self.down:
            h = self._run(mods, h, emb)
            hs.append(h)
        h = self._run(self.mid, h, emb)
        for mods in self.up:
            h = self._run(mods, torch.cat([h, hs.pop()], 1), emb)
        return self.out(h).transpose(1, 2)


# =========================================================================== factory
def build_model(mcfg, load_pretrained: bool = True, point_encoder: Optional[nn.Module] = None):
    """cfg.model block -> UNet1D with its Conditioner (PointEncoder + SlotReader).

    model.encoder: kind (pvcnn | pvcnn_ft), sf_cfg, sf_ckpt (SuperFlex config / checkpoint for the PVCNN and the
    reader). model.cond: notes_dim (64), freeze_reader (false), reader_lr_mult (0.1, used by train.run).
    model.unet: base, mults, blocks, attn_levels, heads, dropout."""
    g = lambda c, k, d: c.get(k, d) if c is not None else d
    e = g(mcfg, "encoder", {}) or {}
    c = g(mcfg, "cond", {}) or {}
    u = g(mcfg, "unet", {}) or {}
    emb_dim = int(g(mcfg, "emb_dim", 512))
    fp32 = bool(g(mcfg, "attn_fp32", True))
    sf_cfg = g(e, "sf_cfg", "checkpoints/robust/config.yaml")
    sf_ckpt = g(e, "sf_ckpt", "checkpoints/robust/ckpt.pt")
    points = PointEncoder(kind=g(e, "kind", "pvcnn"), sf_cfg=sf_cfg, sf_ckpt=sf_ckpt, point_encoder=point_encoder,
                          load_pretrained=load_pretrained)
    reader = SlotReader(out_dim=int(g(c, "notes_dim", 64)), sf_cfg=sf_cfg, sf_ckpt=sf_ckpt,
                        load_pretrained=load_pretrained, attn_fp32=fp32, freeze=bool(g(c, "freeze_reader", False)))
    cond = Conditioner(emb_dim, points, reader)
    return UNet1D(cond, base=int(g(u, "base", 32)), mults=tuple(g(u, "mults", (1, 2, 4))),
                  blocks=int(g(u, "blocks", 2)), attn_levels=tuple(g(u, "attn_levels", (1, 2))),
                  heads=int(g(u, "heads", 4)), emb_dim=emb_dim, dropout=float(g(u, "dropout", 0.0)), attn_fp32=fp32)


def count_params(net):
    tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return {"trainable": tr, "total": sum(p.numel() for p in net.parameters())}
