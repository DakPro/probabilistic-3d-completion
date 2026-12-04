"""1D convolutional U-Net over the ordered slot axis (DoSs denoiser; Ho et al. 2020 U-Net transposed to 1D).

Generic: the token dimension is ``in_ch`` (23 for flex tokens, 15 for std tokens). All choices are
[unspecified] in the paper (std-diffusion PLAN 2):
    stem conv k=3 -> base; per level n_res ResBlocks (GroupNorm(8) + SiLU + Conv1d k=3, FiLM-add of the time
    embedding, dropout), self-attention (heads) at ``attn_levels`` and in the middle, stride-2 conv down /
    nearest-upsample + conv up, skip concatenation, zero-initialised output conv. Sinusoidal time embedding
    (t_emb=64) -> MLP -> t_dim=256.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], -1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, ch), ch)


def _zero(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, t_dim: int, dropout: float):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv1d(cin, cout, 3, padding=1)
        self.t = nn.Linear(t_dim, cout)
        self.n2, self.drop = _gn(cout), nn.Dropout(dropout)
        self.c2 = _zero(nn.Conv1d(cout, cout, 3, padding=1))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return self.skip(x) + h


class Attn(nn.Module):
    def __init__(self, ch: int, heads: int):
        super().__init__()
        self.norm = _gn(ch)
        self.qkv = nn.Conv1d(ch, 3 * ch, 1)
        self.out = _zero(nn.Conv1d(ch, ch, 1))
        self.heads = heads

    def forward(self, x):
        B, C, L = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, L).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.out(h.transpose(-1, -2).reshape(B, C, L))


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c = nn.Conv1d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.c(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c = nn.Conv1d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet1D(nn.Module):
    """forward(x (B,K,in_ch), t (B,)) -> eps_hat (B,K,in_ch). K must be divisible by 2**(len(mults)-1)."""

    def __init__(self, in_ch: int = 15, base: int = 64, mults=(1, 2, 4), n_res: int = 2, attn_levels=(1, 2),
                 heads: int = 4, dropout: float = 0.1, t_dim: int = 256, t_emb: int = 64, head_norm: bool = True):
        super().__init__()
        self.in_ch, self.mults, self.t_emb_dim = in_ch, tuple(mults), t_emb
        self.config = dict(in_ch=in_ch, base=base, mults=list(mults), n_res=n_res, attn_levels=list(attn_levels),
                           heads=heads, dropout=dropout, t_dim=t_dim, t_emb=t_emb, head_norm=head_norm)
        self.temb = nn.Sequential(nn.Linear(t_emb, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.stem = nn.Conv1d(in_ch, base, 3, padding=1)
        chans = [base * m for m in mults]
        self.down = nn.ModuleList()
        skips = [base]
        ch = base
        for i, c in enumerate(chans):
            for _ in range(n_res):
                blk = nn.ModuleList([ResBlock(ch, c, t_dim, dropout)])
                if i in attn_levels:
                    blk.append(Attn(c, heads))
                self.down.append(blk)
                ch = c
                skips.append(ch)
            if i < len(chans) - 1:
                self.down.append(nn.ModuleList([Down(ch)]))
                skips.append(ch)
        self.mid = nn.ModuleList([ResBlock(ch, ch, t_dim, dropout), Attn(ch, heads), ResBlock(ch, ch, t_dim, dropout)])
        self.up = nn.ModuleList()
        for i in reversed(range(len(chans))):
            c = chans[i]
            for _ in range(n_res + 1):
                blk = nn.ModuleList([ResBlock(ch + skips.pop(), c, t_dim, dropout)])
                if i in attn_levels:
                    blk.append(Attn(c, heads))
                self.up.append(blk)
                ch = c
            if i > 0:
                self.up.append(nn.ModuleList([Up(ch)]))
        # head_norm=False drops the GroupNorm of the output head (see README: with K=16 slots a group holds only
        # 64 entries, GN removes each sample's scale and the head cannot reproduce eps ~ x_t at high t exactly)
        self.out = nn.Sequential(_gn(ch) if head_norm else nn.Identity(), nn.SiLU(),
                                 _zero(nn.Conv1d(ch, in_ch, 3, padding=1)))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        assert D == self.in_ch, (D, self.in_ch)
        assert K % (2 ** (len(self.mults) - 1)) == 0, f"K={K} must be divisible by {2 ** (len(self.mults) - 1)}"
        temb = self.temb(timestep_embedding(t, self.t_emb_dim))
        h = self.stem(x.transpose(1, 2))
        hs = [h]
        for blk in self.down:
            if isinstance(blk[0], Down):
                h = blk[0](h)
            else:
                h = blk[0](h, temb)
                for m in blk[1:]:
                    h = m(h)
            hs.append(h)
        h = self.mid[0](h, temb)
        h = self.mid[1](h)
        h = self.mid[2](h, temb)
        for blk in self.up:
            if isinstance(blk[0], Up):
                h = blk[0](h)
            else:
                h = blk[0](torch.cat([h, hs.pop()], 1), temb)
                for m in blk[1:]:
                    h = m(h)
        return self.out(h).transpose(1, 2)


def build(cfg_model, in_ch: int) -> UNet1D:
    g = (lambda k, d: cfg_model.get(k, d)) if hasattr(cfg_model, "get") else (lambda k, d: getattr(cfg_model, k, d))
    return UNet1D(in_ch=in_ch, base=int(g("base", 64)), mults=tuple(g("mults", (1, 2, 4))), n_res=int(g("n_res", 2)),
                  attn_levels=tuple(g("attn_levels", (1, 2))), heads=int(g("heads", 4)),
                  dropout=float(g("dropout", 0.1)), t_dim=int(g("t_dim", 256)), t_emb=int(g("t_emb", 64)),
                  head_norm=bool(g("head_norm", True)))


build_unet = build          # std-diffusion name


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
