"""Denoiser A: 1D convolutional U-Net along the slot axis (DoS architecture; sizes are ours).

(B, K, D) tokens are treated as a length-K sequence with D channels. Lengths K -> K/2 -> K/4 (16 -> 8 -> 4),
widths base * (1, 2, 4), two residual blocks per level (GroupNorm, SiLU, kernel 3, zero padding), the embedding
(time [+ class] [+ global partial-view vector]) applied as a scale/shift in every block, self-attention at the two
coarsest levels and, when a partial view is given, cross-attention to its tokens at the same levels.
"""
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .conditioning import Conditioner
from .embed import Attention


def _gn(c):
    return nn.GroupNorm(min(32, c // 4), c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv1d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)
        self.n2, self.c2 = _gn(cout), nn.Conv1d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)

    def forward(self, x, emb):
        h = self.c1(torch.nn.functional.silu(self.n1(x)))
        s, b = self.emb(torch.nn.functional.silu(emb))[..., None].chunk(2, dim=1)
        h = self.n2(h) * (1 + s) + b
        h = self.c2(self.drop(torch.nn.functional.silu(h)))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, c, heads, ctx_dim=None):
        super().__init__()
        self.n1, self.sa = nn.LayerNorm(c), Attention(c, heads)
        self.ca = None
        if ctx_dim is not None:
            self.n2, self.ca = nn.LayerNorm(c), Attention(c, heads, ctx_dim)
        nn.init.zeros_(self.sa.o.weight); nn.init.zeros_(self.sa.o.bias)
        if self.ca is not None:
            nn.init.zeros_(self.ca.o.weight); nn.init.zeros_(self.ca.o.bias)

    def forward(self, x, ctx=None, mask=None):                  # x (B,C,L)
        h = x.transpose(1, 2)
        h = h + self.sa(self.n1(h))
        if self.ca is not None and ctx is not None:
            h = h + self.ca(self.n2(h), ctx, mask)
        return h.transpose(1, 2)


class UNet1D(nn.Module):
    def __init__(self, token_dim: int = 23, K: int = 16, base: int = 128, mults: Sequence[int] = (1, 2, 4),
                 blocks: int = 2, attn_levels: Sequence[int] = (1, 2), heads: int = 4, emb_dim: int = 512,
                 dropout: float = 0.0, n_classes: int = 0, use_points: bool = False, ctx_dim: int = 256,
                 point_cfg: Optional[dict] = None):
        super().__init__()
        assert K % (2 ** (len(mults) - 1)) == 0, "K must be divisible by 2^(levels-1)"
        self.cond = Conditioner(emb_dim, n_classes, use_points, ctx_dim, point_cfg)
        cdim = ctx_dim if use_points else None
        self.inp = nn.Conv1d(token_dim, base, 3, padding=1)
        self.down = nn.ModuleList()
        chans, c = [base], base
        for lvl, m in enumerate(mults):
            for _ in range(blocks):
                mods = nn.ModuleList([ResBlock(c, base * m, emb_dim, dropout)])
                c = base * m
                if lvl in attn_levels:
                    mods.append(AttnBlock(c, heads, cdim))
                self.down.append(mods)
                chans.append(c)
            if lvl < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv1d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, emb_dim, dropout), AttnBlock(c, heads, cdim),
                                  ResBlock(c, c, emb_dim, dropout)])
        self.up = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(mults))):
            for i in range(blocks + 1):
                mods = nn.ModuleList([ResBlock(c + chans.pop(), base * m, emb_dim, dropout)])
                c = base * m
                if lvl in attn_levels:
                    mods.append(AttnBlock(c, heads, cdim))
                if lvl > 0 and i == blocks:
                    mods.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    mods.append(nn.Conv1d(c, c, 3, padding=1))
                self.up.append(mods)
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv1d(c, token_dim, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def _run(mods, h, emb, ctx, mask):
        for mod in mods:
            if isinstance(mod, ResBlock):
                h = mod(h, emb)
            elif isinstance(mod, AttnBlock):
                h = mod(h, ctx, mask)
            else:
                h = mod(h)
        return h

    def forward(self, x, t, cond=None):
        emb, ctx, mask = self.cond(t, cond)
        h = self.inp(x.transpose(1, 2))
        hs = [h]
        for mods in self.down:
            h = self._run(mods, h, emb, ctx, mask)
            hs.append(h)
        h = self._run(self.mid, h, emb, ctx, mask)
        for mods in self.up:
            h = self._run(mods, torch.cat([h, hs.pop()], 1), emb, ctx, mask)
        return self.out(h).transpose(1, 2)
