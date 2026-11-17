"""Denoiser B (ablation): transformer over the K slot tokens, DiT-style adaLN-Zero conditioning on the embedding,
learned slot-position embeddings, and cross-attention to the partial-view tokens when given."""
from typing import Optional

import torch
import torch.nn as nn

from .conditioning import Conditioner
from .embed import Attention, mlp


class Block(nn.Module):
    def __init__(self, d, heads, emb_dim, ctx_dim=None, mlp_ratio=4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.sa = Attention(d, heads)
        self.ca = Attention(d, heads, ctx_dim) if ctx_dim is not None else None
        self.nc = nn.LayerNorm(d) if ctx_dim is not None else None
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.ff = mlp([d, int(d * mlp_ratio), d], act=nn.GELU)
        self.ada = nn.Linear(emb_dim, 6 * d)
        nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)

    def forward(self, x, emb, ctx=None, mask=None):
        s1, b1, g1, s2, b2, g2 = self.ada(nn.functional.silu(emb))[:, None].chunk(6, -1)
        x = x + g1 * self.sa(self.n1(x) * (1 + s1) + b1)
        if self.ca is not None and ctx is not None:
            x = x + self.ca(self.nc(x), ctx, mask)
        return x + g2 * self.ff(self.n2(x) * (1 + s2) + b2)


class SlotTransformer(nn.Module):
    def __init__(self, token_dim: int = 23, K: int = 16, dim: int = 256, depth: int = 8, heads: int = 8,
                 emb_dim: int = 512, n_classes: int = 0, use_points: bool = False, ctx_dim: int = 256,
                 point_cfg: Optional[dict] = None):
        super().__init__()
        self.cond = Conditioner(emb_dim, n_classes, use_points, ctx_dim, point_cfg)
        self.inp = nn.Linear(token_dim, dim)
        self.pos = nn.Parameter(torch.randn(1, K, dim) * 0.02)
        cdim = ctx_dim if use_points else None
        self.blocks = nn.ModuleList([Block(dim, heads, emb_dim, cdim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada = nn.Linear(emb_dim, 2 * dim)
        self.out = nn.Linear(dim, token_dim)
        for m in (self.ada, self.out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, t, cond=None):
        emb, ctx, mask = self.cond(t, cond)
        h = self.inp(x) + self.pos[:, : x.shape[1]]
        for blk in self.blocks:
            h = blk(h, emb, ctx, mask)
        s, b = self.ada(nn.functional.silu(emb))[:, None].chunk(2, -1)
        return self.out(self.norm(h) * (1 + s) + b)
