"""Shared building blocks: timestep / Fourier embeddings and attention layers."""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of (B,) timesteps -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class FourierPos(nn.Module):
    """Fourier features of 3D positions in the dataset frame (objects within about +-0.5)."""

    def __init__(self, n_freq: int = 8, max_freq: float = 64.0):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(max_freq), n_freq)) * math.pi, persistent=False)
        self.out_dim = 3 + 6 * n_freq

    def forward(self, x):                       # (..., 3)
        a = x[..., None] * self.freqs           # (..., 3, F)
        return torch.cat([x, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], dim=-1)


def mlp(dims, act=nn.SiLU, last_act=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


class Attention(nn.Module):
    """Multi-head (self or cross) attention on (B, L, C) sequences, via scaled_dot_product_attention."""

    def __init__(self, dim: int, heads: int = 4, ctx_dim: Optional[int] = None):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(ctx_dim or dim, 2 * dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x, ctx=None, ctx_mask=None):
        ctx = x if ctx is None else ctx
        B, L, C = x.shape
        q = self.q(x).reshape(B, L, self.h, C // self.h).transpose(1, 2)
        k, v = self.kv(ctx).reshape(B, ctx.shape[1], 2, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        mask = None if ctx_mask is None else ctx_mask[:, None, None, :]          # True = attend
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, L, C))
