"""Transformer denoiser over the K primitive slots (adaptive-LayerNorm conditioning, DiT-style)."""
import torch
import torch.nn as nn

from .embeddings import ConditionEmbedder


def _modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(int(d * mlp_ratio), d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[1].weight)  # adaLN-Zero: every block starts as the identity
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        h = _modulate(self.n1(x), s1, sc1)
        x = x + g1[:, None] * self.attn(h, h, h, need_weights=False)[0]
        x = x + g2[:, None] * self.mlp(_modulate(self.n2(x), s2, sc2))
        return x


class SlotTransformer(nn.Module):
    """eps-predictor: (B, K, D) noisy tokens, (B,) timesteps [, (B,) class ids] -> (B, K, D)."""

    def __init__(self, token_dim: int, K: int, d_model: int = 256, depth: int = 6, heads: int = 8,
                 mlp_ratio: float = 4.0, dropout: float = 0.0, num_classes: int = 0):
        super().__init__()
        self.inp = nn.Linear(token_dim, d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, K, d_model) * 0.02)   # slots are volume-ordered
        self.cond = ConditionEmbedder(d_model, num_classes)
        self.blocks = nn.ModuleList([Block(d_model, heads, mlp_ratio, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.out = nn.Linear(d_model, token_dim)
        for m in (self.ada_out[1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, t, cls=None):
        c = self.cond(t, cls)
        h = self.inp(x) + self.slot_emb
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.ada_out(c).chunk(2, dim=-1)
        return self.out(_modulate(self.norm(h), shift, scale))
