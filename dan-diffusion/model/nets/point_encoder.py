"""Encoder of a partial (occluded) point cloud into context tokens and a global vector.

A small Point-Transformer-style tokenizer: M centres by farthest-point sampling, k nearest neighbours per centre,
a shared PointNet on the neighbour offsets (max-pooled), plus Fourier features of the centre position, then a few
self-attention layers over the M tokens. Positions stay in the dataset frame, because the completed shape must be
placed where the observation is (the tokens of the full shape live in the same frame).
"""
import torch
import torch.nn as nn

from .embed import FourierPos, mlp


def batched_fps(x: torch.Tensor, m: int, random_start: bool = False) -> torch.Tensor:
    """Farthest-point sampling, (B,N,3) -> indices (B,m). Vectorised over the batch (m sequential steps)."""
    B, N, _ = x.shape
    m = min(m, N)
    idx = torch.zeros(B, m, dtype=torch.long, device=x.device)
    dist = torch.full((B, N), float("inf"), device=x.device, dtype=x.dtype)
    cur = torch.randint(0, N, (B,), device=x.device) if random_start else torch.zeros(B, dtype=torch.long, device=x.device)
    ar = torch.arange(B, device=x.device)
    for i in range(m):
        idx[:, i] = cur
        d = ((x - x[ar, cur][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        cur = dist.argmax(-1)
    return idx


class PointEncoder(nn.Module):
    def __init__(self, dim: int = 256, n_centres: int = 64, k: int = 32, layers: int = 2, heads: int = 4,
                 out_dim: int = 256):
        super().__init__()
        self.m, self.k = n_centres, k
        self.local = mlp([3, 64, 128, 256], last_act=False)
        self.pos = FourierPos(8)
        self.proj = nn.Linear(256 + self.pos.out_dim, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.glob = mlp([2 * dim, out_dim, out_dim])
        self.dim = dim

    def forward(self, pts: torch.Tensor):
        """pts (B,N,3) -> tokens (B,M,dim), global (B,out_dim)."""
        B, N, _ = pts.shape
        ci = batched_fps(pts, self.m, random_start=self.training)
        ar = torch.arange(B, device=pts.device)[:, None]
        centres = pts[ar, ci]                                                    # (B,M,3)
        k = min(self.k, N)
        nn_idx = torch.cdist(centres, pts).topk(k, dim=-1, largest=False).indices  # (B,M,k)
        nbr = pts[ar[..., None], nn_idx]                                         # (B,M,k,3)
        feat = self.local(nbr - centres[:, :, None]).max(dim=2).values           # (B,M,256)
        tok = self.proj(torch.cat([feat, self.pos(centres)], -1))
        tok = self.norm(self.blocks(tok))
        g = self.glob(torch.cat([tok.mean(1), tok.max(1).values], -1))
        return tok, g
