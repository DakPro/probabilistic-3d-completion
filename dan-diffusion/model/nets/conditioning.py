"""Turns (timestep, condition) into what the denoisers consume.

* time: sinusoidal embedding -> MLP (DoS: the time embedding is combined with the class embedding)
* class: one-hot class index -> 3-layer MLP, concatenated with the time embedding [DoS appendix A]
* partial view: `PointEncoder` -> context tokens (cross-attention) and a global vector added to the embedding [ours]

`cond["drop"]` (B,) bool marks samples whose condition is dropped (classifier-free guidance). A dropped partial view
is replaced by one learned null token and a learned null global vector; a dropped class by a learned null class.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embed import mlp, timestep_embedding
from .point_encoder import PointEncoder


class Conditioner(nn.Module):
    def __init__(self, emb_dim: int, n_classes: int = 0, use_points: bool = False, ctx_dim: int = 256,
                 point_cfg: Optional[dict] = None, t_dim: int = 128):
        super().__init__()
        self.t_dim = t_dim
        self.time = mlp([t_dim, emb_dim, emb_dim])
        self.n_classes = n_classes
        if n_classes > 1:
            self.cls = mlp([n_classes + 1, emb_dim, emb_dim, emb_dim])           # +1: the "dropped" class
            self.fuse = nn.Linear(2 * emb_dim, emb_dim)
        self.use_points = use_points
        self.ctx_dim = ctx_dim if use_points else None
        if use_points:
            self.points = PointEncoder(dim=ctx_dim, out_dim=emb_dim, **(point_cfg or {}))
            self.null_tok = nn.Parameter(torch.zeros(1, 1, ctx_dim))
            self.null_glob = nn.Parameter(torch.zeros(1, emb_dim))
            nn.init.normal_(self.null_tok, std=0.02)

    def forward(self, t: torch.Tensor, cond: Optional[Dict[str, torch.Tensor]]
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """-> emb (B,E), context (B,M,C) or None, context mask (B,M) bool or None."""
        cond = cond or {}
        B = t.shape[0]
        drop = cond.get("drop")
        drop = torch.zeros(B, dtype=torch.bool, device=t.device) if drop is None else drop.to(t.device)
        emb = self.time(timestep_embedding(t, self.t_dim))
        if self.n_classes > 1:
            c = cond.get("cls")
            c = torch.full((B,), self.n_classes, device=t.device, dtype=torch.long) if c is None else c.long()
            c = torch.where(drop, torch.full_like(c, self.n_classes), c)
            emb = self.fuse(torch.cat([emb, self.cls(F.one_hot(c, self.n_classes + 1).float())], -1))
        ctx = mask = None
        if self.use_points:
            pts = cond.get("points")
            if pts is None:
                drop = torch.ones(B, dtype=torch.bool, device=t.device)
                ctx = self.null_tok.expand(B, 1, -1)
                g = self.null_glob.expand(B, -1)
                mask = torch.ones(B, 1, dtype=torch.bool, device=t.device)
            else:
                tok, g = self.points(pts)
                g = torch.where(drop[:, None], self.null_glob.expand(B, -1), g)
                # dropped samples attend only to the null token (prepended to every context)
                ctx = torch.cat([self.null_tok.expand(B, 1, -1), tok], 1)
                mask = torch.ones(B, ctx.shape[1], dtype=torch.bool, device=t.device)
                mask[:, 1:] = ~drop[:, None]
            emb = emb + g
        return emb, ctx, mask
