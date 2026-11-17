import math

import torch
import torch.nn as nn


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of integer / float timesteps t (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return torch.nn.functional.pad(emb, (0, dim % 2)) if dim % 2 else emb


class ConditionEmbedder(nn.Module):
    """Time (+ optional class) embedding -> conditioning vector (B, cond_dim).

    Class conditioning uses a learned embedding with an extra "null" index (= num_classes) so the same
    model can be run unconditionally (class dropout during training is done by the caller).
    """

    def __init__(self, cond_dim: int, num_classes: int = 0):
        super().__init__()
        self.cond_dim = cond_dim
        self.num_classes = num_classes
        self.time_mlp = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.class_emb = nn.Embedding(num_classes + 1, cond_dim) if num_classes > 0 else None

    def forward(self, t, cls=None):
        c = self.time_mlp(timestep_embedding(t, self.cond_dim))
        if self.class_emb is not None:
            if cls is None:
                cls = torch.full((t.shape[0],), self.num_classes, device=t.device, dtype=torch.long)
            c = c + self.class_emb(cls)
        return c
