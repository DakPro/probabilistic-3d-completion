import math
from typing import Sequence

import torch


def make_betas(T: int = 1000, kind: str = "cosine", beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    if kind == "linear":
        return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
    if kind == "cosine":
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = f / f[0]
        return (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    raise ValueError(f"unknown schedule {kind!r}")


class Schedule:
    """Precomputed quantities of a discrete DDPM schedule (float64 on CPU; gathered per batch)."""

    def __init__(self, betas: torch.Tensor, timesteps: Sequence[int] = None):
        self.betas = betas.double()
        self.T = len(betas)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), self.abar[:-1]])
        # original training-time index of each step (identity unless respaced); fed to the network
        self.timesteps = torch.arange(self.T) if timesteps is None else torch.as_tensor(list(timesteps))
        self.post_var = self.betas * (1 - self.abar_prev) / (1 - self.abar)
        self.post_logvar = torch.log(torch.cat([self.post_var[1:2], self.post_var[1:]]))
        self.post_c0 = self.betas * torch.sqrt(self.abar_prev) / (1 - self.abar)
        self.post_ct = (1 - self.abar_prev) * torch.sqrt(self.alphas) / (1 - self.abar)

    @classmethod
    def from_config(cls, T=1000, kind="linear", beta_start=1e-4, beta_end=0.02) -> "Schedule":
        return cls(make_betas(T, kind, beta_start, beta_end))

    def respace(self, n_steps: int) -> "Schedule":
        """Evenly spaced subsequence of `n_steps` steps, always containing step T-1."""
        if n_steps >= self.T:
            return self
        idx = torch.linspace(0, self.T - 1, n_steps).round().long().unique()
        abar = self.abar[idx]
        prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        return Schedule(1 - abar / prev, timesteps=idx.tolist())


def gather(a: torch.Tensor, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """a[t] reshaped to broadcast against `like` (B, ...), cast to its dtype/device."""
    out = a.to(like.device)[t.to(like.device)].to(like.dtype)
    return out.reshape(-1, *([1] * (like.dim() - 1)))
