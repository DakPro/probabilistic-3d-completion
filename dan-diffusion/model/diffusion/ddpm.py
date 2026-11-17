"""Gaussian diffusion over token matrices: eps-prediction, linear beta schedule, DDIM / ancestral sampling."""
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from model.sq.tokens import GROUPS, TOKEN_DIM


class GaussianDiffusion:
    def __init__(self, T: int = 1000, beta_start: float = 1e-4, beta_end: float = 2e-2,
                 group_weights: Optional[Dict[str, float]] = None):
        self.T = T
        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        self.betas = betas.float()
        self.alphas_cumprod = torch.cumprod(1.0 - betas, 0).float()
        w = torch.ones(TOKEN_DIM)
        for g, val in (group_weights or {}).items():
            lo, hi = GROUPS[g]
            w[lo:hi] = val
        self.channel_weights = w

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.channel_weights = self.channel_weights.to(device)
        return self

    def _ab(self, t, like):
        return self.alphas_cumprod[t].reshape(-1, *([1] * (like.dim() - 1)))

    # ------------------------------------------------------------------ forward process / training
    def q_sample(self, x0, t, noise=None):
        noise = torch.randn_like(x0) if noise is None else noise
        ab = self._ab(t, x0)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise, noise

    def loss(self, model, x0, cls=None, cls_drop: float = 0.0, num_classes: int = 0):
        """Weighted eps-MSE. Returns (loss, {group: mse}) for logging."""
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        x_t, noise = self.q_sample(x0, t)
        if cls is not None and cls_drop > 0 and num_classes > 0:
            drop = torch.rand(B, device=x0.device) < cls_drop
            cls = torch.where(drop, torch.full_like(cls, num_classes), cls)
        pred = model(x_t, t, cls)
        per_channel = ((pred - noise) ** 2).mean(dim=(0, 1))                 # (D,)
        loss = (per_channel * self.channel_weights).sum() / TOKEN_DIM
        logs = {g: per_channel[lo:hi].mean().item() for g, (lo, hi) in GROUPS.items()}
        return loss, logs

    # ------------------------------------------------------------------ reverse process
    @torch.no_grad()
    def reverse(self, model, x_t, t_start: int, num_steps: int = 50, eta: float = 0.0, cls=None,
                x0_clip: Optional[float] = 8.0, x0_hook: Optional[Callable] = None, generator=None):
        """Denoise from timestep `t_start` (index into the schedule) down to 0 with DDIM (eta=0) or
        DDPM-like (eta=1) stochasticity. `x0_hook(x0_hat, t) -> x0_hat` may edit the x0 prediction
        (used for data-fit guidance). Returns the final x0 estimate."""
        B = x_t.shape[0]
        ts = torch.linspace(t_start, 0, num_steps, device=x_t.device).round().long().unique_consecutive()
        x0_hat = x_t
        for i, t in enumerate(ts):
            tb = torch.full((B,), int(t), device=x_t.device, dtype=torch.long)
            eps = model(x_t, tb, cls)
            ab = self.alphas_cumprod[t]
            x0_hat = (x_t - (1 - ab).sqrt() * eps) / ab.sqrt()
            if x0_clip is not None:
                x0_hat = x0_hat.clamp(-x0_clip, x0_clip)
            if x0_hook is not None:
                x0_hat = x0_hook(x0_hat, int(t))
                if x0_clip is not None:
                    x0_hat = x0_hat.clamp(-x0_clip, x0_clip)
            if i + 1 == len(ts):
                break
            ab_prev = self.alphas_cumprod[ts[i + 1]]
            eps = (x_t - ab.sqrt() * x0_hat) / (1 - ab).sqrt().clamp_min(1e-8)   # eps consistent with edited x0
            sigma = eta * ((1 - ab_prev) / (1 - ab)).sqrt() * (1 - ab / ab_prev).clamp_min(0).sqrt()
            dir_xt = (1 - ab_prev - sigma ** 2).clamp_min(0).sqrt() * eps
            noise = torch.randn(x_t.shape, device=x_t.device, generator=generator) if eta > 0 else 0.0
            x_t = ab_prev.sqrt() * x0_hat + dir_xt + sigma * noise
        return x0_hat

    def sample(self, model, shape: Tuple[int, ...], cls=None, num_steps: int = 100, eta: float = 0.0,
               x0_clip: Optional[float] = 8.0, generator=None, device=None):
        """Unconditional / class-conditional generation from pure noise."""
        device = device or next(model.parameters()).device
        x_T = torch.randn(shape, device=device, generator=generator)
        return self.reverse(model, x_T, self.T - 1, num_steps, eta, cls, x0_clip, None, generator)
