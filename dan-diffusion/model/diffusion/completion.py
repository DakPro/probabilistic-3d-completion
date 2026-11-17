"""Shape completion from a partial view: SuperFlex initial guess -> diffusion refinement.

Pipeline (per partial cloud):
  1. initial guess  : superquadrics fitted to the partial cloud (SuperFlex), encoded into the K x 23 token matrix
  2. partial noising: the guess is forward-diffused to an intermediate level t0 = strength * (T - 1)  (SDEdit-style)
                      so that the denoiser can repair what the single view could not determine
  3. guided denoising: DDIM steps t0 -> 0.  At every step the x0-prediction is nudged by a few normalised
                      gradient steps that pull the decoded union of superquadrics onto the observed points
  4. decode          : tokens -> superquadric parameters (hard existence, dead-zoned deformations)

`strength` trades faithfulness to the initial guess (low) against the learned shape prior (high);
`num_samples` > 1 returns several plausible completions (probabilistic completion).
"""
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import torch

from model.sq.geometry import union_sdf
from model.sq.tokens import TokenCodec


@dataclass
class CompletionConfig:
    strength: float = 0.2          # fraction of the schedule to re-noise (0 = keep the guess, 1 = ignore it)
    num_steps: int = 50            # DDIM steps from t0 to 0
    eta: float = 0.0               # 0 = deterministic DDIM, 1 = DDPM-like
    num_samples: int = 4           # completions per partial cloud
    # data-fit guidance
    guidance_lambda: float = 0.1   # max per-element move per denoising step, in units of sigma_t (0 disables guidance)
    guidance_inner: int = 2        # gradient steps per denoising step (they share the sigma_t budget)
    guide_exist: bool = False      # let the data term switch primitives on/off (otherwise only the denoiser decides)
    sdf_trunc: float = 0.05        # truncation of |sdf| in the data term
    soft_union_tau: float = 0.01
    free_empty: bool = False       # start empty slots from pure noise so the denoiser may instantiate unseen primitives
    n_obs_points: int = 2048       # observed points used in the data term
    x0_clip: Optional[float] = 8.0


class PartialCompleter:
    def __init__(self, model, diffusion, codec: TokenCodec, device="cpu", cfg: Optional[CompletionConfig] = None):
        self.model = model.eval()
        self.diffusion = diffusion.to(device)
        self.codec = codec
        self.device = device
        self.cfg = cfg or CompletionConfig()

    # ------------------------------------------------------------------ data term
    def data_loss(self, tokens: torch.Tensor, obs: torch.Tensor, hard_exist: bool = False) -> torch.Tensor:
        """Per-sample truncated mean |sdf| of the observed points to the union of decoded primitives. (S,)"""
        p = self.codec.decode(tokens, deadzone=False)
        p["exist"] = p["exist"] if hard_exist else p["exist_prob"]
        u = union_sdf(obs, p, tau=self.cfg.soft_union_tau)                 # (S, M)
        tr = self.cfg.sdf_trunc
        return (tr * torch.tanh(u.abs() / tr)).mean(1)

    def _make_hook(self, obs):
        """x0-space guidance with a displacement budget tied to the noise level.

        sigma_t = sqrt((1 - abar_t) / abar_t) is the std of the x0-estimation error that the current noise level
        implies, so the data term may move the prediction by at most lambda * sigma_t per element (the step is
        tanh(g / 2 rms(g)) so a few huge gradient entries cannot dominate). Late steps (small sigma_t) barely move, which
        keeps the fine detail with the denoiser and avoids jitter.
        """
        c = self.cfg
        ab = self.diffusion.alphas_cumprod

        def hook(x0_hat, t):
            if c.guidance_lambda <= 0:
                return x0_hat
            sigma_t = ((1 - ab[t]) / ab[t]).sqrt()
            budget = c.guidance_lambda * sigma_t / c.guidance_inner
            with torch.enable_grad():
                for _ in range(c.guidance_inner):
                    x = x0_hat.detach().requires_grad_(True)
                    loss = self.data_loss(x, obs)
                    (g,) = torch.autograd.grad(loss.sum(), x)
                    if not c.guide_exist:
                        g = g.clone()
                        g[..., 22] = 0.0
                    nz = (g.abs() > 1e-12).float()
                    rms = ((g ** 2 * nz).sum(dim=(1, 2), keepdim=True) / nz.sum(dim=(1, 2), keepdim=True).clamp_min(1)).sqrt()
                    x0_hat = (x - budget * torch.tanh(g / (2 * rms + 1e-12))).detach()
            return x0_hat

        return hook

    # ------------------------------------------------------------------ main entry
    def refine(self, init_params: Dict[str, torch.Tensor], partial_points, cls: Optional[int] = None,
               generator: Optional[torch.Generator] = None) -> Dict[str, object]:
        """init_params: parameter dict (B=1, P, ...) in the world frame; partial_points: (N,3) array/tensor.
        `generator`, if given, must live on `self.device`."""
        c, dev = self.cfg, self.device
        S = c.num_samples
        obs = torch.as_tensor(np.asarray(partial_points), dtype=torch.float32, device=dev)
        if obs.shape[0] > c.n_obs_points:
            sel = torch.randperm(obs.shape[0], device=dev, generator=generator)[: c.n_obs_points]
            obs = obs[sel]
        obs = obs[None].expand(S, -1, -1)

        tok0 = self.codec.encode({k: v.cpu() for k, v in init_params.items()}).to(dev)   # (1,K,D)
        tok0 = tok0.expand(S, -1, -1).contiguous()
        t0 = int(round(c.strength * (self.diffusion.T - 1)))
        if t0 > 0:
            noise = torch.randn(tok0.shape, device=dev, generator=generator)
            x_t, _ = self.diffusion.q_sample(tok0, torch.full((S,), t0, device=dev, dtype=torch.long), noise)
            if c.free_empty:
                empty = (tok0[..., 22] < 0)[..., None]
                x_t = torch.where(empty, torch.randn(x_t.shape, device=dev, generator=generator), x_t)
        else:
            x_t = tok0
        cls_t = None if cls is None else torch.full((S,), int(cls), device=dev, dtype=torch.long)

        if t0 > 0:
            out = self.diffusion.reverse(self.model, x_t, t0, c.num_steps, c.eta, cls_t, c.x0_clip,
                                         self._make_hook(obs), generator)
        else:
            out = x_t
        with torch.no_grad():
            loss_init = self.data_loss(tok0, obs, hard_exist=True)
            loss_final = self.data_loss(out, obs, hard_exist=True)
        return {
            "params": self.codec.decode(out.detach(), deadzone=True),
            "tokens": out.detach(),
            "init_params": self.codec.decode(tok0[:1], deadzone=True),
            "init_tokens": tok0[:1],
            "data_loss_init": loss_init[:1].cpu(),
            "data_loss_final": loss_final.cpu(),
        }
