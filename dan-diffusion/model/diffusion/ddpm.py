"""DDPM over token matrices (B, K, D): forward process, noise-prediction loss, ancestral and DDIM sampling.

DoS: DDPM with noise prediction and plain MSE, 100 sampling steps (ancestral). Additions here:
* conditioning (`cond` dict, passed through to the network) with classifier-free guidance; the network decides
  what a dropped condition means (see `model.nets.conditioning`);
* optional clipping of the predicted x0 to the codec bounds (`x0_clip=(lo, hi)` in normalised token space);
* a `project(x, t, x0)` hook called after every step (constrained denoising, inpainting).

The network is called as `net(x_t, t, cond)` with t the *original* training timestep (0..T-1), also when sampling
with a respaced schedule, and returns the predicted noise (B, K, D) (or v / x0, see `parameterization`).
Classifier-free guidance combines the raw outputs linearly, which is equivalent for all three parameterizations.
"""
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .schedule import Schedule, gather

Cond = Optional[Dict[str, torch.Tensor]]


def _with_drop(cond: Cond, drop: torch.Tensor) -> Dict[str, torch.Tensor]:
    out = dict(cond or {})
    out["drop"] = drop
    return out


class GaussianDiffusion:
    def __init__(self, schedule: Schedule, group_slices: Optional[Dict[str, Sequence[int]]] = None,
                 group_weights: Optional[Dict[str, float]] = None, parameterization: str = "eps"):
        """parameterization: what the network outputs. "eps" (DoS: noise prediction, plain MSE), "v"
        (v = sqrt(abar) eps - sqrt(1-abar) x0; puts more weight on the high-noise steps, where a condition matters
        most) or "x0". The sampler converts any of them to (eps, x0)."""
        assert parameterization in ("eps", "v", "x0")
        self.param = parameterization
        self.sch = schedule
        self.T = schedule.T
        self.groups = group_slices or {}
        self.group_weights = group_weights or {}

    # ------------------------------------------------------------------ forward process
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        noise = torch.randn_like(x0) if noise is None else noise
        ab = gather(self.sch.abar, t, x0)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def q_sample_like(self, x0: torch.Tensor, t_scalar: int, generator=None) -> torch.Tensor:
        """x0 diffused to one original timestep (used by noised constraint projection)."""
        t = torch.full((x0.shape[0],), int(t_scalar), dtype=torch.long)
        noise = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
        return self.q_sample(x0, t, noise)

    # ------------------------------------------------------------------ training
    def loss(self, net, x0: torch.Tensor, cond: Cond = None, p_uncond: float = 0.0,
             t: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Noise-prediction MSE. `p_uncond` drops the condition per sample (classifier-free guidance training);
        `cond["force_drop"]` (B,) bool drops it for specific rows."""
        B = x0.shape[0]
        dev = x0.device
        t = torch.randint(0, self.T, (B,), device=dev) if t is None else t
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        drop = torch.rand(B, device=dev) < p_uncond
        cond = dict(cond or {})
        force = cond.pop("force_drop", None)               # rows whose condition is missing (e.g. no partial view)
        if force is not None:
            drop = drop | force.to(dev)
        out = net(xt, t, _with_drop(cond, drop))
        if self.param == "eps":
            target = noise
        else:
            ab = gather(self.sch.abar, t, x0)
            target = ab.sqrt() * noise - (1 - ab).sqrt() * x0 if self.param == "v" else x0
        se = (out - target) ** 2                                             # (B, K, D)
        w = torch.ones(x0.shape[-1], device=dev, dtype=x0.dtype)
        for name, (a, b) in self.groups.items():
            if name in self.group_weights:
                w[a:b] = self.group_weights[name]
        loss = (se * w).mean()
        logs = {"loss": loss.item()}
        with torch.no_grad():
            for name, (a, b) in self.groups.items():
                logs[f"mse_{name}"] = se[..., a:b].mean().item()
        return loss, logs

    # ------------------------------------------------------------------ sampling
    def _eps(self, net, x, t_orig, cond: Cond, guidance: float):
        B = x.shape[0]
        tt = torch.full((B,), int(t_orig), device=x.device, dtype=torch.long)
        has_cond = cond is not None and any(k != "drop" for k in cond)
        if not has_cond or guidance == 1.0:
            drop = torch.full((B,), not has_cond, device=x.device, dtype=torch.bool)
            return net(x, tt, _with_drop(cond, drop))
        if guidance == 0.0:
            return net(x, tt, _with_drop(cond, torch.ones(B, device=x.device, dtype=torch.bool)))
        # one batched call: [conditional; unconditional]
        c2 = {k: torch.cat([v, v], 0) for k, v in cond.items() if k != "drop"}
        drop = torch.cat([torch.zeros(B, dtype=torch.bool), torch.ones(B, dtype=torch.bool)]).to(x.device)
        e = net(torch.cat([x, x], 0), torch.cat([tt, tt], 0), _with_drop(c2, drop))
        ec, eu = e[:B], e[B:]
        return eu + guidance * (ec - eu)

    @torch.no_grad()
    def sample(self, net, shape, cond: Cond = None, steps: int = 100, method: str = "ancestral",
               eta: float = 0.0, guidance: float = 1.0, x0_clip: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
               project: Optional[Callable] = None, generator: Optional[torch.Generator] = None,
               device=None, x_init: Optional[torch.Tensor] = None, t_start: Optional[int] = None,
               return_trajectory: bool = False):
        """Draw samples of `shape` (B, K, D).

        method: "ancestral" (DDPM posterior on the respaced schedule, as in DoS) or "ddim" (`eta`=0 deterministic).
        guidance: classifier-free guidance weight w; eps = eps_u + w (eps_c - eps_u). 1 = plain conditional.
        project(x, t_orig, x0_pred) -> x: called after each step; t_orig is the timestep x now sits at (-1 at the end).
        x_init/t_start: start from a given x at original timestep t_start (SDEdit-style refinement).
        """
        device = device or next(net.parameters()).device
        sch = self.sch.respace(steps)
        n = sch.T
        if x_init is not None and t_start is not None:
            keep = [i for i in range(n) if int(sch.timesteps[i]) <= t_start]
            n = len(keep)
            x = self.q_sample(x_init.to(device), torch.full((shape[0],), int(sch.timesteps[n - 1]), dtype=torch.long,
                                                            device=device))
        else:
            x = torch.randn(shape, generator=generator, device="cpu").to(device)
        traj = []
        for i in reversed(range(n)):
            t_orig = int(sch.timesteps[i])
            out = self._eps(net, x, t_orig, cond, guidance)
            ii = torch.full((shape[0],), i, dtype=torch.long)
            ab = gather(sch.abar, ii, x)
            if self.param == "eps":
                eps = out
                x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            elif self.param == "v":
                x0 = ab.sqrt() * x - (1 - ab).sqrt() * out
                eps = (1 - ab).sqrt() * x + ab.sqrt() * out
            else:
                x0 = out
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            if x0_clip is not None:
                x0 = torch.maximum(torch.minimum(x0, x0_clip[1].to(x0)), x0_clip[0].to(x0))
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            z = torch.randn(x.shape, generator=generator, device="cpu").to(x) if i > 0 else torch.zeros_like(x)
            if method == "ancestral":
                mean = gather(sch.post_c0, ii, x) * x0 + gather(sch.post_ct, ii, x) * x
                x = mean + (0.5 * gather(sch.post_logvar, ii, x)).exp() * z if i > 0 else mean
            elif method == "ddim":
                abp = gather(sch.abar_prev, ii, x)
                sigma = eta * ((1 - abp) / (1 - ab) * (1 - ab / abp)).clamp_min(0).sqrt()
                x = abp.sqrt() * x0 + (1 - abp - sigma ** 2).clamp_min(0).sqrt() * eps + sigma * z
            else:
                raise ValueError(method)
            if project is not None:
                x = project(x, int(sch.timesteps[i - 1]) if i > 0 else -1, x0)
            if return_trajectory:
                traj.append(x0.detach().cpu())
        return (x, traj) if return_trajectory else x
