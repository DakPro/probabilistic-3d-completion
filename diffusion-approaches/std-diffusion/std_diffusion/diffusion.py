"""Gaussian diffusion (DDPM, Ho et al. 2020) as used by the paper (§3.1, Eq. 3-5).

Paper: forward x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) xi; noise schedule "linearly determined by t";
eps-prediction; simple MSE loss (Eq. 5); ancestral sampling (Eq. 3) with 100 steps.
[unspecified] T=1000, beta 1e-4 -> 0.02 (Ho et al.); the 100-step sampler is respaced ancestral DDPM
(Nichol & Dhariwal 2021) on 100 evenly spaced training timesteps with posterior variance beta-tilde.

Generic: works on any (B, K, D) tensor; the sample shape is passed in (or set once via `shape=`).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F


def make_betas(T: int, schedule: str = "linear", beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    if schedule == "linear":
        # Ho et al. values are for T=1000; scale them so a shorter chain has the same abar_T (Nichol & Dhariwal)
        s = 1000.0 / T
        return torch.linspace(beta_start * s, beta_end * s, T, dtype=torch.float64).clamp(max=0.999)
    if schedule == "cosine":
        t = torch.linspace(0, T, T + 1, dtype=torch.float64) / T
        f = torch.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
        return (1 - f[1:] / f[:-1]).clamp(max=0.999)
    raise ValueError(schedule)


def _bc(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return a.to(x.device, torch.float32).reshape(-1, *([1] * (x.dim() - 1)))


class GaussianDiffusion:
    def __init__(self, T: int = 1000, schedule: str = "linear", beta_start: float = 1e-4, beta_end: float = 0.02,
                 shape: Optional[tuple] = None):
        self.T, self.schedule = int(T), schedule
        self.betas = make_betas(self.T, schedule, beta_start, beta_end)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.shape = tuple(shape) if shape is not None else None
        self._abar_dev = {}                     # device -> float32 abar (q_sample; no host sync per step)

    # ------------------------------------------------------------------ forward process
    def abar_at(self, t) -> torch.Tensor:
        """abar for integer timesteps; t < 0 means clean data (abar = 1)."""
        t = torch.as_tensor(t, dtype=torch.long)
        a = self.abar[t.clamp_min(0)]
        return torch.where(t < 0, torch.ones_like(a), a)

    def abar_on(self, device) -> torch.Tensor:
        """float32 copy of abar on `device`, made once per device. Same values as abar_at(t).float(): the
        float64 -> float32 cast commutes with indexing."""
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:      # 'cuda' and 'cuda:0' must share one entry
            device = torch.device("cuda", torch.cuda.current_device())
        cache = self.__dict__.setdefault("_abar_dev", {})
        a = cache.get(device)
        if a is None:
            a = cache[device] = self.abar.to(device, torch.float32)
        return a

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Indexes a float32 abar that lives on x0's device: no t.cpu() (one host sync per training step before),
        and safe inside a CUDA graph. t < 0 means clean data (abar = 1), as abar_at."""
        noise = torch.randn_like(x0) if noise is None else noise
        t = torch.as_tensor(t, dtype=torch.long, device=x0.device)
        a = self.abar_on(x0.device)[t.clamp_min(0)]
        a = torch.where(t < 0, torch.ones_like(a), a)
        ab = a.reshape(-1, *([1] * (x0.dim() - 1)))
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, net, x0: torch.Tensor, t: Optional[torch.Tensor] = None, noise: Optional[torch.Tensor] = None,
             reduce: bool = True) -> torch.Tensor:
        """Eq. 5: || xi - eps_theta(x_t, t) ||^2, uniform t, MSE over ALL K x D entries (padding and existence
        channel included)."""
        B = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0) if noise is None else noise
        xt = self.q_sample(x0, t, noise)
        eps = net(xt, t)
        l = (eps.float() - noise.float()) ** 2
        return l.mean() if reduce else l.reshape(B, -1).mean(1)

    # ------------------------------------------------------------------ respacing
    def respaced(self, steps: int):
        """Timesteps (descending) and the respaced betas (Nichol & Dhariwal 2021): beta'_i = 1 - abar_{s_i}/abar_{s_{i-1}}."""
        steps = min(int(steps), self.T)
        ts = np.unique(np.round(np.linspace(0, self.T - 1, steps)).astype(np.int64))
        ab = self.abar[ts]
        ab_prev = torch.cat([torch.ones(1, dtype=ab.dtype), ab[:-1]])
        betas = 1 - ab / ab_prev
        return torch.from_numpy(ts), ab, ab_prev, betas

    def eps_to_x0(self, x, eps, ab):
        return (x - (1 - ab).sqrt() * eps) / ab.sqrt()

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def p_sample_loop(self, net, n: int, steps: int = 100, project: Optional[Callable] = None,
                      x_T: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None,
                      shape: Optional[tuple] = None, clip_x0: Optional[tuple] = None, device=None,
                      t_start: Optional[int] = None, return_traj: bool = False, K: Optional[int] = None,
                      D: Optional[int] = None):
        """Respaced ancestral sampling (Eq. 3) with posterior variance beta-tilde.

        project(x, t) -> x is applied after every step (Pi_Omega hook for constraints / editing / RePaint);
        x is then at noise level abar(t) of the ORIGINAL schedule, and t = -1 means x is the final clean sample.
        clip_x0 = (lo, hi) clips the predicted x0 per channel (off by default; the paper does not mention it).
        t_start: start from x_T treated as a sample at training timestep t_start (SDEdit-style partial chain).
        Sample shape: `shape=(K, D)`, or K=/D= (flex-diffusion spelling), or the constructor's `shape`.
        """
        shape = tuple(shape or ((K, D) if K and D else self.shape))
        device = device or next(net.parameters()).device
        ts, ab, ab_prev, betas = self.respaced(steps)
        if t_start is not None:
            keep = ts <= t_start
            ts, ab, ab_prev, betas = ts[keep], ab[keep], ab_prev[keep], betas[keep]
        x = x_T.to(device).float() if x_T is not None else _randn((n, *shape), generator, device)
        traj = []
        for i in reversed(range(len(ts))):
            t = torch.full((x.shape[0],), int(ts[i]), device=device, dtype=torch.long)
            eps = net(x, t).float()
            a_t, a_p, b_t = (float(ab[i]), float(ab_prev[i]), float(betas[i]))
            x0 = (x - (1 - a_t) ** 0.5 * eps) / a_t ** 0.5
            if clip_x0 is not None:
                lo, hi = clip_x0
                x0 = torch.maximum(torch.minimum(x0, hi.to(x0)), lo.to(x0))
            # posterior q(x_{t-1} | x_t, x0): mean = c0 x0 + ct x_t, var = beta-tilde
            c0 = a_p ** 0.5 * b_t / (1 - a_t)
            ct = (1 - b_t) ** 0.5 * (1 - a_p) / (1 - a_t)
            mean = c0 * x0 + ct * x
            if i > 0:
                var = b_t * (1 - a_p) / (1 - a_t)
                x = mean + var ** 0.5 * _randn(x.shape, generator, device)
                t_next = int(ts[i - 1])
            else:
                x = mean
                t_next = -1
            if project is not None:
                x = project(x, t_next)
            if return_traj:
                traj.append(x.cpu())
        return (x, traj) if return_traj else x

    @torch.no_grad()
    def ddim(self, net, n: int, steps: int = 100, eta: float = 0.0, project=None, x_T=None, generator=None,
             shape=None, clip_x0=None, device=None):
        """DDIM (Song et al. 2021) extra; eta=0 deterministic. Not used for headline numbers."""
        shape = tuple(shape or self.shape)
        device = device or next(net.parameters()).device
        ts, ab, ab_prev, _ = self.respaced(steps)
        x = x_T.to(device).float() if x_T is not None else _randn((n, *shape), generator, device)
        for i in reversed(range(len(ts))):
            t = torch.full((x.shape[0],), int(ts[i]), device=device, dtype=torch.long)
            eps = net(x, t).float()
            a_t, a_p = float(ab[i]), float(ab_prev[i])
            x0 = (x - (1 - a_t) ** 0.5 * eps) / a_t ** 0.5
            if clip_x0 is not None:
                x0 = torch.maximum(torch.minimum(x0, clip_x0[1].to(x0)), clip_x0[0].to(x0))
                eps = (x - a_t ** 0.5 * x0) / (1 - a_t) ** 0.5
            sig = eta * ((1 - a_p) / (1 - a_t) * (1 - a_t / a_p)) ** 0.5
            x = a_p ** 0.5 * x0 + max(1 - a_p - sig ** 2, 0.0) ** 0.5 * eps
            if i > 0 and sig > 0:
                x = x + sig * _randn(x.shape, generator, device)
            if project is not None:
                x = project(x, int(ts[i - 1]) if i > 0 else -1)
        return x


def _randn(shape, generator, device):
    if generator is not None:
        return torch.randn(shape, generator=generator, device=generator.device).to(device)
    return torch.randn(shape, device=device)


def build(cfg_diff, shape=None) -> GaussianDiffusion:
    return build_diffusion(cfg_diff, shape)


def build_diffusion(cfg_diff, shape=None) -> GaussianDiffusion:
    g = (lambda k, d: cfg_diff.get(k, d)) if cfg_diff is not None else (lambda k, d: d)
    return GaussianDiffusion(T=g("train_T", g("T", 1000)), schedule=g("schedule", "linear"),
                             beta_start=g("beta_start", 1e-4), beta_end=g("beta_end", 0.02), shape=shape)


class EMA:
    """Exponential moving average of parameters (Ho et al. 0.9999) [unspecified]."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999, warmup: bool = True):
        import copy
        self.decay, self.warmup, self.n = decay, warmup, 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def next_decay(self, decay: Optional[float] = None) -> float:
        """Advance the step counter n and return this step's decay: min(decay, (1+n)/(10+n)) with warmup
        [unspecified], so short (CPU) runs have a usable EMA; irrelevant after ~10^5 steps."""
        self.n += 1
        d = self.decay if decay is None else decay
        if self.warmup:
            d = min(d, (1 + self.n) / (10 + self.n))
        return d

    @torch.no_grad()
    def update(self, model: torch.nn.Module, decay: Optional[float] = None):
        """ema = d * ema + (1 - d) * p for all parameters in two _foreach kernels (was a Python loop of 2 kernels
        per parameter); same numbers. Buffers are copied."""
        d = self.next_decay(decay)
        pe = list(self.model.parameters())
        torch._foreach_mul_(pe, d)
        torch._foreach_add_(pe, [p.detach() for p in model.parameters()], alpha=1 - d)
        self._copy_buffers(model)

    @torch.no_grad()
    def update_(self, params: list, decay_t: torch.Tensor, one_minus_t: torch.Tensor, model=None):
        """CUDA-graph-safe update: decay and 1-decay are 0-d tensors on the parameters' device, refreshed by the
        caller (e.g. decay_t.fill_(ema.next_decay())) before each graph replay. Does NOT advance n. `params` is
        the list of the training net's parameters (same order as self.model.parameters())."""
        pe = list(self.model.parameters())
        torch._foreach_mul_(pe, decay_t)
        torch._foreach_add_(pe, torch._foreach_mul(params, one_minus_t))
        if model is not None:
            self._copy_buffers(model)

    def _copy_buffers(self, model):
        be, b = list(self.model.buffers()), list(model.buffers())
        if be:
            torch._foreach_copy_(be, b)

    def state_dict(self):
        return {"model": self.model.state_dict(), "n": self.n}

    def load_state_dict(self, sd):
        if "model" in sd and "n" in sd:
            self.model.load_state_dict(sd["model"])
            self.n = int(sd["n"])
        else:
            self.model.load_state_dict(sd)
