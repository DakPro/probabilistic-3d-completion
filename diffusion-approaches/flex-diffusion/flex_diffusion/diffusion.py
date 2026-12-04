"""Gaussian diffusion (DDPM, Ho et al. 2020) over (B, K, D) token tensors. Generic in D.

Paper (DoSs): forward x_t = sqrt(abar) x0 + sqrt(1-abar) xi, linear schedule, eps-prediction, simple MSE (Eq. 5) over
all K x D entries (padding and existence included), ancestral sampling (Eq. 3) with 100 steps.
[unspecified]: T=1000, beta 1e-4 -> 0.02, 100-step sampler = respaced ancestral DDPM (Nichol & Dhariwal 2021) on 100
evenly spaced t with posterior variance beta_tilde; DDIM (eta=0) as an extra.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch


def make_betas(T: int = 1000, schedule: str = "linear", beta_start: float = 1e-4, beta_end: float = 0.02):
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
    raise ValueError(f"unknown schedule {schedule!r} (the paper uses linear)")


def space_timesteps(T: int, steps: int) -> list:
    """Evenly spaced subset of {0..T-1} of size ``steps``, always containing 0 and T-1 (IDDPM 'space_timesteps'
    with a single section uses the same striding; we include T-1 so the sampler starts from pure noise)."""
    if steps >= T:
        return list(range(T))
    idx = torch.linspace(0, T - 1, steps).round().long().unique().tolist()
    return idx


class Schedule:
    """Discrete schedule (float64). ``timesteps[i]`` = the training timestep of respaced index i."""

    def __init__(self, betas: torch.Tensor, timesteps=None):
        self.betas = betas.double()
        self.n = len(self.betas)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), self.abar[:-1]])
        self.timesteps = torch.arange(self.n) if timesteps is None else torch.as_tensor(list(timesteps))
        self.post_var = self.betas * (1 - self.abar_prev) / (1 - self.abar)                 # beta_tilde
        self.post_logvar = torch.log(torch.cat([self.post_var[1:2], self.post_var[1:]]))   # clipped at t=0
        self.post_c0 = self.betas * torch.sqrt(self.abar_prev) / (1 - self.abar)
        self.post_ct = (1 - self.abar_prev) * torch.sqrt(self.alphas) / (1 - self.abar)

    def respace(self, timesteps: list) -> "Schedule":
        """New schedule on a subset of timesteps: beta_i = 1 - abar_{t_i} / abar_{t_{i-1}}."""
        abar = self.abar[torch.as_tensor(timesteps)]
        prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        return Schedule(1 - abar / prev, timesteps=timesteps)


def _g(a: torch.Tensor, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """a[t] as like's dtype, broadcastable against like. Copies ``a`` to like's device on every call (a host sync per
    training step on CUDA): GaussianDiffusion uses its cached abar_on() table instead; kept for external callers."""
    return a.to(like.device)[t.to(like.device)].to(like.dtype).reshape(-1, *([1] * (like.dim() - 1)))


def _dev_key(device) -> torch.device:
    """'cuda' and 'cuda:<current>' are the same device: one cache entry (no new H2D copy during graph capture)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


class GaussianDiffusion:
    def __init__(self, T: int = 1000, schedule: str = "linear", beta_start: float = 1e-4, beta_end: float = 0.02,
                 shape: Optional[tuple] = None):
        self.T, self.schedule_name = int(T), schedule
        self.shape = tuple(shape) if shape is not None else None          # optional default (K, D)
        self.sch = Schedule(make_betas(self.T, schedule, beta_start, beta_end))
        self.config = dict(T=self.T, schedule=schedule, beta_start=beta_start, beta_end=beta_end)
        self._abar_dev = {}                 # (device, dtype) -> abar copy for q_sample / predict_x0 (built once)

    def abar_on(self, device, dtype=torch.float32) -> torch.Tensor:
        """Copy of the float64 abar table on ``device`` as ``dtype``, made once per (device, dtype). Indexing it gives
        exactly abar[t].to(dtype) (the cast is elementwise, so it commutes with indexing): the same numbers as the
        old per-call copy, without copying the table CPU -> GPU on every training step. The float64 ``sch`` (used by
        the samplers) is unchanged."""
        key = (_dev_key(device), dtype)
        cache = self.__dict__.setdefault("_abar_dev", {})
        a = cache.get(key)
        if a is None:
            a = cache[key] = self.sch.abar.to(key[0], dtype)
        return a

    def _abar_like(self, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """Bitwise == _g(self.sch.abar, t, like) (old q_sample / predict_x0), from the cached device table."""
        t = t if t.device == like.device else t.to(like.device)
        return self.abar_on(like.device, like.dtype)[t].reshape(-1, *([1] * (like.dim() - 1)))

    @property
    def abar(self) -> torch.Tensor:
        return self.sch.abar

    def abar_at(self, t) -> torch.Tensor:
        return self.sch.abar[torch.as_tensor(t)]

    # ------------------------------------------------------------------ forward process / loss
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        noise = torch.randn_like(x0) if noise is None else noise
        ab = self._abar_like(t, x0)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, net, x0: torch.Tensor, t: Optional[torch.Tensor] = None, noise=None, reduce: bool = True):
        """Simple eps-MSE (Eq. 5), uniform t, mean over all B x K x D entries."""
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device) if t is None else t
        noise = torch.randn_like(x0) if noise is None else noise
        out = net(self.q_sample(x0, t, noise), t).float()
        se = (out - noise.float()) ** 2
        return se.mean() if reduce else se

    def predict_x0(self, x_t, t, eps):
        ab = self._abar_like(t, x_t)
        return (x_t - (1 - ab).sqrt() * eps) / ab.sqrt()

    # ------------------------------------------------------------------ sampling
    def _sampling_schedule(self, steps: int):
        ts = space_timesteps(self.T, steps)
        return self.sch.respace(ts) if len(ts) < self.T else self.sch

    @torch.no_grad()
    def p_sample_loop(self, net, n: int, steps: int = 100, project: Optional[Callable] = None,
                      x_T: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None,
                      K: Optional[int] = None, D: Optional[int] = None, clip_x0=None, device=None,
                      t_start: Optional[int] = None, x_init: Optional[torch.Tensor] = None, return_traj: bool = False,
                      shape: Optional[tuple] = None):
        """Respaced ancestral DDPM (Eq. 3) with ``steps`` evenly spaced timesteps -> (n, K, D) tokens.

        project(x, t) -> x : hook Pi_Omega applied after every step to the new state, with t = the training
            timestep of that state (-1 for the final x_0). Used for editing / constraints / RePaint completion.
        clip_x0 (lo, hi): optional clamp of the predicted x0 (off by default, paper does not mention it).
        x_init + t_start: SDEdit start (noise x_init to the largest sampling t <= t_start, denoise from there)."""
        device = device or next(net.parameters()).device
        K, D = self._KD(net, K, D, shape)
        sch = self._sampling_schedule(steps)
        gen_dev = generator.device if generator is not None else "cpu"
        randn = lambda: torch.randn((n, K, D), generator=generator, device=gen_dev).to(device)
        idxs = list(range(sch.n))
        if x_init is not None and t_start is not None:
            idxs = [i for i in idxs if int(sch.timesteps[i]) <= t_start] or [0]
            t0 = int(sch.timesteps[idxs[-1]])
            x = self.q_sample(x_init.to(device).float(), torch.full((n,), t0, device=device, dtype=torch.long), randn())
        else:
            x = randn() if x_T is None else x_T.to(device).float()
        traj = []
        for i in reversed(idxs):
            t_orig = int(sch.timesteps[i])
            tt = torch.full((n,), t_orig, device=device, dtype=torch.long)
            eps = net(x, tt).float()
            ab = sch.abar[i].to(device=device, dtype=x.dtype)
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            if clip_x0 is not None:
                x0 = torch.maximum(torch.minimum(x0, clip_x0[1].to(x)), clip_x0[0].to(x))
            mean = sch.post_c0[i].to(x) * x0 + sch.post_ct[i].to(x) * x
            if i > 0:
                x = mean + (0.5 * sch.post_logvar[i].to(x)).exp() * randn()
                t_next = int(sch.timesteps[i - 1])
            else:
                x = mean
                t_next = -1
            if project is not None:
                x = project(x, t_next)
            if return_traj:
                traj.append(x.detach().cpu())
        return (x, traj) if return_traj else x

    def _KD(self, net, K, D, shape):
        if shape is None:
            shape = self.shape
        if shape is not None:
            K, D = (K or shape[0]), (D or shape[1])
        return int(K or 16), int(D or getattr(net, "in_ch"))

    @torch.no_grad()
    def ddim(self, net, n: int, steps: int = 100, eta: float = 0.0, project=None, x_T=None, generator=None,
             K: Optional[int] = None, D: Optional[int] = None, device=None, shape: Optional[tuple] = None):
        """DDIM (Song et al. 2021) on the same respaced grid; extra, not used for headline numbers."""
        device = device or next(net.parameters()).device
        K, D = self._KD(net, K, D, shape)
        sch = self._sampling_schedule(steps)
        gen_dev = generator.device if generator is not None else "cpu"
        randn = lambda: torch.randn((n, K, D), generator=generator, device=gen_dev).to(device)
        x = randn() if x_T is None else x_T.to(device).float()
        for i in reversed(range(sch.n)):
            tt = torch.full((n,), int(sch.timesteps[i]), device=device, dtype=torch.long)
            eps = net(x, tt).float()
            ab, abp = sch.abar[i].to(x), sch.abar_prev[i].to(x)
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            sig = eta * ((1 - abp) / (1 - ab) * (1 - ab / abp)).clamp_min(0).sqrt()
            x = abp.sqrt() * x0 + (1 - abp - sig ** 2).clamp_min(0).sqrt() * eps + (sig * randn() if i > 0 else 0)
            if project is not None:
                x = project(x, int(sch.timesteps[i - 1]) if i > 0 else -1)
        return x


def build(cfg_diff, shape=None) -> GaussianDiffusion:
    g = (lambda k, d: cfg_diff.get(k, d)) if hasattr(cfg_diff, "get") else (lambda k, d: getattr(cfg_diff, k, d))
    T = int(g("train_T", None) or g("T", 1000))
    # [unspecified] for T != 1000 the linear betas are scaled by 1000/T (IDDPM), else abar_T(T=100) ~ 0.36
    sc = 1000.0 / T
    return GaussianDiffusion(T=T, schedule=str(g("schedule", "linear")), beta_start=float(g("beta_start", 1e-4)) * sc,
                             beta_end=float(g("beta_end", 0.02)) * sc, shape=shape)


build_diffusion = build     # std-diffusion name


class EMA:
    """EMA of the weights (Ho et al. 0.9999). warmup: decay_n = min(decay, (1+n)/(10+n)) [unspecified]; without it
    a 0.9999 EMA of a short run is still the initialisation. ``.model`` (std name) == ``.net``."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999, warmup: bool = True):
        import copy
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.warmup, self.n = float(decay), bool(warmup), 0

    @property
    def net(self):
        return self.model

    def next_decay(self, decay: Optional[float] = None) -> float:
        """Advance the step counter n and return this step's decay: min(decay, (1+n)/(10+n)) with warmup."""
        self.n += 1
        d = self.decay if decay is None else float(decay)
        if self.warmup:
            d = min(d, (1 + self.n) / (10 + self.n))
        return d

    @torch.no_grad()
    def update(self, model: torch.nn.Module, decay: Optional[float] = None):
        """ema = d * ema + (1 - d) * p for all parameters in two _foreach calls (was a Python loop of 2 kernels per
        parameter, ~550 launches per step); bitwise the same numbers. Buffers are copied."""
        d = self.next_decay(decay)
        pe = list(self.model.parameters())
        torch._foreach_mul_(pe, d)
        torch._foreach_add_(pe, [p.detach() for p in model.parameters()], alpha=1 - d)
        self._copy_buffers(model)

    @torch.no_grad()
    def update_(self, params: list, decay_t: torch.Tensor, one_minus_t: torch.Tensor, model=None):
        """CUDA-graph-safe update: decay and 1 - decay are 0-d tensors on the parameters' device, refreshed by the
        caller before each step / graph replay (d = ema.next_decay(); decay_t.fill_(d); one_minus_t.fill_(1 - d)).
        Does NOT advance n. ``params`` = the training net's parameters, in the order of self.model.parameters()."""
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
        return {"model": self.model.state_dict(), "n": self.n, "decay": self.decay, "warmup": self.warmup}

    def load_state_dict(self, d):
        self.model.load_state_dict(d.get("model", d.get("net")))
        self.n = int(d.get("n", 0))
