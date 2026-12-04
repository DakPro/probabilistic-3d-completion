"""Gaussian diffusion over (B,16,23) token matrices: cosine schedule, v-prediction loss with channel weights,
DDIM / ancestral sampling with classifier-free guidance (one batched 2K forward), x0 clipping, a guidance hook,
SDEdit start, and EMA.

Ported from dan-diffusion (git show HEAD:dan-diffusion/model/diffusion/{schedule,ddpm,ema}.py).
"""
import copy
import math
from contextlib import nullcontext
from typing import Callable, Dict, Optional, Sequence

import torch

from .tokens import GROUPS, TOKEN_DIM


# =========================================================================== schedule
def make_betas(T: int = 1000, kind: str = "cosine", beta_start: float = 1e-4, beta_end: float = 0.02):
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
    """Discrete schedule (float64, CPU). `timesteps` maps respaced indices to original training timesteps."""

    def __init__(self, betas: torch.Tensor, timesteps: Optional[Sequence[int]] = None):
        self.betas = betas.double()
        self.T = len(betas)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), self.abar[:-1]])
        self.timesteps = torch.arange(self.T) if timesteps is None else torch.as_tensor(list(timesteps))
        self.post_var = self.betas * (1 - self.abar_prev) / (1 - self.abar)
        self.post_logvar = torch.log(torch.cat([self.post_var[1:2], self.post_var[1:]]))
        self.post_c0 = self.betas * torch.sqrt(self.abar_prev) / (1 - self.abar)
        self.post_ct = (1 - self.abar_prev) * torch.sqrt(self.alphas) / (1 - self.abar)

    def respace(self, n_steps: int) -> "Schedule":
        if n_steps >= self.T:
            return self
        idx = torch.linspace(0, self.T - 1, n_steps).round().long().unique()
        abar = self.abar[idx]
        prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        return Schedule(1 - abar / prev, timesteps=idx.tolist())


def gather(a: torch.Tensor, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    out = a.to(like.device)[t.to(like.device)].to(like.dtype)
    return out.reshape(-1, *([1] * (like.dim() - 1)))


def _cat_cond(c1: Dict, c2: Dict) -> Dict:
    return {k: torch.cat([c1[k], c2[k]], 0) for k in c1 if torch.is_tensor(c1[k]) and k != "drop"}


def _with_drop(cond, drop):
    out = {k: v for k, v in (cond or {}).items() if k != "drop"}
    out["drop"] = drop
    return out


def channel_weights(w_exist=2.0, dtype=torch.float32, device=None):
    w = torch.ones(TOKEN_DIM, dtype=dtype, device=device)
    w[22] = w_exist
    return w


# =========================================================================== diffusion
class Diffusion:
    def __init__(self, T: int = 1000, schedule: str = "cosine", param: str = "v"):
        assert param in ("eps", "v", "x0")
        self.T, self.param = T, param
        self.sch = Schedule(make_betas(T, schedule))

    # ---------------------------------------------------------------- forward process
    def q_sample(self, x0, t, noise=None):
        noise = torch.randn_like(x0) if noise is None else noise
        ab = gather(self.sch.abar, t, x0)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def to_x0_eps(self, out, x, ab):
        """Network output -> (x0, eps) at noise level ab (broadcastable)."""
        if self.param == "eps":
            return (x - (1 - ab).sqrt() * out) / ab.sqrt(), out
        if self.param == "v":
            return ab.sqrt() * x - (1 - ab).sqrt() * out, (1 - ab).sqrt() * x + ab.sqrt() * out
        return out, (x - ab.sqrt() * out) / (1 - ab).sqrt().clamp_min(1e-8)

    # ---------------------------------------------------------------- training
    def loss(self, net, x0, cond=None, p_uncond=0.15, w_ch=None, inactive_w=0.25, t=None, force_drop=None):
        """MSE in normalised token space on the target of `param` (v by default).

        w_ch (23,) channel weights (exist 2.0, others 1.0); geometry channels of inactive slots (exist < 0) are
        weighted `inactive_w`. CFG: each sample's condition is dropped with prob p_uncond.
        Returns (loss, logs, x0_hat (B,16,23) fp32, t)."""
        B, dev = x0.shape[0], x0.device
        t = torch.randint(0, self.T, (B,), device=dev) if t is None else t
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        drop = torch.rand(B, device=dev) < p_uncond
        if force_drop is not None:
            drop = drop | force_drop.to(dev)
        out = net(xt, t, _with_drop(cond, drop)).float()
        ab = gather(self.sch.abar, t, x0)
        target = noise if self.param == "eps" else (ab.sqrt() * noise - (1 - ab).sqrt() * x0
                                                    if self.param == "v" else x0)
        se = (out - target) ** 2
        W = (channel_weights(device=dev) if w_ch is None else w_ch.to(dev)).expand_as(se).clone()
        inactive = (x0[..., 22] < 0)[..., None]
        W[..., :22] = torch.where(inactive, W[..., :22] * inactive_w, W[..., :22])
        loss = (se * W).mean()
        x0_hat, _ = self.to_x0_eps(out, xt, ab)
        with torch.no_grad():
            logs = {"loss": loss.item()}
            for name, (a, b) in GROUPS.items():
                logs[f"mse_{name}"] = se[..., a:b].mean().item()
            logs["x0_mse"] = ((x0_hat - x0) ** 2).mean().item()
        return loss, logs, x0_hat, t

    # ---------------------------------------------------------------- sampling
    def model_out(self, net, x, t_orig: int, cond, guidance: float, amp: bool = False):
        """Guided network output. cond: pre-encoded {'notes'} (or {'points'}) of batch x.shape[0], or None.
        guidance w: out = out_u + w (out_c - out_u); w=1 conditional only, w=0 unconditional only."""
        B = x.shape[0]
        tt = torch.full((B,), int(t_orig), device=x.device, dtype=torch.long)
        ctx = torch.autocast("cuda", dtype=torch.float16) if (amp and x.is_cuda) else nullcontext()
        with ctx:
            if cond is None:
                return net(x, tt, None).float()
            if guidance == 1.0:
                return net(x, tt, _with_drop(cond, torch.zeros(B, dtype=torch.bool, device=x.device))).float()
            if guidance == 0.0:
                return net(x, tt, _with_drop(cond, torch.ones(B, dtype=torch.bool, device=x.device))).float()
            c2 = _cat_cond(cond, cond)
            drop = torch.cat([torch.zeros(B, dtype=torch.bool), torch.ones(B, dtype=torch.bool)]).to(x.device)
            o = net(torch.cat([x, x], 0), torch.cat([tt, tt], 0), _with_drop(c2, drop)).float()
        oc, ou = o[:B], o[B:]
        return ou + guidance * (oc - ou)

    @torch.no_grad()
    def sample(self, net, cond, n: int, K: int = 16, D: int = TOKEN_DIM, steps: int = 50, method: str = "ddim",
               eta: float = 0.0, guidance: float = 1.5, x0_clip=None, x_init=None, t_start: Optional[int] = None,
               guide_fn: Optional[Callable] = None, generator: Optional[torch.Generator] = None, device=None,
               amp: bool = False):
        """Draw n token matrices (n,K,D).

        method 'ddim' (eta=0 deterministic, eta=1 ~ DDPM) or 'ancestral' (DDPM posterior on the respaced grid).
        x0_clip (lo, hi) (D,) normalised bounds, applied to x0 every step (eps recomputed).
        guide_fn(x0, t_orig, abar) -> x0: observation guidance hook; eps is recomputed from the guided x0.
        x_init + t_start: SDEdit (diffuse x_init to t_start, then denoise from there)."""
        device = device or next(net.parameters()).device
        sch = self.sch.respace(steps)
        idxs = list(range(sch.T))
        randn = lambda: torch.randn((n, K, D), generator=generator, device=generator.device if generator else
                                    "cpu").to(device)
        if x_init is not None and t_start is not None:
            idxs = [i for i in idxs if int(sch.timesteps[i]) <= t_start] or [0]
            t0 = int(sch.timesteps[idxs[-1]])
            x = self.q_sample(x_init.to(device).float(), torch.full((n,), t0, device=device, dtype=torch.long),
                              randn())
        else:
            x = randn()
        lo, hi = (None, None) if x0_clip is None else (x0_clip[0].to(device), x0_clip[1].to(device))
        for i in reversed(idxs):
            t_orig = int(sch.timesteps[i])
            out = self.model_out(net, x, t_orig, cond, guidance, amp)
            ab = sch.abar[i].to(device=device, dtype=x.dtype)
            x0, eps = self.to_x0_eps(out, x, ab)
            if lo is not None:
                x0 = torch.maximum(torch.minimum(x0, hi), lo)
            if guide_fn is not None:
                x0 = guide_fn(x0, t_orig, float(ab))
            if lo is not None or guide_fn is not None:
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-8)
            z = randn() if i > 0 else torch.zeros_like(x)
            if method == "ancestral":
                c0 = sch.post_c0[i].to(x)
                ct = sch.post_ct[i].to(x)
                mean = c0 * x0 + ct * x
                x = mean + (0.5 * sch.post_logvar[i].to(x)).exp() * z if i > 0 else mean
            elif method == "ddim":
                abp = sch.abar_prev[i].to(x)
                sigma = eta * ((1 - abp) / (1 - ab) * (1 - ab / abp)).clamp_min(0).sqrt()
                x = abp.sqrt() * x0 + (1 - abp - sigma ** 2).clamp_min(0).sqrt() * eps + sigma * z
            else:
                raise ValueError(method)
        return x


# =========================================================================== EMA
class EMA:
    """EMA of all weights; before `start` steps the EMA just copies the model (decay 0)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999, start: int = 1000):
        self.decay, self.start = decay, start
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        d = 0.0 if step < self.start else self.decay
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)

    def state_dict(self):
        return {"model": self.model.state_dict(), "decay": self.decay, "start": self.start}

    def load_state_dict(self, d):
        self.model.load_state_dict(d["model"])
        self.decay, self.start = d.get("decay", self.decay), d.get("start", self.start)
