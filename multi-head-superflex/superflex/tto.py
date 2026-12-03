"""Test-time refinement (TTO) of SuperFlex / multi-hypothesis predictions from the PARTIAL input only.

The upstream optimiser (superflex/optimization.py) refines primitives against the object's
full occupancy (-log IoU on 100k labelled volume points) and the bounding box of the input.
That is how the pseudo-GT was made, but at test time on a partial scan we only have the
observed surface points. Here each hypothesis is refined with

  fit    the observed points should lie on the surface of the existing primitives:
         mean over input points of a soft-min over primitives of |sdf| (truncated)
  prior  stay close to the network's prediction (normalised squared offsets of
         translation, log-scale, rotation, shape exponents, tapering)

Primitives that explain no observed point (e.g. the hidden backrest) receive gradient only
from the prior, so the hypotheses keep their own completion of the unobserved part while
the observed part (legs, seat) is fitted more tightly.

The fit residual after refinement, r_k = mean min_prim |sdf| over the input points, says how
well hypothesis k explains the observation; softmax(-r_k / T) is a likelihood-style
probability over hypotheses that does not need the (chance-level) score head.

  refiner = PartialRefiner(steps=200)
  out_refined, info = refiner(out, points, K)     # out: model(points), rows b*K+k
  info['residual_before'], info['residual_after']   # (B, K)
"""
import math

import torch

from superflex.loss.utils import sdf_batch

_SHAPE_MIN, _SHAPE_MAX = 0.1, 1.9


def _skew(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                        torch.stack([w[..., 2], z, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def axis_angle_to_matrix(w):
    """(..., 3) axis-angle -> (..., 3, 3) rotation (matrix exponential; exact and differentiable at 0)."""
    return torch.linalg.matrix_exp(_skew(w))


def existing_mask(out):
    """(R, N) bool: primitives with exist > 0.5, always keeping each row's most likely one."""
    e = out['exist'].squeeze(-1)
    m = e > 0.5
    m[torch.arange(e.shape[0], device=e.device), e.argmax(1)] = True
    return m


def fit_residual(out, points, mask=None, use_floor=True):
    """(R,) mean over input points of the distance to the nearest existing primitive surface."""
    o = dict(out)
    o['scale'] = out['scale'].clamp_min(0.01)
    sdf = sdf_batch(points, o, use_floor=use_floor).abs()  # (R, N, M)
    mask = existing_mask(out) if mask is None else mask
    sdf = sdf + (~mask)[..., None].float() * 1e3
    return sdf.min(dim=1).values.mean(dim=1)


class PartialRefiner:
    def __init__(self, steps=200, lr=5e-3, w_prior=0.1, tau=0.01, truncation=0.05,
                 sigma_t=0.05, sigma_s=0.2, sigma_r=0.2, sigma_e=1.0, sigma_tap=0.5):
        self.steps, self.lr, self.w_prior = steps, lr, w_prior
        self.tau, self.truncation = tau, truncation
        self.sig = dict(t=sigma_t, s=sigma_s, r=sigma_r, e=sigma_e, tap=sigma_tap)

    def _build(self, base, p):
        o = dict(base['rest'])
        o['trans'] = base['t'] + p['t']
        o['scale'] = (base['log_s'] + p['s']).exp().clamp_min(0.01)
        o['rotate'] = base['R'] @ axis_angle_to_matrix(p['r'])
        o['shape'] = _SHAPE_MIN + (_SHAPE_MAX - _SHAPE_MIN) * torch.sigmoid(base['logit_e'] + p['e'])
        if 'tap' in base:
            o['tapering'] = torch.tanh(base['tap'] + p['tap'])
        return o

    def _losses(self, base, p, x, mask):
        o = self._build(base, p)
        sdf = sdf_batch(x, o, use_floor=True).abs()  # (R, N, M)
        sdf = sdf + (~mask)[..., None].float() * 1e3
        d = -self.tau * torch.logsumexp(-sdf / self.tau, dim=1)  # soft-min over primitives, (R, M)
        fit = 16 * (self.truncation * torch.tanh(d / self.truncation)).mean(1)
        n = mask.sum(1).clamp_min(1).float()
        prior = sum((p[k] / self.sig[k]).pow(2).sum(-1).mean(1) for k in p) * mask.shape[1] / n
        return fit, self.w_prior * prior

    def __call__(self, out, points, K=1):
        """out: model output with R = B*K rows (sample-major); points: (B, M, 3) input.
        Returns (refined out_dict, info) — refined tensors are detached."""
        R = out['scale'].shape[0]
        x = points.float()
        if x.shape[0] != R:
            x = x.repeat_interleave(R // x.shape[0], dim=0)
        x = x.detach()
        mask = existing_mask(out).detach()
        keys = ('scale', 'shape', 'rotate', 'trans', 'tapering')
        base = {'rest': {k: v.detach() for k, v in out.items() if torch.is_tensor(v) and k not in keys
                         and k != 'score_logits' and v.shape[:1] == (R,)},
                't': out['trans'].detach().float(),
                'log_s': out['scale'].detach().float().clamp_min(0.01).log(),
                'R': out['rotate'].detach().float(),
                'logit_e': torch.logit(((out['shape'].detach().float() - _SHAPE_MIN) / (_SHAPE_MAX - _SHAPE_MIN))
                                       .clamp(1e-4, 1 - 1e-4))}
        dims = {'t': 3, 's': 3, 'r': 3, 'e': 2}
        if 'tapering' in out:
            base['tap'] = torch.atanh(out['tapering'].detach().float().clamp(-0.999, 0.999))
            dims['tap'] = 2
        N = out['scale'].shape[1]
        with torch.enable_grad():
            p = {k: torch.zeros(R, N, d, device=x.device, requires_grad=True) for k, d in dims.items()}
            opt = torch.optim.Adam(p.values(), lr=self.lr)
            with torch.no_grad():
                before = fit_residual(self._build(base, p), x, mask)
            best_loss = torch.full((R,), math.inf, device=x.device)
            best = {k: v.detach().clone() for k, v in p.items()}
            for _ in range(self.steps):
                opt.zero_grad()
                fit, prior = self._losses(base, p, x, mask)
                loss = fit + prior
                with torch.no_grad():  # keep each row's best iterate (rows are independent)
                    better = loss < best_loss
                    best_loss = torch.where(better, loss, best_loss)
                    for k in p:
                        best[k][better] = p[k][better]
                loss.sum().backward()
                opt.step()
        with torch.no_grad():  # the last step's result has not been scored yet
            final = {k: v.detach() for k, v in p.items()}
            fit, prior = self._losses(base, final, x, mask)
            better = fit + prior < best_loss
            for k in best:
                best[k][better] = final[k][better]
            o = self._build(base, best)
            after = fit_residual(o, x, mask)
        refined = dict(out)
        refined.update({k: v.detach() for k, v in o.items()})
        B = R // K
        info = {'residual_before': before.view(B, K), 'residual_after': after.view(B, K),
                'moved_t': best['t'].norm(dim=-1).mul(mask).sum(1).div(mask.sum(1)).view(B, K)}
        return refined, info


def residual_probs(residual, temperature):
    """(B, K) probabilities softmax(-residual / T)."""
    return torch.softmax(-residual / temperature, dim=-1)
