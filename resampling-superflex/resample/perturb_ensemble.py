"""Wrap a deterministic (K=1) SuperFlex so it behaves like a K-hypothesis model.

forward(x) runs the model on K perturbed variants of each input (resample.perturb) and
returns the out_dict in multi-head SuperFlex's folded layout: per-primitive tensors have
leading dim B*K (row b*K + k), plus score_logits (B, K). All variants are equally likely,
so the logits are zero (uniform probabilities) except that variant 0 (the unperturbed input)
gets a tiny bonus: "top-1" is then the plain SuperFlex prediction, i.e. the baseline.

This means multi-head-superflex/scripts/uncertainty_eval.collect/summarise, the plotting
helpers and superflex.utils.uncertainty all work on the ensemble with no changes.
"""
import torch
from torch import nn

from .perturb import PerturbConfig, make_variants


class PerturbEnsemble(nn.Module):
    def __init__(self, model, K, cfg=None, chunk=32, seed=0):
        super().__init__()
        self.model, self.K, self.cfg, self.chunk, self.seed = model, K, cfg or PerturbConfig(), chunk, seed
        self.last_inputs = None  # (B*K, N, 3) variants of the last forward, for figures

    @torch.no_grad()
    def forward(self, x):
        B = x.shape[0]
        gen = torch.Generator().manual_seed(self.seed)
        xs = make_variants(x, self.K, self.cfg, gen)
        self.last_inputs = xs
        starts = range(0, xs.shape[0], self.chunk)
        outs = [self.model(xs[i:i + self.chunk]) for i in starts]
        sizes = [min(self.chunk, xs.shape[0] - i) for i in starts]
        out = {}
        for key, v0 in outs[0].items():
            per_row = torch.is_tensor(v0) and v0.dim() > 0 and all(
                torch.is_tensor(o[key]) and o[key].shape[0] == s for o, s in zip(outs, sizes))
            out[key] = torch.cat([o[key] for o in outs]) if per_row else v0
        logits = torch.zeros(B, self.K, device=x.device)
        if self.cfg.keep_original:
            logits[:, 0] = 1e-3
        out['score_logits'] = logits
        return out
