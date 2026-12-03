"""CVAE objective for LatentSuperFlex.

    L = recon(decode(x, z ~ q(z|x,y)), y)                 SuperFlex's geometric + IoU loss
      + beta(t) * sum_d max(KL_d(q || p), free_bits)        KL with "free bits" per dimension
      + w_prior * recon(decode(x, z ~ p(z|x)), y)          optional: also train prior samples (GSNN term)

kl_mode (loss.kl_mode):
  joint      the usual CVAE: the KL pulls q and p towards each other (default)
  prior_fit  KL(stopgrad(q) || p): the KL trains ONLY the prior, to cover the codes the
             posterior uses. The posterior and decoder then learn a plain autoencoder of the
             full shape, with nothing pulling the code towards an uninformative one (posterior
             collapse is impossible by construction), and prior samples land where real codes are.
             Free bits do not apply (the prior should fit as closely as it can).

beta is annealed linearly from beta_start to beta over the first anneal_frac of training (KL
warm-up). Free bits stop the KL from being pushed below free_bits nats per dimension, the
standard guard against posterior collapse (the decoder learning to ignore z).

The model's forward pass with `full=` gives the posterior branch; the prior branch is a second
forward pass with z from the prior. Both use the same inner SuperFlex loss (LossGeometric),
so reconstruction is measured exactly as for the K=1 and MHP models.
"""
import torch
import torch.nn as nn

from . import MHP_ROOT  # noqa: F401
from superflex.loss.loss import LossGeometric, subsample_iou_points


def kl_normal(mu_q, logvar_q, mu_p, logvar_p):
    """KL(N(mu_q, var_q) || N(mu_p, var_p)) per dimension, (B, Z)."""
    return 0.5 * (logvar_p - logvar_q + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp() - 1)


class LatentLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.inner = LossGeometric(cfg)
        self.beta = float(cfg.get('beta', 1.0))
        self.beta_start = float(cfg.get('beta_start', 0.0))
        self.anneal_frac = float(cfg.get('beta_anneal_frac', 0.3))
        self.free_bits = float(cfg.get('free_bits', 0.25))
        self.w_prior = float(cfg.get('w_prior_sample', 0.0))
        self.kl_mode = str(cfg.get('kl_mode', 'joint'))
        assert self.kl_mode in ('joint', 'prior_fit'), f'bad loss.kl_mode {self.kl_mode}'
        self.progress = 1.0

    def set_progress(self, p):
        self.progress = float(p)

    def current_beta(self):
        if self.anneal_frac <= 0:
            return self.beta
        t = min(self.progress / self.anneal_frac, 1.0)
        return self.beta_start + (self.beta - self.beta_start) * t

    def forward(self, batch, out_q, out_p=None):
        batch = subsample_iou_points(batch, self.inner.n_samples_iou)
        recon, inner = self.inner(batch, out_q)
        mu_q, logvar_q = out_q['lat_mu_q'], out_q['lat_logvar_q']
        if self.kl_mode == 'prior_fit':
            mu_q, logvar_q = mu_q.detach(), logvar_q.detach()
        kl_d = kl_normal(mu_q, logvar_q, out_q['lat_mu_p'], out_q['lat_logvar_p'])  # (B, Z)
        kl_raw = kl_d.sum(1).mean()
        if self.kl_mode == 'prior_fit':
            kl = kl_d.mean(0).sum()
        else:
            kl = kl_d.mean(0).clamp_min(self.free_bits).sum()  # free bits per dimension, batch-averaged
        beta = self.current_beta()
        loss = recon + beta * kl
        d = {f'rec_{k}': v for k, v in inner.items()}
        if out_p is not None and self.w_prior > 0:
            recon_p, _ = self.inner(batch, out_p)
            loss = loss + self.w_prior * recon_p
            d['rec_prior'] = recon_p.item()
        d.update(recon=recon.item(), kl=kl_raw.item(), kl_active_dims=int((kl_d.mean(0) > 0.1).sum().item()),
                 beta=beta, all=loss.item())
        return loss, d
