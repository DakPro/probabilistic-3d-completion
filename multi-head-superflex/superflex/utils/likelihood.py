"""Likelihood view of a K-hypothesis SuperFlex (Neural-Process style).

The MHP model is a latent-variable model with a discrete latent k in {1..K}: the score head is
the prior pi_k = p(k | x) and hypothesis k is the decoder for that latent. Each hypothesis
defines a soft occupancy over query points,

    p_k(x) = floor + (1 - 2 floor) * sigmoid(-sdf_k(x) / tau),

sdf_k being the SDF of the union of hypothesis k's existing primitives (inf where none exist).
With points independent given k (as in a latent NP), the log-likelihood of the GT occupancy y is

    ell_k = sum_x log p_k(y_x),    log p(y | x) = logsumexp_k(log pi_k + ell_k).

Used by scripts/likelihood_eval.py (evaluation) and by LossMultiHypothesis(wta_mode='mixture')
(training the score head as mixture weights by tempered likelihood).
"""
import math

import torch
import torch.nn.functional as F


def soft_occupancy_loglik(sdf, gt, tau, floor):
    """Per-point log p(gt | soft occupancy). sdf, gt broadcastable; returns float tensor."""
    p = floor + (1 - 2 * floor) * torch.sigmoid(-sdf / tau)
    return torch.where(gt.bool(), p.log(), (1 - p).log())


def mixture_loglik(ell, log_pi):
    """log sum_k pi_k exp(ell_k). ell, log_pi: (B, K) -> (B,)."""
    return torch.logsumexp(ell + log_pi, dim=1)


def responsibilities(ell, log_pi):
    """Posterior p(k | x, y) = pi_k exp(ell_k) / sum_j pi_j exp(ell_j), (B, K)."""
    return torch.softmax(ell + log_pi, dim=1)


def mixture_score_loss(score_logits, ell_bar, temp, use_prior=True):
    """Score-head loss of the tempered mixture likelihood -log sum_k pi_k exp(ell_bar_k / temp).

    ell_bar: (B, K) per-point mean log-likelihood of each hypothesis (no gradient needed).
    Returns (loss, r): loss = CE(r, pi), whose gradient w.r.t. the logits is pi - r, exactly the
    gradient of the tempered mixture NLL; r = responsibilities (detached), used as the geometry
    weights (EM). use_prior=False drops pi from r (then r = softmax(ell_bar / temp), as E9's soft
    targets).
    """
    log_pi = F.log_softmax(score_logits.float(), dim=1)
    a = ell_bar.detach().float() / temp
    r = torch.softmax(a + (log_pi.detach() if use_prior else 0), dim=1)
    loss = -(r * log_pi).sum(1).mean()
    nll = -mixture_loglik(a, log_pi.detach()).mean()
    return loss, r, nll


def normalised_entropy(p, dim=1):
    K = p.shape[dim]
    if K < 2:
        return torch.zeros(p.shape[:dim] + p.shape[dim + 1:], device=p.device)
    return -(p * p.clamp_min(1e-12).log()).sum(dim) / math.log(K)
