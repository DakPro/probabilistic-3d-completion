"""Uncertainty measures for multi-hypothesis (MHP) SuperFlex.

The K hypotheses with score-head probabilities pi_k define a discrete distribution over
completions. From it we derive uncertainty *without* the ground truth, then check the
uncertainty against the ground truth:

  object level: disagreement = 1 - mean pairwise IoU between hypotheses; does it rank
                objects by their actual error (Spearman, sparsification)?
  point level:  occupancy probability p(x) = sum_k pi_k occ_k(x) and its variance
                p(1-p); is it high where the top-1 completion is wrong (AUROC), and in
                unobserved rather than observed regions?
  modes:        are the probabilities calibrated (does the chosen hypothesis win as
                often as its probability says)?
"""
import numpy as np
import torch

from superflex.utils.evaluation import sdfs_from_outdict
from superflex.utils.hypotheses import select_hypothesis


@torch.no_grad()
def hypothesis_occupancy(out, K, points):
    """(B, K, M) bool: is each query point inside hypothesis k's union of primitives."""
    occ = []
    for k in range(K):
        sdfs = sdfs_from_outdict(select_hypothesis(out, k, K), points, device=points.device)
        occ.append(sdfs.min(dim=1).values <= 0)
    return torch.stack(occ, dim=1)


def iou(a, b, dim=-1):
    inter = (a & b).sum(dim).float()
    union = (a | b).sum(dim).float()
    return inter / union.clamp_min(1)


def pairwise_disagreement(occ):
    """1 - mean pairwise IoU between the K hypotheses, (B,). 0 when they agree.
    A pair that is empty on both sides (e.g. nothing predicted in a masked region) agrees:
    IoU 1, not 0. A single hypothesis (K=1) has no disagreement."""
    K = occ.shape[1]
    if K < 2:
        return torch.zeros(occ.shape[0], device=occ.device)
    vals = []
    for i in range(K):
        for j in range(i + 1, K):
            union = (occ[:, i] | occ[:, j]).sum(-1)
            vals.append(torch.where(union > 0, iou(occ[:, i], occ[:, j]), torch.ones_like(union, dtype=torch.float)))
    return 1 - torch.stack(vals, 1).mean(1)


def binary_entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log2() + (1 - p) * (1 - p).log2())


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = x.argsort().argsort().astype(float), y.argsort().argsort().astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum() + 1e-12))


def auroc(score, label):
    """P(score of a positive > score of a negative); ties count half."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n_pos, n_neg = label.sum(), (~label).sum()
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    from scipy.stats import rankdata
    r = rankdata(score)  # average ranks over ties
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


_trapz = getattr(np, 'trapezoid', None) or np.trapz


def sparsification(uncertainty, error, fracs=np.linspace(0, 0.9, 10)):
    """Mean error of the objects kept after removing the most-uncertain fraction f,
    for the uncertainty ordering, the oracle (true-error) ordering and random.
    AUSE = area between uncertainty and oracle curves (lower is better), reported
    relative to random's area (0 = oracle, 1 = no better than random)."""
    u, e = np.asarray(uncertainty, float), np.asarray(error, float)
    n = len(e)
    by_u, by_e = e[np.argsort(-u)], e[np.argsort(-e)]
    curve_u = [by_u[int(round(f * n)):].mean() for f in fracs]
    curve_o = [by_e[int(round(f * n)):].mean() for f in fracs]
    curve_r = [e.mean()] * len(fracs)
    ause = _trapz(np.subtract(curve_u, curve_o), fracs)
    ause_r = _trapz(np.subtract(curve_r, curve_o), fracs)
    return {'fracs': list(map(float, fracs)), 'uncertainty': list(map(float, curve_u)),
            'oracle': list(map(float, curve_o)), 'random': list(map(float, curve_r)),
            'ause': float(ause), 'ause_rel_random': float(ause / max(ause_r, 1e-12))}


def expected_calibration_error(conf, correct, n_bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)
