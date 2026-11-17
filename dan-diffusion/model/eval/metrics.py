"""Point-cloud metrics for completion: Chamfer, F-score, one-sided (partial -> completion), TMD diversity."""
from typing import Dict, Sequence

import torch


def _nn_dist(a: torch.Tensor, b: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """For each point in a (N,3): distance to its nearest neighbour in b (M,3)."""
    out = []
    for i in range(0, a.shape[0], chunk):
        out.append(torch.cdist(a[i:i + chunk], b).min(dim=1).values)
    return torch.cat(out)


def chamfer(pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
    """pred (N,3), gt (M,3). accuracy = pred->gt, completeness = gt->pred."""
    acc, comp = _nn_dist(pred, gt), _nn_dist(gt, pred)
    return {
        "accuracy": acc.mean().item(), "completeness": comp.mean().item(),
        "chamfer_l1": 0.5 * (acc.mean() + comp.mean()).item(),
        "chamfer_l2": (acc.pow(2).mean() + comp.pow(2).mean()).item(),
    }


def fscore(pred: torch.Tensor, gt: torch.Tensor, threshold: float = 0.02) -> float:
    p = (_nn_dist(pred, gt) < threshold).float().mean()
    r = (_nn_dist(gt, pred) < threshold).float().mean()
    return (2 * p * r / (p + r).clamp_min(1e-8)).item()


def one_sided(partial: torch.Tensor, completion: torch.Tensor) -> Dict[str, float]:
    """How well the completion explains the observed points (UCD = mean, UHD = max of partial -> completion)."""
    d = _nn_dist(partial, completion)
    return {"ucd": d.mean().item(), "uhd": d.max().item()}


def tmd(samples: Sequence[torch.Tensor]) -> float:
    """Total mutual difference: mean pairwise Chamfer-L1 between multiple completions of one input (diversity)."""
    S = len(samples)
    if S < 2:
        return 0.0
    vals = [chamfer(samples[i], samples[j])["chamfer_l1"] for i in range(S) for j in range(i + 1, S)]
    return sum(vals) / len(vals)
