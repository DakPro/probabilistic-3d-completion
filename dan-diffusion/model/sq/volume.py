"""Closed-form volume of a (rigid) superquadric; used as the slot-ordering key."""
import torch


def _lbeta(a, b):
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def sq_volume(scale: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """V = 2 a1 a2 a3 e1 e2 B(e1/2 + 1, e1) B(e2/2, e2/2).

    scale: (..., 3) half-extents, shape: (..., 2) exponents (e1, e2). Deformations are ignored.
    """
    e1, e2 = shape[..., 0], shape[..., 1]
    log_v = (
        torch.log(torch.tensor(2.0, dtype=scale.dtype, device=scale.device))
        + torch.log(scale).sum(-1) + torch.log(e1) + torch.log(e2)
        + _lbeta(e1 / 2 + 1, e1) + _lbeta(e2 / 2, e2 / 2)
    )
    return torch.exp(log_v)
