"""Point-cloud generation metrics (PointFlow / LION protocol). Generic (no superquadric code).

chamfer:      squared-L2 CD summed over both directions (mean over points in each direction), as in PointFlow/LION
chamfer_l1:   0.5 * (mean NN distance a->b + b->a)
mmd_cov_1nna: MMD-CD, COV-CD and 1-NNA-CD between sample set S and reference set R.
"""
from __future__ import annotations

import torch


def _nn(a: torch.Tensor, b: torch.Tensor):
    """a (B,N,3), b (B,M,3) -> squared NN distances a->b (B,N) and b->a (B,M)."""
    d = torch.cdist(a, b) ** 2
    return d.min(2).values, d.min(1).values


def chamfer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(B,N,3),(B,M,3) -> (B,) mean_a min_b |a-b|^2 + mean_b min_a |a-b|^2."""
    da, db = _nn(a, b)
    return da.mean(1) + db.mean(1)


def chamfer_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    da, db = _nn(a, b)
    return 0.5 * (da.clamp_min(0).sqrt().mean(1) + db.clamp_min(0).sqrt().mean(1))


@torch.no_grad()
def cd_matrix(A: torch.Tensor, B: torch.Tensor, kind: str = "l2", batch: int = 32, device=None) -> torch.Tensor:
    """(|A|,|B|) pairwise Chamfer matrix. A (Na,N,3), B (Nb,M,3)."""
    device = device or A.device
    fn = chamfer if kind == "l2" else chamfer_l1
    out = torch.zeros(A.shape[0], B.shape[0], dtype=torch.float64)
    Bd = B.to(device)
    for i in range(A.shape[0]):
        a = A[i:i + 1].to(device)
        for j in range(0, B.shape[0], batch):
            b = Bd[j:j + batch]
            out[i, j:j + b.shape[0]] = fn(a.expand(b.shape[0], -1, -1), b).double().cpu()
    return out


def mmd_cov(M_sr: torch.Tensor) -> dict:
    """M_sr (|S|,|R|). MMD = mean_r min_s M; COV = #distinct nearest r over s / |R|."""
    mmd = M_sr.min(0).values.mean().item()
    cov = M_sr.argmin(1).unique().numel() / M_sr.shape[1]
    return {"mmd": mmd, "cov": cov}


def one_nna(M_ss: torch.Tensor, M_rr: torch.Tensor, M_sr: torch.Tensor) -> dict:
    """Leave-one-out 1-NN two-sample accuracy over S u R (ideal 0.5)."""
    ns, nr = M_ss.shape[0], M_rr.shape[0]
    top = torch.cat([M_ss, M_sr], 1)
    bot = torch.cat([M_sr.t(), M_rr], 1)
    M = torch.cat([top, bot], 0).clone()
    M.fill_diagonal_(float("inf"))
    lab = torch.cat([torch.ones(ns), torch.zeros(nr)])
    pred = lab[M.argmin(1)]
    acc = (pred == lab).float()
    return {"1nna": acc.mean().item(), "1nna_s": acc[:ns].mean().item(), "1nna_r": acc[ns:].mean().item()}


@torch.no_grad()
def mmd_cov_1nna(S: torch.Tensor, R: torch.Tensor, kind: str = "l2", batch: int = 32, device=None) -> dict:
    """All three metrics for point sets S (Ns,N,3), R (Nr,N,3). Returns {mmd, cov, 1nna, 1nna_s, 1nna_r}."""
    M_sr = cd_matrix(S, R, kind, batch, device)
    M_ss = cd_matrix(S, S, kind, batch, device)
    M_rr = cd_matrix(R, R, kind, batch, device)
    out = {**mmd_cov(M_sr), **one_nna(M_ss, M_rr, M_sr), "n_s": S.shape[0], "n_r": R.shape[0], "kind": kind}
    out.update({"MMD-CD": out["mmd"], "COV-CD": 100.0 * out["cov"], "1-NNA-CD": 100.0 * out["1nna"]})  # std keys
    return out


def pairwise_cd(S: torch.Tensor, R: torch.Tensor, batch=None, device=None, kind: str = "l2") -> torch.Tensor:
    """std-diffusion name/argument order for cd_matrix."""
    return cd_matrix(S, R, kind, batch or 32, device)


def knn_1nna(Mxx: torch.Tensor, Mxy: torch.Tensor, Myy: torch.Tensor) -> float:
    """std-diffusion name: 1-NNA accuracy (fraction) from the three Chamfer matrices."""
    return one_nna(Mxx, Myy, Mxy)["1nna"]


def normalize_lion(X: torch.Tensor) -> torch.Tensor:
    """LION-style per-shape normalisation: centre the bbox, scale to unit max-abs. X (B,N,3)."""
    lo, hi = X.min(1, keepdim=True).values, X.max(1, keepdim=True).values
    Y = X - (lo + hi) / 2
    return Y / Y.abs().amax((1, 2), keepdim=True).clamp_min(1e-8)
