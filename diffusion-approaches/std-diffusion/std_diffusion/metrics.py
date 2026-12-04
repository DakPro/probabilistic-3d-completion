"""Generative-model metrics on point clouds, following the PointFlow / LION protocol (paper §4: 1-NNA-CD and
COV-CD on 2048-point clouds; we also report MMD-CD).

Chamfer: CD(X, Y) = mean_x min_y ||x-y||^2 + mean_y min_x ||x-y||^2  (squared L2, sum of both directions,
as PointFlow/LION). `chamfer_l1` (mean Euclidean, halved) is reported alongside for the team's convention.
Generic: works on any (N, P, 3) tensors.
"""
from __future__ import annotations

import torch


def _nn2(X, Y):
    d2 = torch.cdist(X.float(), Y.float()).pow(2)
    return d2.min(2).values, d2.min(1).values


def chamfer(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Batched pairs X (B, N, 3), Y (B, M, 3) -> squared-L2 CD (B,) (PointFlow / LION)."""
    a, b = _nn2(X, Y)
    return a.mean(1) + b.mean(1)


def chamfer_l1(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Batched pairs -> 0.5 (mean NN distance both ways) (B,) (model-evaluation-standard convention)."""
    a, b = _nn2(X, Y)
    return 0.5 * (a.clamp_min(0).sqrt().mean(1) + b.clamp_min(0).sqrt().mean(1))


@torch.no_grad()
def pairwise_cd(S: torch.Tensor, R: torch.Tensor, batch=None, device=None, kind: str = "l2") -> torch.Tensor:
    """|S| x |R| Chamfer matrix. S (Ns, P, 3), R (Nr, P, 3). batch pairs per cdist call (64 on GPU, 8 on CPU
    to stay < 200 MB)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    batch = batch or (64 if str(device).startswith("cuda") else 8)
    S, R = S.to(device).float(), R.to(device).float()
    M = torch.zeros(S.shape[0], R.shape[0])
    for i in range(S.shape[0]):
        x = S[i:i + 1]
        for j in range(0, R.shape[0], batch):
            y = R[j:j + batch]
            fn = chamfer if kind == "l2" else chamfer_l1
            M[i, j:j + y.shape[0]] = fn(x.expand(y.shape[0], -1, -1), y).cpu()
    return M


def knn_1nna(Mxx: torch.Tensor, Mxy: torch.Tensor, Myy: torch.Tensor) -> float:
    """1-NN two-sample classifier accuracy (Lopez-Paz & Oquab; PointFlow `knn` with k=1). S = label 1, R = label 0.
    Mxx: S-S, Mxy: S-R, Myy: R-R. 50% is ideal."""
    n0, n1 = Mxx.shape[0], Myy.shape[0]
    label = torch.cat([torch.ones(n0), torch.zeros(n1)])
    M = torch.cat([torch.cat([Mxx, Mxy], 1), torch.cat([Mxy.t(), Myy], 1)], 0)
    M = M + torch.diag(torch.full((n0 + n1,), float("inf")))
    idx = M.argmin(1)
    pred = label[idx]
    return float((pred == label).float().mean())


def mmd_cov_1nna(S: torch.Tensor, R: torch.Tensor, kind: str = "l2", batch=None, device=None, matrices=None) -> dict:
    """S = generated (Ns, P, 3), R = reference (Nr, P, 3). Returns MMD-CD (lower better), COV-CD (higher, %),
    1-NNA-CD (%, 50 ideal). `matrices` = {"sr", "ss", "rr"} reuses precomputed Chamfer matrices."""
    Msr = pairwise_cd(S, R, batch, device, kind) if matrices is None else matrices["sr"]
    Mss = pairwise_cd(S, S, batch, device, kind) if matrices is None else matrices["ss"]
    Mrr = pairwise_cd(R, R, batch, device, kind) if matrices is None else matrices["rr"]
    mmd = float(Msr.min(0).values.mean())                  # for each reference, closest sample
    cov = float(Msr.argmin(1).unique().numel() / R.shape[0])   # fraction of refs that are some sample's NN
    nna = knn_1nna(Mss, Msr, Mrr)
    return {"MMD-CD": mmd, "COV-CD": 100.0 * cov, "1-NNA-CD": 100.0 * nna, "n_S": int(S.shape[0]),
            "n_R": int(R.shape[0])}


# aliases matching flex-diffusion/flex_diffusion/metrics.py (for the later merge)
cd_matrix = pairwise_cd


def normalize_lion(X: torch.Tensor) -> torch.Tensor:
    from .geometry import normalize_unit
    return normalize_unit(X)
