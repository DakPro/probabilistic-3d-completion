"""Majority-vote shape of K superquadric completions: the points inside more than half of them.

The vote shape is not a set of primitives, so it is represented as
  * occupancy:   p(x) > 0.5 at any points (p = fraction of the K completions containing x), and
  * a mesh:      marching cubes on p over a regular grid, at level 0.5,
  * surface pts: area-weighted samples on that mesh (for Chamfer distance).
The same functions serve eval.py (A1_vote_*, A3_vote_*) and visualisation.

    p = vote_fraction(outdict, pts)                       # (N,) in [0, 1]
    verts, faces = vote_mesh(outdict, bound=0.7, res=128)
    surf = sample_mesh_points(verts, faces, 2048)         # (2048, 3) torch tensor
"""
import numpy as np
import torch
from skimage.measure import marching_cubes

from superflex.loss.utils import sdf_batch


@torch.no_grad()
def vote_fraction(outdict: dict, pts: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    """(N,) fraction of the K completions (batch dim of outdict) whose active primitives contain pts."""
    K = outdict["scale"].shape[0]
    active = (outdict["exist"].reshape(K, -1) > 0.5).unsqueeze(-1)  # (K, P, 1)
    out = []
    for i in range(0, len(pts), chunk):
        q = pts[i:i + chunk]
        sdfs = sdf_batch(q.unsqueeze(0).expand(K, -1, -1), outdict)  # (K, P, n)
        out.append(((sdfs < 0) & active).any(dim=1).float().mean(dim=0))
    return torch.cat(out)


@torch.no_grad()
def vote_mesh(outdict: dict, bound: float = 0.7, res: int = 128):
    """Marching cubes of the vote fraction at 0.5 over [-bound, bound]^3. Returns (verts (V, 3) numpy,
    faces (F, 3) numpy); raises ValueError if no grid point is inside the vote shape."""
    dev = outdict["scale"].device
    lin = torch.linspace(-bound, bound, res, device=dev)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), dim=-1).reshape(-1, 3)
    p = vote_fraction(outdict, grid).reshape(res, res, res).cpu().numpy()
    if not (p > 0.5).any():
        raise ValueError("empty vote shape")
    p = np.pad(p, 1)  # close the surface at the box boundary
    step = 2 * bound / (res - 1)
    verts, faces, _, _ = marching_cubes(p, level=0.5, spacing=(step,) * 3)
    return verts - bound - step, faces


def sample_mesh_points(verts, faces, n: int, generator: torch.Generator | None = None, device="cpu") -> torch.Tensor:
    """(n, 3) points spread uniformly over the mesh surface (area-weighted triangles)."""
    v = torch.as_tensor(verts, dtype=torch.float32)
    f = torch.as_tensor(faces.astype(np.int64))
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = torch.linalg.cross(b - a, c - a).norm(dim=1)
    tri = torch.multinomial(area, n, replacement=True, generator=generator)
    r1, r2 = torch.rand(n, 1, generator=generator), torch.rand(n, 1, generator=generator)
    s = r1.sqrt()
    pts = (1 - s) * a[tri] + s * (1 - r2) * b[tri] + s * r2 * c[tri]
    return pts.to(device)
