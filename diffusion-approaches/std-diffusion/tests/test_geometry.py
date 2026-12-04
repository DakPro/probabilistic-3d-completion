"""M1 geometry checks: rot6d round trip, volume formula (both forms, vs Monte-Carlo and mesh), inside-outside
function, overlap filter, decode_points."""
import math

import torch

from std_diffusion import geometry as G


def _random_R(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, Rr = torch.linalg.qr(torch.randn(n, 3, 3, generator=g, dtype=torch.float64))
    Q = Q * torch.sign(torch.diagonal(Rr, dim1=-2, dim2=-1))[:, None, :]
    Q[torch.det(Q) < 0, :, 2] *= -1
    return Q


def test_rot6d_round_trip():
    R = _random_R(1000)
    R2 = G.R_from_rot6d(G.rot6d_from_R(R))
    assert (R2 - R).abs().max() < 1e-6
    # rot6d is the first two columns
    assert torch.equal(G.rot6d_from_R(R)[:, :3], R[:, :, 0])
    # arbitrary 6D vectors decode to proper rotations
    g = torch.Generator().manual_seed(1)
    Rn = G.R_from_rot6d(torch.randn(500, 6, generator=g, dtype=torch.float64))
    I = torch.eye(3, dtype=torch.float64)
    assert (Rn.transpose(-1, -2) @ Rn - I).abs().max() < 1e-10
    assert (torch.det(Rn) - 1).abs().max() < 1e-10


def test_euler_round_trip():
    R = _random_R(500, seed=3)
    R2 = G.R_from_euler_zyx(G.euler_zyx_from_R(R))
    assert (R2 - R).abs().max() < 1e-6


def test_volume_forms_agree_and_ellipsoid():
    g = torch.Generator().manual_seed(0)
    a = torch.rand(2000, 3, generator=g, dtype=torch.float64) * 0.5 + 0.01
    e = torch.rand(2000, 2, generator=g, dtype=torch.float64) * 1.8 + 0.1
    v1, v2 = G.sq_volume(a, e, "paper"), G.sq_volume(a, e, "jaklic")
    assert ((v1 - v2).abs() / v1).max() < 1e-10
    assert ((G.log_sq_volume(a, e).exp() - v1).abs() / v1).max() < 1e-10
    ell = G.sq_volume(a[:5], torch.ones(5, 2, dtype=torch.float64))
    assert torch.allclose(ell, 4 / 3 * math.pi * a[:5].prod(-1), rtol=1e-12)
    # e1=e2=1 -> ellipsoid; e -> 0 -> box 8 a1 a2 a3
    box = G.sq_volume(a[:5], torch.full((5, 2), 1e-4, dtype=torch.float64))
    assert torch.allclose(box, 8 * a[:5].prod(-1), rtol=1e-3)


def test_volume_matches_monte_carlo_and_mesh():
    a = torch.tensor([[0.3, 0.2, 0.1], [0.1, 0.4, 0.2], [0.2, 0.2, 0.2], [0.05, 0.3, 0.02], [0.25, 0.05, 0.15]],
                     dtype=torch.float64)
    e = torch.tensor([[1.0, 1.0], [0.1, 0.1], [1.9, 1.9], [0.3, 1.5], [1.4, 0.2]], dtype=torch.float64)
    V = G.sq_volume(a, e)
    mc = G.mc_volume(a, e, n=2_000_000, seed=0)
    assert ((mc - V).abs() / V).max() < 5e-3, (mc, V)
    # the parametric mesh converges slowly for very boxy primitives (e ~ 0.1); check the others
    m = (e.min(-1).values >= 0.2)
    mv = G.mesh_volume(a[m], e[m])
    assert ((mv - V[m]).abs() / V[m]).max() < 5e-3, (mv, V[m])


def _one_prim(a, e, R=None, t=None):
    R = torch.eye(3)[None, None] if R is None else R[None, None].float()
    t = torch.zeros(1, 1, 3) if t is None else torch.as_tensor(t, dtype=torch.float32).reshape(1, 1, 3)
    return {"scale": torch.tensor(a, dtype=torch.float32).reshape(1, 1, 3),
            "shape": torch.tensor(e, dtype=torch.float32).reshape(1, 1, 2), "rotate": R, "trans": t,
            "exist": torch.ones(1, 1, 1)}


def test_inside_outside_on_surface_samples():
    R = _random_R(1, seed=5)[0]
    p = _one_prim([0.3, 0.1, 0.2], [0.4, 1.2], R, [0.1, -0.2, 0.3])
    S = G.surface_points(p, per_prim=500)                 # (1, 1, 500, 3)
    F = G.inside_outside(S[0], p)                          # (1, 1, 500)
    assert (F - 1).abs().max() < 1e-3
    c = G.inside_outside(p["trans"], p)
    assert c.item() < 1e-6
    far = G.inside_outside(p["trans"] + 1.0, p)
    assert far.item() > 1


def test_decode_points_overlap_filter():
    # two overlapping boxes-ish primitives + one invalid slot far away
    p = {"scale": torch.tensor([[[0.3, 0.1, 0.1], [0.1, 0.3, 0.1], [0.2, 0.2, 0.2]]]),
         "shape": torch.tensor([[[0.3, 0.3], [0.3, 0.3], [1.0, 1.0]]]),
         "rotate": torch.eye(3).expand(1, 3, 3, 3).clone(),
         "trans": torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]]),
         "exist": torch.tensor([[[1.0], [1.0], [0.0]]])}
    pts, lab = G.decode_points(p, n_points=1024, per_prim=800, return_labels=True)
    assert pts.shape == (1, 1024, 3) and torch.isfinite(pts).all()
    assert (lab < 2).all() and (lab >= 0).all()           # invalid slot never contributes
    assert pts.abs().max() < 0.31
    F = G.inside_outside(pts, p)[0]                        # (K, M)
    other = F[torch.where(lab[0] == 0, 1, 0), torch.arange(1024)]
    assert (other >= 1.0 - 1e-6).all()                    # no output point strictly inside the other primitive
    # without the filter, some points do lie inside the other primitive
    pts2, lab2 = G.decode_points(p, n_points=1024, per_prim=800, overlap_filter=False, return_labels=True)
    F2 = G.inside_outside(pts2, p)[0]
    other2 = F2[torch.where(lab2[0] == 0, 1, 0), torch.arange(1024)]
    assert (other2 < 1.0).any()


def test_decode_points_on_fits(train_params):
    sub = G.index_params(train_params, slice(0, 4))
    pts = G.decode_points(sub, n_points=2048, per_prim=500)
    assert pts.shape == (4, 2048, 3) and torch.isfinite(pts).all()
    # distinct points (FPS of >2048 candidates)
    assert all(torch.unique(pts[b], dim=0).shape[0] > 2000 for b in range(4))


def test_fps_spread():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 5000, 3, generator=g)
    idx = G.fps(x, 64)
    assert idx.shape == (2, 64)
    assert all(torch.unique(idx[b]).numel() == 64 for b in range(2))
    sel = torch.gather(x, 1, idx[..., None].expand(-1, -1, 3))
    d = torch.cdist(sel, sel) + torch.eye(64) * 10
    assert d.min() > 0.1                                 # well spread, unlike 64 random points
