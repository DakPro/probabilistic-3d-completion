import math

import pytest
import torch

from model.sq.geometry import (bend_forward, bend_inverse, bend_min_radius, decode_points, sdf, surface_points,
                         union_sdf)
from model.sq.rotation import matrix_to_rot6d, rot6d_to_matrix
from model.sq.volume import sq_volume



@pytest.fixture(autouse=True)
def float64_default():
    """Run geometry tests in double precision without leaking the setting into other test modules."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def random_rotation(n, gen):
    q = torch.randn(n, 4, generator=gen)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(n, 3, 3)


def random_params(B=2, P=3, seed=0, deform=True):
    g = torch.Generator().manual_seed(seed)
    scale = 0.05 + 0.15 * torch.rand(B, P, 3, generator=g)
    p = {
        "scale": scale,
        "shape": 0.3 + 1.2 * torch.rand(B, P, 2, generator=g),
        "rotate": random_rotation(B * P, g).reshape(B, P, 3, 3),
        "trans": 0.3 * torch.randn(B, P, 3, generator=g),
        "tapering": torch.zeros(B, P, 2), "bending_k": torch.zeros(B, P, 3), "bending_a": torch.zeros(B, P, 3),
    }
    if deform:
        p["tapering"] = 0.8 * (torch.rand(B, P, 2, generator=g) - 0.5)
        kmax = 0.9 / bend_min_radius(p["scale"], p["tapering"])
        p["bending_k"] = kmax * torch.rand(B, P, 3, generator=g)
        p["bending_a"] = math.pi * (2 * torch.rand(B, P, 3, generator=g) - 1)
    return p


def test_rot6d_roundtrip():
    R = random_rotation(10, torch.Generator().manual_seed(1))
    R2 = rot6d_to_matrix(matrix_to_rot6d(R))
    assert torch.allclose(R, R2, atol=1e-10)
    assert torch.allclose(torch.linalg.det(R2), torch.ones(10), atol=1e-10)


@pytest.mark.parametrize("axis", ["z", "x", "y"])
def test_bend_inverse_is_exact(axis):
    g = torch.Generator().manual_seed(2)
    pts = 0.1 * torch.randn(3, 50, generator=g)
    k, a = torch.tensor(2.5), torch.tensor(0.7)
    out = bend_forward(*pts, k, a, axis)
    back = bend_inverse(*out, k, a, axis)
    for u, v in zip(pts, back):
        assert torch.allclose(u, v, atol=1e-9)


def test_surface_points_have_zero_sdf_rigid_and_deformed():
    ee = torch.linspace(-1.4, 1.4, 15).reshape(1, 1, -1).repeat(1, 1, 1)
    for deform in (False, True):
        p = random_params(deform=deform)
        eta, om = torch.meshgrid(torch.linspace(-1.4, 1.4, 12), torch.linspace(-3, 3, 16), indexing="ij")
        pts = surface_points(p, eta.reshape(1, 1, -1), om.reshape(1, 1, -1))     # (B,P,N,3)
        B, P, N, _ = pts.shape
        for b in range(B):
            for j in range(P):
                one = {k: v[b:b + 1, j:j + 1] for k, v in p.items()}
                s = sdf(pts[b, j][None], one)[0, 0]
                assert s.abs().max() < 2e-3, (deform, b, j, s.abs().max())


def test_zero_deformation_equals_rigid():
    p = random_params(deform=False)
    rigid = {k: v for k, v in p.items() if k not in ("tapering", "bending_k", "bending_a")}
    x = 0.4 * torch.randn(2, 40, 3, generator=torch.Generator().manual_seed(5))
    assert torch.allclose(sdf(x, p), sdf(x, rigid), atol=1e-9)
    eta, om = torch.rand(1, 1, 30) * 2 - 1, torch.rand(1, 1, 30) * 6 - 3
    assert torch.allclose(surface_points(p, eta, om), surface_points(rigid, eta, om), atol=1e-12)


def test_sdf_sign_inside_outside():
    p = random_params(B=1, P=1, deform=True)
    inside = p["trans"][:, :, None, :] + 0.0                     # centre of the primitive
    assert sdf(inside[:, 0], p)[0, 0, 0] < 0
    far = p["trans"][:, 0:1] + 5.0
    assert sdf(far, p)[0, 0, 0] > 0


@pytest.mark.parametrize("e1,e2", [(1.0, 1.0), (0.5, 1.5), (0.3, 0.3)])
def test_volume_matches_monte_carlo(e1, e2):
    scale = torch.tensor([[0.3, 0.2, 0.25]])
    shape = torch.tensor([[e1, e2]])
    p = {"scale": scale[None], "shape": shape[None], "rotate": torch.eye(3)[None, None], "trans": torch.zeros(1, 1, 3)}
    g = torch.Generator().manual_seed(0)
    pts = (torch.rand(1, 400000, 3, generator=g) * 2 - 1) * 0.35
    inside = (sdf(pts, p)[0, 0] < 0).double().mean() * (0.7 ** 3)
    assert abs(inside - sq_volume(scale, shape)[0]) / inside < 0.02


def test_sphere_volume():
    v = sq_volume(torch.tensor([[1.0, 1.0, 1.0]]), torch.tensor([[1.0, 1.0]]))
    assert abs(v.item() - 4 / 3 * math.pi) < 1e-9


def test_decode_points_lie_on_union_surface():
    p = random_params(B=1, P=3, seed=3)
    p["exist"] = torch.ones(1, 3)
    pts = decode_points(p, n_points=512, n_eta=16, n_omega=32)
    assert pts.shape == (1, 512, 3)
    u = union_sdf(pts, p, tau=1e-3)
    assert u.abs().max() < 0.02
