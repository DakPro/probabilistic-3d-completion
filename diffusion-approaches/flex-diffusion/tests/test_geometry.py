"""M1 geometry checks: closed-form volumes vs mesh volume, M_zz, rotations, sdf sign convention, overlap filter,
decode_points, FPS. CPU, float64."""
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import load_val_params, prim
from flex_diffusion import geometry as G


def test_sq_volume_forms_and_moments():
    a = torch.ones(3, dtype=torch.float64)
    e = torch.ones(2, dtype=torch.float64)
    assert abs(G.sq_volume(a, e).item() - 4 * math.pi / 3) < 1e-12           # unit ball
    assert abs(G.sq_mzz(a, e).item() - 4 * math.pi / 15) < 1e-12              # ellipsoid check (PLAN 2.3)
    g = torch.Generator().manual_seed(0)
    A = torch.rand(100, 3, generator=g, dtype=torch.float64) * 0.4 + 0.01
    E = torch.rand(100, 2, generator=g, dtype=torch.float64) * 1.8 + 0.1
    rel = (G.sq_volume(A, E) / G.sq_volume_jaklic(A, E) - 1).abs().max()
    assert rel < 1e-12                                                        # Eq. 2 == Jaklic form
    # cube limit: e -> 0 gives 8 a1 a2 a3
    assert abs(G.sq_volume(a, torch.tensor([1e-3, 1e-3], dtype=torch.float64)).item() / 8 - 1) < 1e-2
    # M_zz of a box-like SQ ~ int z^2 over a cube = 8/3
    assert abs(G.sq_mzz(a, torch.tensor([1e-3, 1e-3], dtype=torch.float64)).item() / (8 / 3) - 1) < 1e-2


def _random_prims(n, seed, ybend, xzbend=False):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = rng.uniform(0.05, 0.3, 3)
        e = rng.uniform(0.1, 1.9, 2)
        tap = rng.uniform(-0.8, 0.8, 2)
        k = np.zeros(3)
        al = rng.uniform(-np.pi, np.pi, 3)
        mr = G.bend_min_radius(torch.tensor(a), torch.tensor(tap)).numpy()
        if ybend:
            k[2] = rng.uniform(0.2, 0.95) / mr[2]
        if xzbend:
            k[:2] = rng.uniform(0.2, 0.95, 2) / mr[:2]
        out.append(prim(a, e, tap, k, al))
    return G.cat(out)


@pytest.mark.parametrize("ybend", [False, True], ids=["taper_only", "taper+ybend"])
def test_flex_volume_exact_for_taper_and_y_bend(ybend):
    """PLAN M1: rel. error of V_flex vs mesh volume < 1e-4 for taper-only and taper + y-bend (exact formula),
    including box-like (eps = 0.1) primitives and bends up to 0.95 of SuperFlex's curvature bound."""
    p = _random_prims(6, 1 + int(ybend), ybend)
    p = G.cat([p, prim([0.02, 0.3, 0.14], [0.1, 0.13], [0.17, 0.02], [0, 0, 1.06], [0, 0, -1.54])])  # real worst case
    vm = G.mesh_volume(p, 256, 512, richardson=True)
    vf = G.params_flex_volume(p)
    rel = ((vf - vm).abs() / vm).max().item()
    assert rel < 1e-4, rel
    # ignoring the deformation is clearly worse (taper changes the volume at second order)
    vs = G.params_sq_volume(p)
    assert ((vs - vm).abs() / vm).max().item() > 10 * rel


def test_flex_volume_xz_bends_are_only_approximate():
    """Documented limitation: the later x and z bends are ignored (second order)."""
    p = _random_prims(3, 7, True, xzbend=True)
    vm = G.mesh_volume(p, 128, 256, richardson=True)
    rel = ((G.params_flex_volume(p) - vm).abs() / vm).max().item()
    assert 1e-4 < rel < 0.2


def test_mesh_volume_matches_numpy_reference():
    """The batched torch port reproduces tests/volcheck_numpy.py (same deformation, independent code)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("vc", Path(__file__).with_name("volcheck_numpy.py"))
    src = open(spec.origin).read().split("rng=np.random")[0]
    ns = {}
    exec(src, ns)
    a, e, tap, k, al = [0.2, 0.12, 0.25], [0.8, 1.1], [0.3, -0.4], [0.9, 0.6, 1.4], [0.3, -1.2, 2.0]
    vn = ns["mesh_vol"](np.array(a), np.array(e), np.array(tap), np.array(k), np.array(al), n=400)
    vt = G.mesh_volume(prim(a, e, tap, k, al), 256, 512, richardson=True).item()
    assert abs(vt / vn - 1) < 2e-4


def test_mesh_volume_pose_invariant_and_undeformed():
    p = prim([0.2, 0.1, 0.05], [0.1, 0.1], [0, 0], [0, 0, 0], [0, 0, 0])
    v = G.params_sq_volume(p)
    assert ((G.mesh_volume(p, 256, 512, richardson=True) - v).abs() / v).item() < 1e-5   # box-like, eps = 0.1
    R = G.mat_from_euler_zyx(torch.tensor([[[0.3, -0.7, 1.1]]], dtype=torch.float64))
    q = dict(prim([0.2, 0.1, 0.15], [0.5, 1.2], [0.3, 0.1], [0.5, 0.2, 1.0], [0.1, 0.2, 0.3]))
    q2 = dict(q, rotate=R, trans=torch.tensor([[[0.3, -0.2, 0.5]]], dtype=torch.float64))
    v1 = G.mesh_volume(q, 128, 256, local=False)
    v2 = G.mesh_volume(q2, 128, 256, local=False)
    assert ((v1 - v2).abs() / v1).item() < 1e-10


def test_rotations_round_trip():
    g = torch.Generator().manual_seed(0)
    R = torch.linalg.qr(torch.randn(200, 3, 3, generator=g, dtype=torch.float64))[0]
    R = R * torch.sign(torch.linalg.det(R))[:, None, None]
    assert (G.mat_from_rot6d(G.rot6d_from_mat(R)) - R).abs().max() < 1e-12
    assert (G.mat_from_euler_zyx(G.euler_zyx_from_mat(R)) - R).abs().max() < 1e-10
    real = load_val_params(16)["rotate"].reshape(-1, 3, 3)
    assert (G.mat_from_rot6d(G.rot6d_from_mat(real)) - real).abs().max() < 1e-6   # npz stores float32 R


def test_sdf_sign_convention_on_real_primitives():
    """Points on primitive k: sdf_k ~ 0. SuperFlex's sdf_batch is not exactly 0 on the surface: it returns
    safe_mul(r0, 1 - f) = r0 (1 - f) + 1e-4, and safe_pow clamps (x/a1)^2 etc. at 1e-3, which near the caps of
    box-like primitives biases the sdf by up to ~2-3% of r0. So 'zero' = median |sdf| < 5e-4 and max < 4% r0.
    Deformed images of the scaled-down SQ (lam=0.6; taper rescaled so the
    deformation is the same map) are inside (< 0); of the scaled-up SQ (lam=1.3) outside (> 0)."""
    p = G.sanitize(load_val_params(24))
    act = G.active_mask(p)
    ee, oo = G.param_grid(p, 12, 12, closed=False)
    U = G._U()

    def pts(lam):
        return U.parametric_to_points_extended(p["trans"], p["rotate"], p["scale"] * lam, p["shape"],
                                               p["tapering"] * lam, p["bending_k"], p["bending_a"], ee, oo)

    B, P = act.shape
    on, inn, out = pts(1.0), pts(0.6), pts(1.3)
    # injectivity margin for the scaled-up body (bends close to the bound may fold at 1.3x)
    ok_out = act & ((p["bending_k"] * G.bend_min_radius(p["scale"], p["tapering"]) * 1.3) < 0.9).all(-1) \
        & ((p["tapering"].abs() * 1.3) < 0.95).all(-1)
    meds = []
    for b in range(B):
        for k in torch.nonzero(act[b]).flatten().tolist():
            q = G.index(p, slice(b, b + 1))
            s_on = G.sdf(on[b:b + 1, k], q)[0, k]
            s_in = G.sdf(inn[b:b + 1, k], q)[0, k]
            r0 = (on[b, k] - p["trans"][b, k]).norm(dim=-1)
            assert (s_on.abs() / r0).max() < 0.04, (b, k, (s_on.abs() / r0).max())
            meds.append(s_on.abs().median())
            assert (s_in < 0).all(), (b, k)
            if ok_out[b, k]:
                s_out = G.sdf(out[b:b + 1, k], q)[0, k]
                assert (s_out > 0).all(), (b, k)
    assert torch.stack(meds).median() < 5e-4


def test_overlap_filter_two_spheres():
    """Sphere A (r=1, x=0) and sphere B (r=1, x=1): A's points with x > 0.5 lie inside B and are removed."""
    p = G.cat([prim([1, 1, 1], [1, 1], [0, 0], [0, 0, 0], [0, 0, 0], t=[0, 0, 0]),
               prim([1, 1, 1], [1, 1], [0, 0], [0, 0, 0], [0, 0, 0], t=[1, 0, 0])])
    p = {k: v.reshape(1, 2, *v.shape[2:]) for k, v in p.items()}
    pts = G.sample_surface(p, 500)
    keep = G.overlap_keep(pts, p)
    xa = pts[0, 0, :, 0]
    assert (keep[0, 0] == (xa < 0.5)).float().mean() > 0.99
    xb = pts[0, 1, :, 0]
    assert (keep[0, 1] == (xb > 0.5)).float().mean() > 0.99
    p0 = dict(p, exist=torch.tensor([[[1.0], [0.0]]], dtype=torch.float64))     # inactive B removes nothing
    keep0 = G.overlap_keep(pts, p0)
    assert keep0[0, 0].all() and not keep0[0, 1].any()


def test_decode_points_and_fps():
    p = load_val_params(3)
    X, lab = G.decode_points(p, 2048, 300, return_labels=True, generator=torch.Generator().manual_seed(0))
    assert X.shape == (3, 2048, 3) and X.dtype == torch.float32 and torch.isfinite(X).all()
    act = G.active_mask(p)
    assert all(act[b, lab[b]].all() for b in range(3))                       # only active slots
    assert (X.amin(1) > -1).all() and (X.amax(1) < 1).all()                  # ONet frame, |x| < 0.55
    x = torch.rand(2, 400, 3, generator=torch.Generator().manual_seed(1))
    idx = G.fps(x, 50)
    assert all(len(set(i.tolist())) == 50 for i in idx)
    m = torch.zeros(2, 400, dtype=torch.bool)
    m[:, :30] = True
    idx = G.fps(x, 50, m)
    assert (idx < 30).all()                                                  # only usable points, cycled
