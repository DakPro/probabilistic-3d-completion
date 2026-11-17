"""Cross-check our implicit function against the SuperFlex repository, near the surface.

`superflex.loss.utils` cannot be imported without SuperFlex's compiled Cython sampler, so we pull the two pure-torch
functions we need (`sdf_batch`, `inverse_bending_axis`) out of the repo source. Skipped if the repo is absent.

Only near-surface points are compared on purpose: far from the surface SuperFlex clamps intermediate powers at 5e2
(we use 1e4), and its bending inverse uses 1/(k+1e-6), which loses float32 precision for k == 0 (SuperFlex never
produces exactly zero curvature: k = sigmoid(.) / min_radius). Both only affect values nobody uses.
"""
import ast
import sys
from pathlib import Path

import pytest
import torch

from model.sq.geometry import sdf, surface_points
from model.tests.test_geometry import random_params

_REPO = Path(__file__).resolve().parents[2]
# the SuperFlex clone lives inside the repo or, as now, next to it
_BASE = next((b for b in (_REPO, _REPO.parent) if (b / "superflex" / "loss" / "utils.py").exists()), _REPO)
SRC = _BASE / "superflex" / "loss" / "utils.py"
KEYS_RIGID = ("scale", "shape", "rotate", "trans")
KEYS_FULL = KEYS_RIGID + ("tapering", "bending_k", "bending_a")


def load_superflex_sdf():
    if not SRC.exists():
        pytest.skip("SuperFlex repo not found next to this project")
    sys.path.insert(0, str(_BASE))
    from superflex.utils.safe_operations import safe_mul, safe_pow

    tree = ast.parse(SRC.read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("inverse_bending_axis", "sdf_batch")]
    ns = {"torch": torch, "safe_pow": safe_pow, "safe_mul": safe_mul}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SRC), "exec"), ns)
    return ns["sdf_batch"]


def near_surface_points(p, n=300, sigma=0.015, seed=0):
    g = torch.Generator().manual_seed(seed)
    B, P = p["scale"].shape[:2]
    eta = (torch.rand(1, 1, n, generator=g) * 2.6 - 1.3).double()
    omg = (torch.rand(1, 1, n, generator=g) * 6.2 - 3.1).double()
    pts = surface_points(p, eta, omg)                                    # (B,P,n,3)
    pts = pts.reshape(B, P * n, 3)
    return pts + sigma * torch.randn(pts.shape, generator=g)


@pytest.mark.parametrize("deform", [False, True])
def test_sdf_matches_superflex_near_surface(deform):
    sdf_batch = load_superflex_sdf()
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        p = random_params(B=2, P=4, seed=11, deform=deform)
        x = near_surface_points(p)
    finally:
        torch.set_default_dtype(old)
    keys = KEYS_FULL if deform else KEYS_RIGID                       # rigid: let SuperFlex skip its deformation code
    pf = {k: p[k].float() for k in p}
    x = x.float()
    ours = sdf(x, pf)
    theirs = sdf_batch(x, {k: pf[k] for k in keys})
    near = theirs.abs() < 0.05
    assert near.sum() > 500
    err = (ours - theirs).abs()[near]
    rel = err / (theirs.abs()[near] + 0.01)
    assert (torch.sign(ours) == torch.sign(theirs))[near].float().mean() > 0.97
    assert rel.median() < 0.02, f"median rel err {rel.median():.4f}"
    assert err.quantile(0.95) < 0.01, f"p95 abs err {err.quantile(0.95):.4f}"
