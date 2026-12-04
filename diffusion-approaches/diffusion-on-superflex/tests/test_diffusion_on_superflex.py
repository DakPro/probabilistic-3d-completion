import json

import numpy as np
import pytest
import torch

from diffusion_on_superflex import (DEFAULT_CONFIG, DEFAULTS, NAME, DiffusionOnSuperflexSampler, draw_overlay_panel,
                                    get_object, load_cache, medoid_index, overlay_figure, register, run_eval,
                                    run_gallery, run_overlay)
from diffusion_on_superflex.viz import match_primitives, overlay_quads
from diffusion_on_superflex.complete import config_path

KEYS = {"scale", "shape", "rotate", "trans", "exist", "tapering", "bending_k", "bending_a"}


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in KEYS)


def surface(p):
    from flex_diffusion import geometry as G
    q = G.to_torch(p)
    return G.sample_surface(q, 1000)[0][G.active_mask(q)[0]].reshape(-1, 3).float()


def test_defaults(model):
    assert DEFAULTS["anchor"] is False and model.settings["anchor"] is False
    assert (model.settings["t_star"], model.settings["steps"], model.settings["seed"]) == (400, 100, 0)
    assert config_path("configs/chair.yaml") == str(DEFAULT_CONFIG)        # ours, not flex's


def test_complete_shapes_and_no_anchoring(model, x_in):
    r = model.complete(x_in, K=3, seed=5)
    for p, B in ((r.before, 1), (r.before_roundtrip, 1), (r.completions, 3)):
        assert set(p) == KEYS and all(v.shape[:2] == (B, 16) and v.dtype == torch.float32 for v in p.values())
        assert all(torch.isfinite(v).all() for v in p.values())
    assert not r.anchored.any()
    assert (r.n_steps, r.noise_seed >= 0) == (40, True) and 390 <= r.t_start <= 400
    assert not torch.equal(r.completions["trans"][0], r.completions["trans"][1])
    # x_in's frame: the input points lie close to the SuperFlex primitives, and the round trip keeps them
    near = lambda p: torch.cdist(x_in[::8], surface(p)).min(1).values.median().item()
    assert near(r.before) < 0.03
    assert abs(near(r.before_roundtrip) - near(r.before)) < 0.005
    n = lambda p: int((p["exist"] > 0.5).sum())
    assert n(r.before) == n(r.before_roundtrip)
    vol_order = r.before_roundtrip["exist"][0, :, 0]
    assert torch.equal(vol_order, vol_order.sort(descending=True).values)    # active slots first


def test_seeds(model, x_in):
    torch.manual_seed(123)
    state = torch.get_rng_state()
    a = model.complete(x_in, K=2, seed=7)
    assert torch.equal(torch.get_rng_state(), state)                         # global RNG untouched
    assert same(a.completions, model.complete(x_in, K=2, seed=7).completions)
    assert not same(a.completions, model.complete(x_in, K=2, seed=8).completions)
    torch.manual_seed(7)                                                     # the eval.py route
    assert same(a.completions, model.sample_superquadrics(x_in, 2))


def test_seed_offset(model, x_in):
    a = model.complete(x_in, K=2, seed=7)
    model.settings["seed"] = 5
    try:
        c = model.complete(x_in, K=2, seed=7)
    finally:
        model.settings["seed"] = 0
    assert c.noise_seed == a.noise_seed + 5


def test_overrides_and_validation(model, x_in, work):
    r = model.complete(x_in, K=2, seed=0, t_star=200, steps=50)
    assert r.t_start <= 200 and r.n_steps == 10
    assert model.settings["t_star"] == 400                                   # per call only
    for bad in (dict(t_star=1000), dict(steps=0), dict(anchor=1), dict(superflex_ckpt="x"), dict(nope=1)):
        with pytest.raises(ValueError):
            model.complete(x_in, K=2, seed=0, **bad)
    with pytest.raises(ValueError):
        DiffusionOnSuperflexSampler(work["ckpt"], None, "cpu", nope=1)


def test_anchored_equals_flex_diffusion(model, x_in, work):
    """Thin wrapper: with anchor=True the output is bit-identical to flex-diffusion's own sampler."""
    from flex_diffusion import complete as FC
    flex = FC.FlexDiffusionSampler(work["ckpt"], str(DEFAULT_CONFIG), "cpu")
    torch.manual_seed(11)
    a = flex.sample_superquadrics(x_in, 3)
    b = model.complete(x_in, K=3, seed=11, anchor=True)
    assert b.anchored.any() and same(a, b.completions)
    c = model.complete(x_in, K=3, seed=11)                                   # default: not anchored
    assert not c.anchored.any() and not same(a, c.completions)


def test_medoid_and_overlay(model, x_in, work, tmp_path):
    from matplotlib.figure import Figure
    r = model.complete(x_in, K=4, seed=1)
    best, D = medoid_index(r.completions, return_distances=True)
    assert torch.allclose(D, D.T) and best == int(D.sum(1).argmin())
    ax = Figure().add_subplot(111, projection="3d")
    draw_overlay_panel(ax, r.completions, 0.6)
    assert len(ax.collections) == 1                                          # ONE collection for all K
    n_active = int((r.completions["exist"] > 0.5).sum())
    assert 900 * n_active <= len(overlay_quads(r.completions)) <= 31 * 32 * n_active
    obj = get_object(load_cache(work["cache"]), 0)
    overlay_figure({"x_in": obj["x_in"], "surface": obj["surface"], "completions": r.completions},
                   tmp_path / "one.png", dpi=60)
    res = run_overlay(model, work["cache"], [0, 1], tmp_path / "two.png", K=2, seed=3, dpi=60)
    assert (tmp_path / "one.png").stat().st_size > 0 and (tmp_path / "two.png").stat().st_size > 0
    assert res[1].seed == 4


def test_run_eval_and_register(model, work, tmp_path):
    from flex_diffusion import eval_modules
    assert register()[NAME] is DiffusionOnSuperflexSampler
    assert eval_modules()["eval"].string_to_sampler[NAME] is DiffusionOnSuperflexSampler
    out = tmp_path / "res.json"
    run_eval(["--ckpt", work["ckpt"], "--partial_cache", work["cache"], "--K", 3, "--max_objects", 2, "--seed", 4,
              "--out", out, "--sampler_args", json.dumps({"t_star": 300})])
    d = json.loads(out.read_text())
    assert d["model"] == NAME and d["n_objects"] == 2 and np.isfinite(d["metrics"]["A1_medoid_cd_l1"])


def test_row_limit():
    from diffusion_on_superflex import row_limit
    x = torch.tensor([[0.5, 0.0, 0.0]])
    far = {"trans": torch.zeros(1, 1, 3), "rotate": torch.eye(3)[None, None], "scale": torch.full((1, 1, 3), 5.0),
           "shape": torch.ones(1, 1, 2), "exist": torch.ones(1, 1, 1)}
    assert row_limit(x, x, far) == pytest.approx(1.4 * 0.54)           # a stray completion is capped


def test_run_gallery(work, tmp_path):
    prefix = tmp_path / "gal"
    run_gallery(["--ckpt", work["ckpt"], "--partial_cache", work["cache"], "--K", 3, "--indices", 1, "--lim", "auto",
                 "--dpi", 50, "--out_prefix", prefix])
    assert prefix.with_suffix(".png").stat().st_size > 0


def test_corresponding_primitives_share_a_part(model, x_in):
    """The same assembly with its slots shuffled must get the same part numbers; a far-moved primitive a new one."""
    one = model.complete(x_in, 1, seed=0).before
    n = one["scale"].shape[1]
    perm = torch.arange(n - 1, -1, -1)
    two = {k: torch.cat([v, v[:, perm]]) for k, v in one.items()}
    _, groups = match_primitives(two)
    assert groups[0] and all(groups[1][n - 1 - slot] == part for slot, part in groups[0].items())
    two["trans"] = two["trans"].clone()
    moved = next(iter(groups[0]))
    two["trans"][1, n - 1 - moved] += 5.0
    _, after = match_primitives(two)
    assert after[1][n - 1 - moved] not in after[0].values()


def test_no_noise_is_deterministic(model, x_in):
    a, b = model.complete(x_in, 2, seed=0, noise=False), model.complete(x_in, 2, seed=1, noise=False)
    assert same(a.completions, b.completions)
    assert all(torch.allclose(v[0], v[1], atol=1e-5) for v in a.completions.values())
    assert not same(a.completions, model.complete(x_in, 2, seed=0).completions)
