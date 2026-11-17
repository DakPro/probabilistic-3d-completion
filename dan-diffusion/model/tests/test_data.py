import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from model.data.build_tokens import build
from model.data.io import handler_to_params, load_prediction_npz, params_to_handler_arrays
from model.data.partial import hidden_point_removal, random_partial_view
from model.data.superflex_bridge import denormalize_params, normalize_points
from model.data.synthetic import generate_params
from model.sq.geometry import decode_points, sdf
from model.sq.tokens import TokenCodec


def test_handler_roundtrip(tmp_path):
    p = generate_params(5, P=16, seed=3)
    arr = params_to_handler_arrays(p, [f"o{i}" for i in range(5)], np.zeros((5, 8, 3)))
    np.savez_compressed(tmp_path / "h.npz", **arr)
    d = load_prediction_npz(str(tmp_path / "h.npz"))
    assert d["bending"].shape == (5, 16, 6) and d["exist"].shape == (5, 16)
    q = handler_to_params(d)
    for k in ("scale", "shape", "rotate", "trans", "tapering", "bending_k", "bending_a"):
        assert torch.allclose(p[k], q[k], atol=1e-6), k
    assert torch.equal(p["exist"], q["exist"])
    one = handler_to_params(d, index=2)                    # single object keeps a batch dim
    assert one["scale"].shape == (1, 16, 3) and torch.allclose(one["scale"][0], p["scale"][2])


def test_rigid_superflex_files_load(tmp_path):
    """Older SuperFlex outputs have no tapering/bending arrays."""
    p = generate_params(2, seed=1)
    arr = params_to_handler_arrays(p, ["a", "b"], np.zeros((2, 4, 3)))
    for k in ("tapering", "bending"):
        arr.pop(k)
    np.savez_compressed(tmp_path / "r.npz", **arr)
    q = handler_to_params(load_prediction_npz(str(tmp_path / "r.npz")))
    assert (q["tapering"] == 0).all() and (q["bending_k"] == 0).all()


def test_superflex_frame_roundtrip():
    """Normalise a cloud like SuperFlex does, 'predict' primitives in that frame, map back: surface must match."""
    p = generate_params(1, seed=2)
    pts = decode_points(p, 1024)[0].numpy()
    pn, tr, sc = normalize_points(pts)
    assert abs(np.abs(pn).max() - 0.5) < 1e-6 and np.abs(pn.mean(0)).max() < 1e-6
    # build the primitives in the normalised frame (inverse of denormalize_params), then denormalise
    q = dict(p)
    q["scale"] = p["scale"] / sc
    q["trans"] = (p["trans"] - torch.as_tensor(tr, dtype=torch.float32)) / sc
    q["bending_k"] = p["bending_k"] * sc
    back = denormalize_params(q, tr, sc)
    for k in ("scale", "trans", "bending_k"):
        assert torch.allclose(back[k], p[k], atol=1e-5), k
    u = sdf(torch.as_tensor(pts[:300])[None], {**back, "exist": back["exist"]})[0]
    assert u[p["exist"][0]].min(0).values.abs().max() < 0.02       # points sit on the union boundary


def test_hpr_visibility():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(5000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)   # unit sphere
    cam = np.array([0.0, 0.0, 5.0])
    vis = hidden_point_removal(d, cam)
    assert 0.2 * len(d) < len(vis) < 0.7 * len(d)
    assert (d[vis, 2] > -0.2).all()                          # only the camera-facing cap is visible
    part, _ = random_partial_view(d, rng)
    assert 64 <= len(part) < len(d)


def test_build_tokens_cli(tmp_path):
    p = generate_params(60, seed=4)
    names = [f"o{i}" for i in range(60)]
    np.savez_compressed(tmp_path / "pred.npz", **params_to_handler_arrays(p, names, np.zeros((60, 1, 3))))
    out = str(tmp_path / "tok.npz")
    build([f"chair={tmp_path / 'pred.npz'}"], out, K=16, exist_threshold=0.5, val_frac=0.1, test_frac=0.1,
          seed=0, min_prims=2, min_std=0.1)
    d = np.load(out, allow_pickle=True)
    assert d["tokens"].shape == (60, 16, 23)
    assert len(d["train"]) + len(d["val"]) + len(d["test"]) == 60
    assert not set(d["train"]) & set(d["test"])
    codec = TokenCodec.from_state_dict(d)
    ex = d["tokens"][..., 22] > 0
    m = d["tokens"][d["train"]][..., :22][ex[d["train"]]].mean(0)
    assert np.abs(m).max() < 1e-3                            # statistics were fit on the training split
    rep = json.load(open(out.replace(".npz", "_report.json")))
    assert 0 < rep["share_any_deform"] < 1
