"""M4 smoke: tokens built from the real pseudo-GT (small subset), training end to end on CPU, auto-resume from
last.pt, load/sample, the prior-metric pipeline with ref='fits', and the eval-registry hook."""
import csv
import json
from pathlib import Path

import torch

from conftest import PG
from flex_diffusion import load_cfg

OV = ["data.limit_train=64", "data.limit_val=16", "model.base=16", "model.n_res=1", "train.batch_size=16",
      "train.val_every=1", "train.sample_every=2", "train.n_samples=4", "train.n_ref=4", "train.ckpt_every=2",
      "train.ckpt_last_every=1", "diffusion.steps=10", "eval.n=4", "eval.per_prim=100", "eval.n_points=256",
      "eval.seeds=[0]", "eval.frames=[raw,lion]"]


def test_smoke_train_resume_sample_eval(tmp_root):
    from flex_diffusion import evaluate, train
    rd = Path(train.run("configs/smoke.yaml", OV + ["train.epochs=2"]))
    ck = torch.load(rd / "last.pt", weights_only=False)
    assert ck["epoch"] == 2 and ck["step"] == 8                                  # 64 / 16 = 4 steps per epoch
    assert (rd / "epoch_0002.pt").exists() and (rd / "config.yaml").exists()
    rows = list(csv.DictReader(open(rd / "log.csv")))
    assert [int(r["epoch"]) for r in rows] == [1, 2] and all(float(r["loss"]) > 0 for r in rows)
    assert float(rows[-1]["val_t10"]) > 0
    rep = [json.loads(line) for line in open(rd / "samples.jsonl")]
    assert rep[0]["nan_samples"] == 0 and len(rep[0]["n_valid_hist"]) == 17
    w2 = {k: v.clone() for k, v in ck["net"].items()}

    # resume: same run name, more epochs -> continues at epoch 3 with the saved optimiser state
    rd2 = Path(train.run("configs/smoke.yaml", OV + ["train.epochs=3"]))
    assert rd2 == rd
    ck3 = torch.load(rd / "last.pt", weights_only=False)
    assert ck3["epoch"] == 3 and ck3["step"] == 12
    rows = list(csv.DictReader(open(rd / "log.csv")))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]
    assert any((ck3["net"][k] != w2[k]).any() for k in w2)
    assert ck3["opt"]["state"][0]["step"].item() == 12                            # Adam state carried over

    net, diff, codec, cfg = train.load(rd)
    assert codec.dim == 23 and net.in_ch == 23
    p = train.sample(rd / "last.pt", n=3, seed=0, steps=10)
    assert p["scale"].shape == (3, 16, 3) and p["exist"].shape == (3, 16, 1)
    assert all(torch.isfinite(v).all() for v in p.values() if torch.is_tensor(v))

    # prior metrics against decoded val fits (pipeline check only; untrained model)
    res = evaluate.prior_metrics(rd / "last.pt", ref="fits", n=4, seeds=[0], label="test")
    for fr in ("raw", "lion"):
        m = res["metrics"][fr]
        assert 0 <= m["cov"]["mean"] <= 1 and 0 <= m["1nna"]["mean"] <= 1 and m["mmd"]["mean"] > 0
    z = evaluate.prior_metrics(rd / "last.pt", ref="fits", n=4, seeds=[0], zero_deform=True)
    assert z["row"] == "deformations zeroed"
    o = evaluate.oracle_metrics(load_cfg(cfg), "fits", n=4)
    assert 0 <= o["metrics"]["raw"]["1nna"]["mean"] <= 1

    # stage-2 adapter on CPU: SuperFlex robust init on a synthetic partial scan, anchored SDEdit, eval.py conversion
    from flex_diffusion import complete, data, eval_modules
    from flex_diffusion import geometry as G
    S = complete.FlexDiffusionSampler(str(rd / "last.pt"), None, "cpu")
    S.opts["steps"] = 10
    P = data.params_torch(G.index(data.load_fits(
        str(PG / "val.npz"), str(PG / "val_metrics.csv")), slice(0, 1)))
    X = G.decode_points(P, 2048, 300)[0]
    out = S.sample_superquadrics(X[X[:, 0] > X[:, 0].median()], 2)
    assert out["scale"].shape == (2, 16, 3) and all(torch.isfinite(v).all() for v in out.values())
    assert 0 < int(S.last_info["support"].sum()) <= int(G.active_mask(S.last_info["init"]).sum())
    from superflex.loss.sampler import EqualDistanceSamplerSQ
    surf, occ = eval_modules()["eval"].superquadrics_to_surf_and_occ(
        out, torch.rand(200, 3) - 0.5, EqualDistanceSamplerSQ(n_samples=64, D_eta=0.05, D_omega=0.05))
    assert surf.shape == (2, 2048, 3) and occ.shape == (2, 200)


def test_register_adds_sampler_to_eval_registry():
    from flex_diffusion import complete, eval_modules
    reg = complete.register()
    assert reg["flex-diffusion"] is complete.FlexDiffusionSampler
    assert eval_modules()["eval"].string_to_sampler["flex-diffusion"] is complete.FlexDiffusionSampler
