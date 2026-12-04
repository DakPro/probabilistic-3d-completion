"""M4: smoke config trains on CPU end to end (SYNTHETIC fits), auto-resumes from last.pt, and the checkpoint loads
and samples; prior metrics run on the result."""
import json

import torch

from std_diffusion import train


def _cfg_kw(synthetic_dir, tmp_path):
    s = str(synthetic_dir)
    return dict(out_root=str(tmp_path), run_name="smoke_test",
                data__train_npz=f"{s}/std_train.npz", data__train_csv=f"{s}/std_train_metrics.csv",
                data__val_npz=f"{s}/std_val.npz", data__val_csv=f"{s}/std_val_metrics.csv",
                data__ref_points_val=f"{s}/std_val_points.npz", data__ref_points_train=f"{s}/std_train_points.npz",
                data__limit_train=128, train__n_eval_samples=8, eval__n_points=256, eval__per_prim=200,
                diffusion__sample_steps=10, eval__sample_steps=10, model__base=16)


def test_smoke_train_and_resume(synthetic_dir, tmp_path):
    kw = _cfg_kw(synthetic_dir, tmp_path)
    logs = []
    rd = train.run("configs/smoke.yaml", log=logs.append, train__epochs=2, **kw)
    assert (rd / "last.pt").exists() and (rd / "epoch_2.pt").exists()
    ck = torch.load(rd / "last.pt", weights_only=False)
    spe = ck["step"] // 2                                      # steps/epoch depends on the (synthetic) set size
    assert ck["epoch"] == 2 and spe >= 1 and ck["step"] == 2 * spe
    rd2 = train.run("configs/smoke.yaml", log=logs.append, train__epochs=3, **kw)
    assert rd2 == rd
    assert any("resumed" in m and "epoch 2" in m for m in logs)
    ck = torch.load(rd / "last.pt", weights_only=False)
    assert ck["epoch"] == 3 and ck["step"] == 3 * spe
    recs = [json.loads(l) for l in open(rd / "log.jsonl")]
    assert [r["epoch"] for r in recs] == [1, 2, 3]
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in recs)
    assert "samples" in recs[-1] and recs[-1]["samples"]["nan_samples"] == 0

    net, diffusion, codec, cfg = train.load(rd / "last.pt", device="cpu")
    assert codec.token_dim == 15 and diffusion.T == 1000
    p = train.sample((net, diffusion, codec, cfg), 4, seed=0, steps=10)
    assert p["scale"].shape == (4, 16, 3) and p["rotate"].shape == (4, 16, 3, 3)
    assert torch.isfinite(p["trans"]).all()

    from std_diffusion import evaluate
    res = evaluate.prior_metrics(rd / "last.pt", ref="fits", n=8, seeds=(0,), write=False)
    for k in ("MMD-CD", "COV-CD", "1-NNA-CD"):
        assert k in res["model"]["raw"] and k in res["oracle"]["raw"]

    # stage-2 adapter (M7): registered at runtime, returns an eval.py-compatible outdict
    from std_diffusion import complete
    from std_diffusion.data import load_points
    reg = complete.register()
    assert "std-diffusion" in reg
    smp = reg["std-diffusion"](str(rd / "last.pt"), None, "cpu")
    smp.steps = 10
    x = load_points(synthetic_dir / "std_val_points.npz")[0]
    torch.manual_seed(5)                                         # eval.py / the viewer seed per object
    out = smp.sample_superquadrics(x[x[:, 0] > 0], 2)
    torch.manual_seed(5)
    again = smp.sample_superquadrics(x[x[:, 0] > 0], 2)
    assert all(torch.equal(out[k], again[k]) and out[k].is_contiguous() for k in out)
    assert reg["std-diffusion"](str(rd / "last.pt"), None, "cpu", t_star=0.7).t_star == 0.7     # --sampler_args
    for k, shp in (("scale", (2, 16, 3)), ("rotate", (2, 16, 3, 3)), ("exist", (2, 16, 1)),
                   ("tapering", (2, 16, 2)), ("bending_k", (2, 16, 3)), ("bending_a", (2, 16, 3))):
        assert out[k].shape == shp, k
    assert torch.isfinite(out["trans"]).all()


def test_ablation_grid_configs():
    from omegaconf import OmegaConf
    from std_diffusion.tokens import TokenCodec
    g = OmegaConf.load(train._resolve_cfg_path("configs/ablations.yaml"))
    dims = {}
    for rid, dots in g.rows.items():
        cfg = train.load_cfg(train._resolve_cfg_path("configs") / g.base, list(dots))
        dims[rid] = TokenCodec.from_cfg(cfg.codec).token_dim
    assert dims["A0"] == 11 and dims["A1"] == 12 and dims["A4"] == 15 and dims["A6"] == 15
    cfg = train.load_cfg("configs/chair.yaml", ["codec.K_max=128"])
    assert cfg.codec.K_max == 128 and cfg.train.epochs == 4000 and cfg.train.lr == 1e-4 and cfg.train.batch == 64
