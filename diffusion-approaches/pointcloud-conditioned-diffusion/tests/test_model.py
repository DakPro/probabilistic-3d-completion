"""CPU tests for the model (U-Net + SuperFlex slot reader), its guidance path and a short training run.

    cd diffusion-approaches/pointcloud-conditioned-diffusion
    SUPERFLEX_PVCNN=torch python -m pytest tests/test_model.py -q -s          # all (a few minutes)
    SUPERFLEX_PVCNN=torch python -m pytest tests/test_model.py -q -s -m "not slow"

"Real chairs" are val chairs of the pseudo-GT (superflex_pseudo_gt/results/val.npz, category 03001627, fit
IoU >= 0.8): their scans are points sampled on the fitted primitives' surfaces (pseudo-GT frame). The Drive caches
are not needed: the training-run test writes small caches in the team's format.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

os.environ.setdefault("SUPERFLEX_PVCNN", "torch")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ))

from pc_cond_diffusion import REPO_ROOT, SF_ROOT, load_config, use_superflex  # noqa: E402
from pc_cond_diffusion import tokens as T  # noqa: E402
from pc_cond_diffusion.diffusion import Diffusion, _with_drop  # noqa: E402
from pc_cond_diffusion.model import UNet1D, build_model, count_params  # noqa: E402

PGT = REPO_ROOT / "superflex_pseudo_gt" / "results" / "val.npz"


# =========================================================================== helpers
class StubEncoder(nn.Module):
    """Light per-point encoder (B,N,3) -> (B,N,128) standing in for the PVCNN."""

    def __init__(self, c=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, c))

    def forward(self, x):
        return self.net(x)


def build(name="chair", stub=True, **over):
    cfg = load_config(PROJ / "configs" / f"{name}.yaml", **over)
    torch.manual_seed(0)
    enc = StubEncoder() if stub else None
    return build_model(cfg.model, point_encoder=enc), cfg


def unet_params(net):
    """Denoiser parameters without the conditioner (time MLP, point encoder, reader, null notes)."""
    cond = {id(p) for p in net.cond.parameters()}
    return sum(p.numel() for p in net.parameters() if id(p) not in cond)


def randomise_zero_inits(net, std=0.02, seed=1):
    """Untrained U-Nets output exactly 0 (zero-initialised output conv / residual convs / attention outputs), so
    the condition cannot change the output. Give those weights small random values for the behaviour tests."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            if p.requires_grad and p.dim() > 1 and p.abs().max() == 0:
                p.copy_(torch.randn(p.shape, generator=g) * std)


_CHAIRS = None


def chairs(n=8, n_points=4096, seed=0):
    """-> (points (n,N,3), outdict) for the first n pseudo-GT val chairs."""
    global _CHAIRS
    if _CHAIRS is None:
        if not PGT.exists():
            pytest.skip(f"{PGT} missing")
        d = T.load_pseudo_gt(PGT)
        _CHAIRS = T.npz_rows_to_outdict(d)
    p = {k: v[:n] for k, v in _CHAIRS.items()}
    surf = T.surface_points(p, 24, 48)                                   # (n,16,G,3)
    B, P, G, _ = surf.shape
    w = p["exist"][..., 0].clamp(0, 1)[:, :, None].expand(B, P, G).reshape(B, P * G)
    g = torch.Generator().manual_seed(seed)
    idx = torch.multinomial(w + 1e-12, n_points, replacement=True, generator=g)
    pts = surf.reshape(B, P * G, 3).gather(1, idx[..., None].expand(-1, -1, 3))
    return pts.contiguous(), p


def superflex_model(name="robust"):
    """SuperFlex on the CPU (its sinusoidal positions hard-code device='cuda')."""
    use_superflex()
    from omegaconf import OmegaConf
    import superflex.models.decoder as dec
    from superflex.superflex import SuperFlex
    init = dec.SinusoidalPositionalEncoding.__init__
    dec.SinusoidalPositionalEncoding.__init__ = lambda self, d, m, device="cpu": init(self, d, m, device="cpu")
    try:
        sfc = OmegaConf.load(str(SF_ROOT / "checkpoints" / name / "config.yaml"))
        m = SuperFlex(sfc.superflex)
    finally:
        dec.SinusoidalPositionalEncoding.__init__ = init
    ck = torch.load(str(SF_ROOT / "checkpoints" / name / "ckpt.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck.get("model_state_dict", ck), strict=True)
    return m.eval()


def fit_codec(p):
    codec = T.TokenCodec()
    raw = codec.ordered_raw(p)
    return codec.fit(raw[raw[..., 22] > 0])


# =========================================================================== 1. builds and backpropagates
def test_build_forward_backward():
    net, cfg = build()
    randomise_zero_inits(net)       # at init the zero output conv blocks every gradient upstream of it
    net.train()
    diff = Diffusion(1000, "cosine", "v")
    B = 4
    x0 = torch.randn(B, 16, 23)
    x0[..., 22] = torch.where(torch.rand(B, 16) < 0.5, 1.0, -1.0)
    pts = torch.rand(B, 512, 3)
    loss, logs, _, _ = diff.loss(net, x0, {"points": pts}, p_uncond=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    for n_, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), n_
    r = net.cond.reader
    for mod in (r.layer, r.proj, r.norm):
        gs = [p.grad for p in mod.parameters()]
        assert all(g is not None for g in gs) and sum(g.abs().sum() for g in gs) > 0, f"no grad in {mod}"
    assert net.inp.weight.grad[:, 23:].abs().sum() > 0           # the notes reach the U-Net input conv
    assert net.cond.null_notes.grad is not None
    print(f"total {count_params(net)['total']:,}  denoiser {unet_params(net):,}")


def test_param_counts():
    net, _ = build()
    r = net.cond.reader
    assert sum(p.numel() for p in r.pretrained_parameters()) == 264_576     # SuperFlex's decoder layer
    assert net.inp.in_channels == 23 + 64
    tr = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_unet, n_train = unet_params(net), tr(net) - tr(net.cond.points.feat)
    print(f"\ndenoiser {n_unet:,}  trainable without the PVCNN {n_train:,}")
    assert n_unet == 3_114_807, n_unet
    assert n_train == 3_717_623, n_train
    assert tr(net.cond.points.feat) == 0                                    # the PVCNN is frozen


def test_refusals():
    with pytest.raises(ValueError, match="encoder kind"):
        build(model__encoder__kind="pointnet")
    d = T.TokenCodec().state_dict()
    d["sort"] = "volume"
    with pytest.raises(ValueError, match="native order"):
        T.TokenCodec.from_state_dict(d)


# =========================================================================== 2. reader reproduces SuperFlex
def test_reader_reproduces_superflex():
    pts, _ = chairs(8)
    sf = superflex_model("robust")
    net, _ = build(stub=False)
    net.eval()
    with torch.no_grad():
        pf = sf.point_encoder(pts)
        ref = sf.layers(sf.init_queries, pf)[0][-1][:, :-1]           # refined primitive queries (B,16,128)
        feats = net.cond.points.point_features(pts)
        ours = net.cond.reader.read(feats)
        out_sf = sf(pts)
        out_ours = sf.heads(ours)
    d_feat = (feats - pf).abs().max().item()
    d_q = (ours - ref).abs().max().item()
    print(f"\nmax |diff|: PVCNN features {d_feat:.2e}, refined queries {d_q:.2e}")
    assert d_feat == 0.0
    assert d_q < 1e-5
    for k in T.EVAL_KEYS:
        if k in out_sf:
            dk = (out_ours[k] - out_sf[k]).abs().max().item()
            print(f"  heads({k}) {dk:.2e}")
            assert dk < 1e-4, k


# =========================================================================== 3. slot meanings match
def _slot_confusion(tr, ex, gt_t, gt_e):
    """Per chair, Hungarian-match active predicted slots to active pseudo-GT slots by translation.
    M[i,j] = number of chairs where predicted slot i was matched to pseudo-GT slot j."""
    from scipy.optimize import linear_sum_assignment
    M = torch.zeros(16, 16, dtype=torch.long)
    for b in range(len(tr)):
        a, g = ex[b], gt_e[b]
        D = (tr[b][:, None] - gt_t[b][None]).norm(dim=-1)
        D[~a] = 1e3
        D[:, ~g] = 1e3
        for i, j in zip(*linear_sum_assignment(D.numpy())):
            if a[i] and g[j]:
                M[i, j] += 1
    return M


def test_slot_meanings():
    """The pseudo-GT came from the `superflex` checkpoint; the reader starts from `robust`. Robust's slot i must
    mean what pseudo-GT slot i means (otherwise: switch the reader to the superflex checkpoint's decoder).

    Scans = points on the pseudo-GT surfaces of all val chairs, so even the `superflex` checkpoint does not
    reproduce its own pseudo-GT exactly; it is the reference. Pass: robust's matches land on the same slot at
    least as often as the superflex checkpoint's (overall), and no slot that the superflex checkpoint keeps
    (same-slot share >= 0.5) is lost by robust (share < 0.3)."""
    n = 512
    pts, p = chairs(n, n_points=4096, seed=3)
    n = len(pts)
    gt_t, gt_e = p["trans"], p["exist"][..., 0] > 0.5
    share = {}
    for name in ("robust", "superflex"):
        sf = superflex_model(name)
        with torch.no_grad():
            outs = [sf(pts[i:i + 32]) for i in range(0, n, 32)]
        tr = torch.cat([o["trans"] for o in outs])
        ex = torch.cat([o["exist"] for o in outs])[..., 0] > 0.5
        M = _slot_confusion(tr, ex, gt_t, gt_e)
        per = M.diagonal().float() / M.sum(1).clamp_min(1)
        share[name] = (float(M.diagonal().sum() / M.sum()), per, M.sum(1))
        print(f"\n{name:>9} ({n} chairs): same-slot share {share[name][0]:.3f}; per slot "
              + " ".join(f"{i}:{float(v):.2f}" for i, v in enumerate(per)))
    (rb, rb_per, _), (sp, sp_per, sp_n) = share["robust"], share["superflex"]
    assert rb >= sp - 0.02, "robust lines up with the pseudo-GT worse than the superflex checkpoint"
    lost = [i for i in range(16) if sp_per[i] >= 0.5 and sp_n[i] >= 20 and rb_per[i] < 0.3]
    assert not lost, f"robust's slots {lost} do not mean what the pseudo-GT's do"


# =========================================================================== 4. guidance path
def test_guidance_path():
    net, _ = build()
    randomise_zero_inits(net)
    net.eval()
    B = 6
    pts = torch.rand(B, 512, 3)
    with torch.no_grad():
        c = net.encode_cond(pts)
        drop = torch.tensor([True, False, True, False, False, True])
        t = torch.full((B,), 500)
        _, notes = net.cond(t, _with_drop(c, drop))
        null = net.cond.null_notes[0]
        for i in range(B):
            assert torch.equal(notes[i], null if drop[i] else c["notes"][i]), i
        # what the U-Net's input conv receives in training: dropped rows carry exactly the null notes
        seen = {}
        h = net.inp.register_forward_hook(lambda m, a, o: seen.update(x=a[0].detach().clone()))
        diff = Diffusion(1000, "cosine", "v")
        torch.manual_seed(0)
        diff.loss(net, torch.randn(B, 16, 23), {"points": pts}, p_uncond=0.0, force_drop=drop)
        h.remove()
        got = seen["x"].transpose(1, 2)[..., 23:]                           # (B,16,64)
        for i in range(B):
            assert torch.equal(got[i], null if drop[i] else c["notes"][i]), i
        # guided sampling at w = 1.5: the conditional and unconditional halves differ
        x = torch.randn(B, 16, 23)
        oc = diff.model_out(net, x, 500, c, 1.0)
        ou = diff.model_out(net, x, 500, c, 0.0)
        og = diff.model_out(net, x, 500, c, 1.5)
        assert (oc - ou).abs().max() > 1e-4
        assert torch.allclose(og, ou + 1.5 * (oc - ou), atol=1e-5)
        s = diff.sample(net, c, B, steps=5, guidance=1.5, generator=torch.Generator().manual_seed(0))
        assert s.shape == (B, 16, 23) and torch.isfinite(s).all()


# =========================================================================== 5. notes computed once
def test_notes_computed_once(tmp_path):
    from pc_cond_diffusion.sample import Completer
    from omegaconf import OmegaConf
    pts, p = chairs(3, n_points=4096)
    codec = fit_codec(chairs(8)[1])
    cfg = load_config(PROJ / "configs" / "chair.yaml")
    cfg.device = "cpu"
    torch.manual_seed(0)
    net = build_model(cfg.model)
    randomise_zero_inits(net)
    sd = net.state_dict()
    ck = tmp_path / "ema_test.pt"
    torch.save({"model": sd, "ema": {"model": sd}, "cfg": OmegaConf.to_container(cfg, resolve=True),
                "codec": codec.state_dict(), "step": 0}, ck)
    comp = Completer(str(ck), None, "cpu")
    calls = []
    comp.net.cond.reader.register_forward_hook(lambda m, a, o: calls.append(a[0].shape[0]))
    out = comp.sample_batch(pts, K=2, steps=6, seed=0, guidance=1.5)
    assert calls == [3], calls                                        # once per batch of scans, before the steps
    assert out["trans"].shape == (6, 16, 3)
    # cached notes == recomputing them at every step
    net = comp.net
    with torch.no_grad():
        c = net.encode_cond(pts)
        cached = {k: v.repeat_interleave(2, 0) for k, v in c.items()}
        per_step = {"points": pts.repeat_interleave(2, 0)}
        calls.clear()
        a = comp.diff.sample(net, cached, 6, steps=6, guidance=1.5, generator=torch.Generator().manual_seed(0))
        n_cached = len(calls)
        b = comp.diff.sample(net, per_step, 6, steps=6, guidance=1.5, generator=torch.Generator().manual_seed(0))
    assert n_cached == 0 and len(calls) == 6, calls                   # recomputed: once per step (CFG batched)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


# =========================================================================== 6. short smoke run
def _cut(pts, gen, n=1024):
    """A partial scan: drop the 30% of the points beyond a random plane, resample n."""
    B = pts.shape[0]
    nrm = torch.nn.functional.normalize(torch.randn(B, 1, 3, generator=gen), dim=-1)
    s = (pts * nrm).sum(-1)
    keep = s <= s.quantile(0.7, dim=1, keepdim=True)
    idx = torch.multinomial(keep.float(), n, replacement=True, generator=gen)
    return pts.gather(1, idx[..., None].expand(-1, -1, 3))


def write_team_cache(path, pts, p, views, seed):
    """A small cache in the format of superflex.data.cache (what scripts-Colab/build_cache.ipynb writes):
    `views` partial cuts per chair, GT params in the scan's frame (here the pseudo-GT frame itself)."""
    from superflex.data.cache import FORMAT_VERSION
    g = torch.Generator().manual_seed(seed)
    n = len(pts)
    vp = torch.stack([_cut(pts, g) for _ in range(views)], 1)                      # (n,V,1024,3)
    rep = lambda x: x[:, None].expand(n, views, *x.shape[1:]).contiguous()
    bend = torch.stack([p["bending_k"], p["bending_a"]], -1).flatten(-2)          # (k_z, a_z, k_x, a_x, ...)
    data = {"points": vp.half(), "points_iou": vp.half(), "occupancies": torch.ones(n, views, 1024, dtype=torch.bool),
            "gt_scale": rep(p["scale"]), "gt_shape": rep(p["shape"]), "gt_trans": rep(p["trans"]),
            "gt_rotate": rep(p["rotate"]), "gt_exist": rep(p["exist"]), "gt_tapering": rep(p["tapering"]),
            "gt_bending": rep(bend)}
    torch.save({"format_version": FORMAT_VERSION, "split": "test", "variant": "cut", "views": views, "n_iou": 1024,
                "seed": seed, "model_id": [f"m{i}" for i in range(n)], "category": ["03001627"] * n,
                "data": {k: v.float() if v.dtype == torch.float64 else v for k, v in data.items()}}, path)


@pytest.mark.slow
def test_smoke_run(tmp_path):
    """train.run end to end on caches in the team's format, through the real loading path (no monkeypatching):
    CacheBatches for training and validation, the codec fitted on the training cache."""
    import json
    from pc_cond_diffusion import train
    from pc_cond_diffusion.sample import x0_errors
    from pc_cond_diffusion import data as D
    steps = int(os.environ.get("PCCD_SMOKE_STEPS", 5))   # 200 for the loss-falls / conditioning check
    use_superflex()
    pts, p = chairs(64, n_points=4096, seed=1)
    write_team_cache(tmp_path / "train.pt", pts, p, views=2, seed=0)
    write_team_cache(tmp_path / "val.pt", pts, p, views=1, seed=123)
    run = train.run(PROJ / "configs" / "smoke.yaml", out=str(tmp_path / "run"), resume=False, device="cpu",
                    data__train_cache=str(tmp_path / "train.pt"), data__val_cache=str(tmp_path / "val.pt"),
                    data__codec=str(tmp_path / "codec.pt"), data__pgt_train_npz=None, data__pgt_val_npz=None,
                    data__limit=None, train__steps=steps, train__batch=16,
                    train__warmup=min(20, steps), train__log_every=min(10, steps), train__val_every=steps, train__diag_every=10 ** 9,
                    train__ckpt_every=steps, train__ema_every=10 ** 9, train__ema__start=10 ** 9,
                    train__loss_plot={"every": max(1, steps // 2), "n_train": 16, "show": False})
    assert os.path.exists(tmp_path / "codec.pt")                       # fitted on the training cache, saved
    recs = [json.loads(l) for l in open(f"{run}/log.jsonl")]
    tr = [r for r in recs if r["type"] == "train"]
    print("\n" + "\n".join(f"step {r['step']}: loss {r['loss']:.4f} x0 {r['x0_mse']:.4f} reader lr "
                           f"{r['reader_lr']:.1e} grad {r['reader_grad_norm']:.3f}" for r in tr))
    assert all(np.isfinite(r["loss"]) for r in tr)
    assert [r["set"] for r in recs if r["type"] == "val"] == ["val_cache"]
    cv = [r for r in recs if r["type"] == "curve"]
    assert len(cv) >= 2 and cv[-1]["step"] == steps, cv              # every `every` steps and at the end
    assert all(np.isfinite(r["train_loss"]) and np.isfinite(r["val_loss"]) for r in cv), cv
    assert os.path.getsize(f"{run}/loss_curve.png") > 0
    assert all(r["reader_grad_norm"] > 0 for r in tr)
    assert abs(tr[0]["reader_lr"] / tr[0]["lr"] - 0.1) < 1e-6
    net, diff, codec, *_ = train.load_checkpoint(f"{run}/last.pt", "cpu", use_ema=False)
    vp, vx0 = D.CacheBatches(tmp_path / "val.pt", codec, "cpu", view=0).tensors()
    rows = x0_errors(net, diff, vx0, vp, ts=(300, 500, 700, 900), batch=32)
    for t_, r in rows.items():
        print(f"t {t_}: right {r['right_view']:.4f} dropped {r['dropped']:.4f} wrong {r['wrong_view']:.4f}")
    if steps >= 100:                                    # meaningless after a few steps
        assert tr[-1]["loss"] < 0.8 * tr[0]["loss"]       # first record = mean of steps 1-10
        assert all(r["right_view"] < r["wrong_view"] for r in rows.values())
