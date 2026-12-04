"""train.fast (FastStep, _foreach EMA, cached device abar, checkpoint I/O): same maths as the original loop; resumes
from (and into) checkpoints of the original loop; epoch_*.pt snapshots load. CPU tests; the CUDA-graph test needs a
GPU (skipped on CPU)."""
import copy
import csv
from pathlib import Path

import pytest
import torch

from flex_diffusion import train
from flex_diffusion.diffusion import EMA, GaussianDiffusion, _g
from flex_diffusion.unet1d import UNet1D

from test_train_smoke import OV

D = 23
CK_KEYS = {"net", "ema", "opt", "scaler", "epoch", "step", "codec", "cfg", "model_config", "diffusion_config",
           "timing"}


def _net(dropout=0.1):
    torch.manual_seed(0)
    net = UNet1D(in_ch=D, base=16, n_res=1, dropout=dropout)
    with torch.no_grad():                            # zero-init output conv would make some updates trivial
        for p in net.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return net


class _LoopEMA:
    """The pre-foreach EMA.update (Python loop of mul_/add_ per parameter), kept here as the reference."""

    def __init__(self, model, decay=0.9999, warmup=True):
        self.decay, self.warmup, self.n = decay, warmup, 0
        self.model = copy.deepcopy(model).eval()

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = self.decay
        if self.warmup:
            d = min(d, (1 + self.n) / (10 + self.n))
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


@pytest.mark.parametrize("warmup", [True, False])
def test_foreach_ema_matches_loop(warmup):
    net = _net()
    ref, new, dev = _LoopEMA(net, 0.99, warmup), EMA(net, 0.99, warmup), EMA(net, 0.99, warmup)
    params = list(net.parameters())
    d_t, om_t = torch.zeros(()), torch.zeros(())
    g = torch.Generator().manual_seed(1)
    for _ in range(25):                               # covers the warmup ramp (1+n)/(10+n) < 0.99 for n < 881
        with torch.no_grad():
            for p in params:
                p.add_(0.05 * torch.randn(p.shape, generator=g))
        ref.update(net)
        new.update(net)
        d = dev.next_decay()
        d_t.fill_(d), om_t.fill_(1 - d)
        dev.update_(params, d_t, om_t, net)
    assert ref.n == new.n == dev.n == 25
    for a, b, c in zip(ref.model.parameters(), new.model.parameters(), dev.model.parameters()):
        assert torch.equal(a, b)                      # same kernels, same order: bitwise
        assert torch.allclose(a, c, atol=1e-6, rtol=0)
    sd = new.state_dict()
    assert set(sd) == {"model", "n", "decay", "warmup"} and sd["n"] == 25
    e2 = EMA(_net())
    e2.load_state_dict(sd)
    assert e2.n == 25 and all(torch.equal(a, b) for a, b in zip(e2.model.parameters(), new.model.parameters()))


def test_q_sample_cached_abar_matches_old_g():
    """q_sample / predict_x0 from the cached device table == the old per-call _g copy, bitwise, incl. edge t
    (0, 1, T-2, T-1 and -1, which the old _g indexed as the last entry), 0-d t and float64 inputs."""
    d = GaussianDiffusion()
    t = torch.tensor([-1, 0, 1, 10, 100, 500, 900, 998, 999])
    for dt in (torch.float32, torch.float64):
        x0, noise = torch.randn(9, 16, D, dtype=dt), torch.randn(9, 16, D, dtype=dt)
        ab = _g(d.sch.abar, t, x0)                                                   # the old q_sample
        assert torch.equal(d.q_sample(x0, t, noise), ab.sqrt() * x0 + (1 - ab).sqrt() * noise)
        eps = torch.randn_like(x0)
        assert torch.equal(d.predict_x0(x0, t, eps), (x0 - (1 - ab).sqrt() * eps) / ab.sqrt())
        assert d.abar_on("cpu", dt).dtype == dt
    t0 = torch.tensor(5)
    assert torch.equal(d.q_sample(x0[:1], t0, noise[:1]), d.q_sample(x0[:1], torch.tensor([5]), noise[:1]))
    assert torch.equal(_g(d.sch.abar, t0, x0[:1]), d._abar_like(t0, x0[:1]))
    assert d.abar_on("cpu") is d.abar_on(torch.device("cpu"))                       # built once per device
    assert d.abar.dtype == torch.float64 and d.sch.abar.dtype == torch.float64      # samplers keep float64
    # the loss at fixed t / noise is unchanged
    net = _net(0.0)
    x0 = torch.randn(4, 16, D)
    tt, nz = torch.tensor([0, 3, 500, 999]), torch.randn(4, 16, D)
    ab = _g(d.sch.abar, tt, x0)
    with torch.no_grad():
        old = ((net(ab.sqrt() * x0 + (1 - ab).sqrt() * nz, tt).float() - nz) ** 2).mean()
        assert torch.equal(d.loss(net, x0, tt, nz), old)


def _orig_step(diff, net, opt, scaler, ema, x0, clip):
    """train.fast=false loop body (unchanged)."""
    loss = diff.loss(net, x0)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), clip))
    scaler.step(opt)
    scaler.update()
    ema.update(net)
    return loss.item(), gn


def test_fast_step_matches_original_step():
    """3 FastStep steps == 3 steps of the original loop body (same RNG order: t, noise, dropout), clipping active."""
    diff = GaussianDiffusion()
    net_a = _net()
    net_b = copy.deepcopy(net_a)
    ema_a, ema_b = EMA(net_a, 0.9999), EMA(net_b, 0.9999)
    opt_a = torch.optim.Adam(net_a.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_b = torch.optim.Adam(net_b.parameters(), lr=1e-3, weight_decay=1e-4)
    sc_a, sc_b = torch.amp.GradScaler("cuda", enabled=False), torch.amp.GradScaler("cuda", enabled=False)
    clip = 0.02                                       # small enough that clipping is active
    fs = train.FastStep(net_b, net_b, diff, ema_b, opt_b, sc_b, (8, 16, D), "cpu", grad_clip=clip)
    data = torch.randn(3, 8, 16, D)
    losses_a = []
    torch.manual_seed(123)
    for x0 in data:
        loss, gn = _orig_step(diff, net_a, opt_a, sc_a, ema_a, x0, clip)
        assert gn > clip
        losses_a.append(loss)
    torch.manual_seed(123)
    for x0 in data:
        fs.step(x0)
    assert abs(float(fs.loss_sum) - sum(losses_a)) < 1e-6
    for a, b in zip(net_a.parameters(), net_b.parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=0)
    for a, b in zip(ema_a.model.parameters(), ema_b.model.parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=0)
    assert ema_a.n == ema_b.n == 3 and fs.graph is None
    assert all(int(s["step"]) == 3 for s in opt_b.state.values())


def test_fast_step_loss_is_diffusion_loss():
    """The loss FastStep accumulates is diffusion.loss for the t / noise it draws (fixed via the seed)."""
    diff = GaussianDiffusion()
    net = _net(dropout=0.0)
    x0 = torch.randn(4, 16, D)
    torch.manual_seed(7)
    t = torch.randint(0, diff.T, (4,))
    noise = torch.randn_like(x0)
    with torch.no_grad():
        want = float(diff.loss(net, x0, t, noise))
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    fs = train.FastStep(net, net, diff, EMA(net), opt, torch.amp.GradScaler("cuda", enabled=False), x0.shape, "cpu")
    torch.manual_seed(7)
    fs.step(x0)
    assert abs(float(fs.loss_sum) - want) < 1e-7


def test_load_opt_state_keeps_flags():
    """A default-Adam state dict loads into a fused Adam without turning it back into a non-fused one, and the
    continued run matches the non-fused one; and back."""
    net = _net(dropout=0.0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x, t = torch.randn(2, 16, D), torch.tensor([1, 2])
    for _ in range(2):
        opt.zero_grad()
        net(x, t).pow(2).mean().backward()
        opt.step()
    sd = copy.deepcopy(opt.state_dict())
    net2 = copy.deepcopy(net)
    opt2 = torch.optim.Adam(net2.parameters(), lr=1e-3, fused=True)         # CPU fused Adam (torch >= 2.4)
    train.load_opt_state(opt2, sd)
    assert opt2.param_groups[0]["fused"] is True
    st = opt2.state[next(iter(net2.parameters()))]
    assert st["step"].dtype == torch.float32 and float(st["step"]) == 2
    x, t = torch.randn(2, 16, D), torch.tensor([3, 4])
    for o, m in ((opt, net), (opt2, net2)):
        o.zero_grad()
        m(x, t).pow(2).mean().backward()
        o.step()
    for a, b in zip(net.parameters(), net2.parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
    opt3 = torch.optim.Adam(copy.deepcopy(net2).parameters(), lr=1e-3)
    train.load_opt_state(opt3, opt2.state_dict())
    assert not opt3.param_groups[0]["fused"] and not opt3.param_groups[0]["capturable"]
    assert all(s["step"].device.type == "cpu" and float(s["step"]) == 3 for s in opt3.state.values())


def _steps(ck):
    return {int(s["step"]) for s in ck["opt"]["state"].values()}


def test_fast_run_resumes_from_original_loop(tmp_root):
    """fast:false 1 epoch -> fast:true resumes to 3 -> fast:false resumes to 4, with the right step counts;
    local_ckpt_dir copies are byte-identical; slim epoch_*.pt snapshots load with train.load; log.csv unchanged."""
    local = tmp_root / "local"
    ov = [o for o in OV if not o.startswith(("data.limit_train", "train.batch_size", "train.ckpt_every"))]
    ov += ["data.limit_train=150", "train.batch_size=64", "train.ckpt_every=2", "train.sample_every=100",
           f"train.local_ckpt_dir={local}"]
    logs = []
    rd = Path(train.run("configs/smoke.yaml", ov + ["train.epochs=1", "train.fast=false"], log=logs.append))
    ck = torch.load(rd / "last.pt", weights_only=False)
    assert ck["epoch"] == 1 and ck["step"] == 3                       # ceil(150 / 64): ragged last batch
    assert set(ck) == CK_KEYS and _steps(ck) == {3}
    assert any("3 steps/epoch" in m and "loop original" in m for m in logs)
    assert (local / "smoke" / "last.pt").exists()                    # written locally, copied to the run dir

    rd2 = Path(train.run("configs/smoke.yaml", ov + ["train.epochs=3", "train.fast=true"], log=logs.append))
    assert rd2 == rd and any("resumed" in m and "epoch 1, step 3" in m for m in logs)
    assert any("2 steps/epoch" in m and "loop fast" in m for m in logs)           # 150 // 64, drop_last
    ck = torch.load(rd / "last.pt", weights_only=False)
    assert ck["epoch"] == 3 and ck["step"] == 3 + 2 * 2 and set(ck) == CK_KEYS
    assert ck["ema"]["n"] == 7 and ck["timing"]["steps_timed"] == 7 and _steps(ck) == {7}
    rows = list(csv.DictReader(open(rd / "log.csv")))
    assert list(rows[0]) == ["epoch", "step", "loss", "lr", "sec_epoch", "val_t10", "val_t100", "val_t500", "val_t900"]
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3] and [int(r["step"]) for r in rows] == [3, 5, 7]
    assert all(0 < float(r["loss"]) < 10 and float(r["sec_epoch"]) > 0 and float(r["val_t10"]) > 0 for r in rows)

    snap = torch.load(rd / "epoch_0002.pt", weights_only=False)
    assert set(snap) == CK_KEYS - {"opt", "scaler"} and snap["epoch"] == 2 and snap["step"] == 5
    net, diff, codec, cfg = train.load(rd / "epoch_0002.pt", device="cpu")
    assert net.in_ch == 23 and codec.dim == 23
    p = train.sample(rd / "epoch_0002.pt", n=2, seed=0, steps=5, device="cpu")
    assert all(torch.isfinite(v).all() for v in p.values() if torch.is_tensor(v))
    for name in ("last.pt", "epoch_0002.pt"):                          # run dir == local copy, byte for byte
        assert (rd / name).read_bytes() == (local / "smoke" / name).read_bytes()
    assert not list(rd.glob("*.tmp")) and not list((local / "smoke").glob("*.tmp"))

    train.run("configs/smoke.yaml", ov + ["train.epochs=4", "train.fast=false"], log=logs.append)
    ck = torch.load(rd / "last.pt", weights_only=False)
    assert ck["epoch"] == 4 and ck["step"] == 7 + 3 and _steps(ck) == {10} and ck["ema"]["n"] == 10


def test_resume_without_optimizer_state_warns(tmp_root):
    ov = OV + ["train.epochs=1", "train.fast=true"]
    rd = Path(train.run("configs/smoke.yaml", ov))
    ck = torch.load(rd / "last.pt", weights_only=False)
    ck.pop("opt")
    torch.save(ck, rd / "last.pt")
    logs = []
    train.run("configs/smoke.yaml", OV + ["train.epochs=2", "train.fast=true"], log=logs.append)
    assert any("WARNING" in m and "no optimiser state" in m for m in logs)
    assert torch.load(rd / "last.pt", weights_only=False)["step"] == 8


def test_ckpt_writer(tmp_path):
    w = train.CkptWriter(tmp_path / "run")
    (tmp_path / "run").mkdir()
    w.save({"a": torch.ones(2)}, "x.pt")
    w.close()
    assert torch.equal(torch.load(tmp_path / "run" / "x.pt")["a"], torch.ones(2))
    # background copy: byte-identical, one copy in flight, no .tmp left behind
    w = train.CkptWriter(tmp_path / "run", tmp_path / "loc")
    for i in range(3):
        w.save({"a": torch.full((1000,), float(i))}, "last.pt")
    w.close()
    assert (tmp_path / "run" / "last.pt").read_bytes() == (tmp_path / "loc" / "last.pt").read_bytes()
    assert float(torch.load(tmp_path / "run" / "last.pt")["a"][0]) == 2
    assert not list(tmp_path.rglob("*.tmp"))
    # unusable local dir -> warning, straight into the run dir
    (tmp_path / "file").write_text("x")
    msgs = []
    w = train.CkptWriter(tmp_path / "run", tmp_path / "file" / "sub", log=msgs.append)
    assert w.local_dir is None and any("WARNING" in m for m in msgs)
    w.save({"b": 1}, "y.pt")
    w.close()
    assert torch.load(tmp_path / "run" / "y.pt")["b"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture needs a GPU")
def test_cuda_graph_step_trains_like_eager():
    """GPU only. Graph replay keeps the counters honest and trains like the eager fast path (random streams differ
    between graph and eager, so the losses are compared statistically)."""
    diff = GaussianDiffusion()
    data = torch.randn(40, 16, 16, D, device="cuda")
    out = {}
    for graph in (False, True):
        net = _net().cuda()
        ema = EMA(net, 0.9999)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, fused=True, capturable=graph)
        msgs = []
        fs = train.FastStep(net, net, diff, ema, opt, torch.amp.GradScaler("cuda", enabled=False),
                            (16, 16, D), "cuda", graph=graph, log=msgs.append)
        net.train()
        torch.manual_seed(0)
        for x0 in data:
            fs.step(x0)
        torch.cuda.synchronize()
        assert fs.capture_error is None, msgs
        assert (fs.graph is not None) == graph and ema.n == 40
        assert all(int(s["step"]) == 40 for s in opt.state.values())
        assert all(torch.isfinite(p).all() for p in ema.model.parameters())
        out[graph] = float(fs.loss_sum) / 40
    assert abs(out[True] - out[False]) < 0.25 * out[False], out
