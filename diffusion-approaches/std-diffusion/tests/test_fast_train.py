"""train.fast (FastStep, foreach EMA, device abar, checkpoint I/O): same maths as the original loop; resumes from
checkpoints of the original loop; epoch_*.pt snapshots load. CPU tests; the CUDA-graph test needs a GPU."""
import copy
import json

import pytest
import torch

from std_diffusion import train
from std_diffusion.diffusion import EMA, GaussianDiffusion
from std_diffusion.unet1d import UNet1D

from test_train_smoke import _cfg_kw


def _net(dropout=0.1):
    torch.manual_seed(0)
    net = UNet1D(in_ch=15, base=16, n_res=1, dropout=dropout)
    for p in net.parameters():                       # zero-init convs would make some updates trivial
        p.data.add_(0.01 * torch.randn_like(p))
    return net


class _LoopEMA:
    """The pre-foreach EMA.update (Python loop), kept here as the reference."""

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


def test_q_sample_device_abar_matches_old():
    d = GaussianDiffusion()
    x0, noise = torch.randn(9, 16, 15), torch.randn(9, 16, 15)
    t = torch.tensor([-1, 0, 1, 10, 100, 500, 900, 998, 999])
    ab_old = d.abar_at(t.cpu()).to(x0.device, torch.float32).reshape(-1, 1, 1)   # the old q_sample
    old = ab_old.sqrt() * x0 + (1 - ab_old).sqrt() * noise
    assert torch.equal(d.q_sample(x0, t, noise), old)
    assert torch.equal(d.q_sample(x0[:1], torch.tensor(5), noise[:1]),
                       d.q_sample(x0[:1], torch.tensor([5]), noise[:1]))
    assert torch.equal(d.q_sample(x0, torch.full((9,), -1), noise), x0)         # t < 0: clean data
    assert d.abar_on("cpu").dtype == torch.float32 and d.abar.dtype == torch.float64   # sampler keeps float64


def test_fast_step_matches_original_step():
    """3 FastStep steps == 3 steps of the original loop body (same RNG order: t, noise, dropout)."""
    diff = GaussianDiffusion()
    net_a = _net()
    net_b = copy.deepcopy(net_a)
    ema_a, ema_b = EMA(net_a, 0.9999), EMA(net_b, 0.9999)
    opt_a = torch.optim.Adam(net_a.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_b = torch.optim.Adam(net_b.parameters(), lr=1e-3, weight_decay=1e-4)
    sc_a, sc_b = torch.amp.GradScaler("cuda", enabled=False), torch.amp.GradScaler("cuda", enabled=False)
    clip = 0.02                                       # small enough that clipping is active
    fs = train.FastStep(net_b, net_b, diff, ema_b, opt_b, sc_b, (8, 16, 15), "cpu", grad_clip=clip)
    data = torch.randn(3, 8, 16, 15)
    losses_a = []
    torch.manual_seed(123)
    for x0 in data:                                   # train.fast=false loop body
        loss = diff.loss(net_a, x0)
        opt_a.zero_grad(set_to_none=True)
        sc_a.scale(loss).backward()
        sc_a.unscale_(opt_a)
        assert float(torch.nn.utils.clip_grad_norm_(net_a.parameters(), clip)) > clip
        sc_a.step(opt_a)
        sc_a.update()
        ema_a.update(net_a)
        losses_a.append(float(loss.detach()))
    torch.manual_seed(123)
    for x0 in data:
        fs.step(x0)
    assert abs(float(fs.loss_sum) - sum(losses_a)) < 1e-6
    for a, b in zip(net_a.parameters(), net_b.parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=0)
    for a, b in zip(ema_a.model.parameters(), ema_b.model.parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=0)
    assert ema_a.n == ema_b.n == 3 and fs.graph is None


def test_fast_step_loss_is_diffusion_loss():
    """The loss FastStep accumulates is diffusion.loss for the t / noise it draws (fixed via the seed)."""
    diff = GaussianDiffusion()
    net = _net(dropout=0.0)
    x0 = torch.randn(4, 16, 15)
    torch.manual_seed(7)
    t = torch.randint(0, diff.T, (4,))
    noise = torch.randn_like(x0)
    with torch.no_grad():
        want = float(diff.loss(net, x0, t, noise))
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    fs = train.FastStep(net, net, diff, EMA(net), opt, torch.amp.GradScaler("cuda", enabled=False),
                        x0.shape, "cpu")
    torch.manual_seed(7)
    fs.step(x0)
    assert abs(float(fs.loss_sum) - want) < 1e-7


def test_load_opt_state_keeps_flags():
    """An old (default Adam) state dict loads into a fused Adam without turning it back into a non-fused one,
    and the continued run matches the non-fused one."""
    net = _net(dropout=0.0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        net(torch.randn(2, 16, 15), torch.tensor([1, 2])).pow(2).mean().backward()
        opt.step()
    sd = copy.deepcopy(opt.state_dict())
    net2 = copy.deepcopy(net)
    opt2 = torch.optim.Adam(net2.parameters(), lr=1e-3, fused=True)         # CPU fused Adam (torch >= 2.4)
    train.load_opt_state(opt2, sd)
    assert opt2.param_groups[0]["fused"] is True
    st = opt2.state[next(iter(net2.parameters()))]
    assert st["step"].dtype == torch.float32 and float(st["step"]) == 2
    x, t = torch.randn(2, 16, 15), torch.tensor([3, 4])
    for o, m in ((opt, net), (opt2, net2)):
        o.zero_grad()
        m(x, t).pow(2).mean().backward()
        o.step()
    for a, b in zip(net.parameters(), net2.parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
    # and back: a fused state dict into a default Adam keeps it default, step on the CPU
    opt3 = torch.optim.Adam(copy.deepcopy(net2).parameters(), lr=1e-3)
    train.load_opt_state(opt3, opt2.state_dict())
    assert not opt3.param_groups[0]["fused"] and not opt3.param_groups[0]["capturable"]


def test_fast_run_resumes_from_original_loop(synthetic_dir, tmp_path):
    """fast:false 1 epoch -> fast:true resumes to 3 -> fast:false resumes to 4; local_ckpt_dir copies; slim
    epoch_*.pt snapshots load with train.load."""
    kw = _cfg_kw(synthetic_dir, tmp_path)
    kw.update(data__limit_train=150, train__n_eval_samples=0, train__ckpt_every=2, train__last_every=1,
              train__val_every=1, train__local_ckpt_dir=str(tmp_path / "local"))
    logs = []
    rd = train.run("configs/smoke.yaml", log=logs.append, train__epochs=1, train__fast=False, **kw)
    ck = torch.load(rd / "last.pt", weights_only=False)
    assert ck["epoch"] == 1 and ck["step"] == 3                       # ceil(150 / 64): ragged last batch
    assert set(ck) == {"net", "ema", "opt", "scaler", "epoch", "step", "codec", "cfg", "rng", "timing"}
    assert (tmp_path / "local" / "smoke_test" / "last.pt").exists()  # written locally, copied to the run dir

    rd2 = train.run("configs/smoke.yaml", log=logs.append, train__epochs=3, train__fast=True, **kw)
    assert rd2 == rd and any("resumed" in m and "epoch 1" in m for m in logs)
    assert any("2 steps/epoch" in m and "loop fast" in m for m in logs)          # 150 // 64, drop_last
    ck = torch.load(rd / "last.pt", weights_only=False)
    assert ck["epoch"] == 3 and ck["step"] == 3 + 2 * 2
    assert set(ck) == {"net", "ema", "opt", "scaler", "epoch", "step", "codec", "cfg", "rng", "timing"}
    assert ck["ema"]["n"] == 7 and ck["timing"]["steps_timed"] == 7
    assert all(int(s["step"]) == 7 for s in ck["opt"]["state"].values())
    recs = [json.loads(l) for l in open(rd / "log.jsonl")]
    assert [r["epoch"] for r in recs] == [1, 2, 3] and all(torch.isfinite(torch.tensor(r["loss"])) for r in recs)
    assert all("val_eps_mse" in r for r in recs)

    snap = torch.load(rd / "epoch_2.pt", weights_only=False)
    assert "opt" not in snap and "scaler" not in snap and snap["epoch"] == 2 and snap["step"] == 5
    net, diffusion, codec, cfg = train.load(rd / "epoch_2.pt", device="cpu")
    p = train.sample((net, diffusion, codec, cfg), 2, seed=0, steps=5)
    assert torch.isfinite(p["trans"]).all()
    # last.pt in the run dir is the same file as the local one
    assert (rd / "last.pt").read_bytes() == (tmp_path / "local" / "smoke_test" / "last.pt").read_bytes()
    assert not list(rd.glob("*.tmp"))

    train.run("configs/smoke.yaml", log=logs.append, train__epochs=4, train__fast=False, **kw)
    ck = torch.load(rd / "last.pt", weights_only=False)
    assert ck["epoch"] == 4 and ck["step"] == 7 + 3


def test_ckpt_writer_without_local_dir(tmp_path):
    w = train.CkptWriter(tmp_path)
    w.save({"a": torch.ones(2)}, "x.pt")
    w.close()
    assert torch.equal(torch.load(tmp_path / "x.pt")["a"], torch.ones(2)) and not list(tmp_path.glob("*.tmp"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture needs a GPU")
def test_cuda_graph_step_trains_like_eager():
    """GPU only. Graph replay keeps counters honest and trains like the eager fast path (random streams differ
    between graph and eager, so the losses are compared statistically)."""
    diff = GaussianDiffusion()
    data = torch.randn(40, 16, 16, 15, device="cuda")
    out = {}
    for graph in (False, True):
        net = _net().cuda()
        ema = EMA(net, 0.9999)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, fused=True, capturable=graph)
        fs = train.FastStep(net, net, diff, ema, opt, torch.amp.GradScaler("cuda", enabled=False),
                            (16, 16, 15), "cuda", graph=graph)
        torch.manual_seed(0)
        for x0 in data:
            fs.step(x0)
        torch.cuda.synchronize()
        assert fs.capture_error is None
        assert (fs.graph is not None) == graph and ema.n == 40
        assert all(int(s["step"]) == 40 for s in opt.state.values())
        assert all(torch.isfinite(p).all() for p in ema.model.parameters())
        out[graph] = float(fs.loss_sum) / 40
    assert abs(out[True] - out[False]) < 0.25 * out[False], out
