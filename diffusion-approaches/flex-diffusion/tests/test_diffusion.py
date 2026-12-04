"""M3 model checks: U-Net shapes / fwd-bwd, DDPM schedule + respaced ancestral sampler (exact with an oracle
denoiser), projection hook, overfit-8-shapes on real pseudo-GT tokens."""
import math
import os

import pytest
import torch

from conftest import load_fits_cached
from flex_diffusion import data
from flex_diffusion import geometry as G
from flex_diffusion.diffusion import GaussianDiffusion, build as build_diffusion, space_timesteps
from flex_diffusion.tokens import TokenCodec
from flex_diffusion.unet1d import UNet1D


@pytest.mark.parametrize("K,D", [(16, 23), (128, 23), (16, 15), (16, 20)])
def test_unet_shapes_forward_backward(K, D):
    torch.manual_seed(0)
    net = UNet1D(in_ch=D, base=32, n_res=1)
    x = torch.randn(3, K, D)
    t = torch.tensor([0, 500, 999])
    y = net(x, t)
    assert y.shape == x.shape
    assert torch.count_nonzero(y) == 0                     # zero-initialised output conv
    with torch.no_grad():                                  # perturb the zero-init layers, then check gradients flow
        for p in net.parameters():
            p.add_(1e-2 * torch.randn_like(p))
    loss = net(x, t).pow(2).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    with pytest.raises(AssertionError):
        net(torch.randn(1, 10, D), torch.tensor([1]))      # K must be divisible by 4


def test_unet_default_size():
    net = UNet1D(in_ch=23)                                 # spec: base 64, mults (1,2,4), 2 res, attn (1,2)
    n = sum(p.numel() for p in net.parameters())
    assert 7.0e6 < n < 8.0e6                               # 7.53M (std PLAN's "3-5M" estimate is too low)


def test_schedule_and_respacing():
    d = GaussianDiffusion()
    assert d.sch.betas[0].item() == pytest.approx(1e-4) and d.sch.betas[-1].item() == pytest.approx(0.02)
    ts = space_timesteps(1000, 100)
    assert len(ts) == 100 and ts[0] == 0 and ts[-1] == 999 and ts == sorted(set(ts))
    r = d.sch.respace(ts)
    assert torch.allclose(r.abar, d.sch.abar[torch.tensor(ts)], rtol=1e-12)   # same marginals on the subset
    full = d._sampling_schedule(1000)
    assert full is d.sch
    d100 = build_diffusion({"T": 1000, "train_T": 100})
    assert d100.T == 100 and d100.sch.abar[-1] < 1e-3                          # betas scaled by 1000/T


class _Oracle(torch.nn.Module):
    """Exact eps for a data distribution that is a single point x0*."""

    def __init__(self, x0, diff):
        super().__init__()
        self.x0, self.diff, self.in_ch = x0, diff, x0.shape[-1]
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        ab = self.diff.sch.abar[t].float().view(-1, 1, 1)
        return (x - ab.sqrt() * self.x0) / (1 - ab).sqrt()


def test_respaced_sampler_exact_with_oracle_and_project_hook():
    d = GaussianDiffusion()
    x0 = torch.randn(1, 16, 23)
    net = _Oracle(x0, d)
    assert d.loss(net, x0.expand(4, -1, -1)).item() < 1e-10
    seen = []

    def project(x, t):
        seen.append(t)
        return x
    S = d.p_sample_loop(net, 5, steps=100, project=project, generator=torch.Generator().manual_seed(0))
    assert (S - x0).abs().max() < 1e-5
    ts = space_timesteps(1000, 100)
    assert seen == list(reversed(ts[:-1])) + [-1]                              # state timesteps, final = -1
    S2 = d.ddim(net, 2, steps=50)
    assert (S2 - x0).abs().max() < 1e-4
    # SDEdit start + RePaint-style projection keeps the projected entries exactly
    from flex_diffusion.sample import ChannelProjector
    m = torch.zeros(16, 23, dtype=torch.bool)
    m[0] = True
    v = torch.full((16, 23), 3.0)
    S3 = d.p_sample_loop(net, 2, steps=20, project=ChannelProjector(d, m, v), x_init=x0.expand(2, -1, -1),
                         t_start=300)
    assert (S3[:, 0] == 3.0).all() and (S3[:, 1:] - x0[:, 1:]).abs().max() < 1e-3


def test_sampler_two_point_mixture_is_unbiased():
    """Oracle denoiser for an equal mixture of two points: ancestral samples land on both modes."""
    d = GaussianDiffusion()
    a, b = torch.full((1, 4, 3), -1.0), torch.full((1, 4, 3), 1.0)

    class Mix(torch.nn.Module):
        in_ch = 3

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, t):
            ab = d.sch.abar[t].float().view(-1, 1, 1)
            la = -((x - ab.sqrt() * a) ** 2).sum((1, 2)) / (2 * (1 - ab.view(-1)))
            lb = -((x - ab.sqrt() * b) ** 2).sum((1, 2)) / (2 * (1 - ab.view(-1)))
            w = torch.sigmoid(lb - la).view(-1, 1, 1)
            m = (1 - w) * a + w * b
            return (x - ab.sqrt() * m) / (1 - ab).sqrt()
    S = d.p_sample_loop(Mix(), 200, steps=100, K=4, D=3, generator=torch.Generator().manual_seed(0))
    s = S.mean((1, 2))
    assert ((s - 1).abs() < 1e-3).sum() + ((s + 1).abs() < 1e-3).sum() == 200
    assert 70 < int((s > 0).sum()) < 130


OVERFIT_STEPS = int(os.environ.get("FLEX_OVERFIT_STEPS", "0"))


def test_overfit_8_shapes():
    """8 real chairs (23-dim tokens): the eps-loss goes below 0.05 and the denoiser has memorised the shapes: from
    x_t at t=200 (fixed noise) the predicted x0 is nearest to the right training shape.
    FLEX_OVERFIT_STEPS=12000 (opt-in, ~10 min on one CPU thread) additionally draws 16 full 100-step samples and
    prints their RMS distance to the nearest training shape. Measured (12k steps, spec'd GN head): 4/16 within
    0.02-0.07, median 0.38 (closest pair of distinct training shapes: 0.48), i.e. memorisation is only emerging; see
    README "High-t identity". Asserted there: no NaN, median < 1, at least one sample within 0.1."""
    torch.manual_seed(0)
    P = G.index(load_fits_cached("train", 0.8), slice(0, 8))
    codec = TokenCodec().fit(P)
    X = data.build_tokens(P, codec)
    d = GaussianDiffusion()
    steps = OVERFIT_STEPS or 1500
    net = UNet1D(23, base=32, n_res=1, dropout=0.0, attn_levels=())
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        x0 = X[torch.randint(0, 8, (16,))]
        loss = d.loss(net, x0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
    net.eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        Xr = X.repeat(32, 1, 1)
        ev = sum(d.loss(net, Xr, noise=torch.randn(Xr.shape, generator=g)).item() for _ in range(4)) / 4
        assert ev < 0.05, ev
        t = torch.full((8,), 200)
        xt = d.q_sample(X, t, torch.randn(X.shape, generator=g))
        x0h = d.predict_x0(xt, t, net(xt, t))
        dist = torch.cdist(x0h.reshape(8, -1), X.reshape(8, -1))
        assert (dist.argmin(1) == torch.arange(8)).all()
        if OVERFIT_STEPS:
            S = d.p_sample_loop(net, 16, steps=100, generator=torch.Generator().manual_seed(0))
            rms = (torch.cdist(S.reshape(16, -1), X.reshape(8, -1)) / math.sqrt(16 * 23)).min(1).values
            print("overfit samples: nearest-train RMS", [round(v, 3) for v in rms.tolist()])
            assert torch.isfinite(S).all() and rms.median() < 1.0 and (rms < 0.1).any(), rms
