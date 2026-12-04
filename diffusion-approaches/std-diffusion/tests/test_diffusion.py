"""M3 model checks: U-Net shapes (K=16 and K=128), respaced 100-step sampler, overfit 8 shapes."""
import pytest
import torch

from std_diffusion.diffusion import EMA, GaussianDiffusion
from std_diffusion.tokens import TokenCodec
from std_diffusion.unet1d import UNet1D, n_params


@pytest.mark.parametrize("K", [16, 128])
def test_unet_shapes_fwd_bwd(K):
    net = UNet1D(in_ch=15)                                  # the chair.yaml architecture
    x = torch.randn(2, K, 15, requires_grad=True)
    t = torch.tensor([0, 999])
    y = net(x, t)
    assert y.shape == (2, K, 15)
    y.pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert 2e6 < n_params(net) < 12e6


def test_unet_generic_token_dim():
    net = UNet1D(in_ch=23, base=16, n_res=1)                 # flex-diffusion token width
    assert net(torch.randn(3, 16, 23), torch.randint(0, 1000, (3,))).shape == (3, 16, 23)
    with pytest.raises(AssertionError):
        net(torch.randn(1, 10, 23), torch.zeros(1, dtype=torch.long))   # K not divisible by 4


def test_schedule_and_respacing():
    d = GaussianDiffusion()
    assert d.T == 1000 and abs(float(d.betas[0]) - 1e-4) < 1e-12 and abs(float(d.betas[-1]) - 0.02) < 1e-12
    ts, ab, ab_prev, betas = d.respaced(100)
    assert len(ts) == 100 and ts[0] == 0 and ts[-1] == 999
    # respaced betas reproduce the trained abar at the kept timesteps
    assert torch.allclose(torch.cumprod(1 - betas, 0), d.abar[ts], rtol=1e-10)
    x0 = torch.randn(4096, 1)
    xt = d.q_sample(x0, torch.full((4096,), 999))
    assert abs(float(xt.std()) - 1.0) < 0.05


def test_respaced_sampler_runs_100_steps():
    d = GaussianDiffusion(shape=(16, 15))
    net = UNet1D(in_ch=15, base=16, n_res=1).eval()
    calls = []

    def project(x, t):
        calls.append(t)
        return x

    g = torch.Generator().manual_seed(0)
    x = d.p_sample_loop(net, 3, steps=100, project=project, generator=g)
    assert x.shape == (3, 16, 15) and torch.isfinite(x).all()
    assert len(calls) == 100 and calls[-1] == -1 and calls[0] == 989
    # deterministic given the generator
    x2 = d.p_sample_loop(net, 3, steps=100, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(x, x2)
    xd = d.ddim(net, 2, steps=10)
    assert xd.shape == (2, 16, 15) and torch.isfinite(xd).all()


def test_overfit_8_shapes(train_params):
    """PLAN M3: 8 shapes, loss -> < 0.05, samples ~ train shapes (SYNTHETIC fits, CPU, tiny net)."""
    torch.manual_seed(0)
    c = TokenCodec().fit_stats(train_params)
    tok = c.encode(train_params)[:8]
    net = UNet1D(in_ch=15, base=32, n_res=1, dropout=0.0)
    d = GaussianDiffusion(shape=(16, 15))
    ema = EMA(net, 0.999)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    x = tok.repeat(2, 1, 1)
    hist = []
    for it in range(1500):
        loss = d.loss(net, x)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        ema.update(net)
        hist.append(float(loss.detach()))
        if it >= 300 and sum(hist[-100:]) / 100 < 0.03:
            break
    run = sum(hist[-100:]) / 100
    assert run < 0.05, run
    # held-out estimate of the loss with the EMA net
    with torch.no_grad():
        ev = sum(float(d.loss(ema.model, tok.repeat(4, 1, 1))) for _ in range(10)) / 10
    assert ev < 0.05, ev
    s = d.p_sample_loop(ema.model.eval(), 8, steps=100, generator=torch.Generator().manual_seed(1))
    D = torch.cdist(s.reshape(8, -1), tok.reshape(8, -1))       # sample -> train token distance
    Dtt = torch.cdist(tok.reshape(8, -1), tok.reshape(8, -1)) + torch.eye(8) * 1e9
    nn = D.min(1).values
    # each sample is much closer to its nearest train shape than train shapes are to each other
    assert (nn < 0.3 * Dtt.min()).all(), (nn, Dtt.min())
    # and decodes to the same number of primitives
    q, t = c.decode(s), c.decode(tok)
    nq, nt = q["exist"].sum((1, 2)), t["exist"].sum((1, 2))
    assert (nq == nt[D.argmin(1)]).float().mean() >= 0.75
