import numpy as np
import pytest
import torch

from model.data.synthetic import generate_params, simulate_partial_init
from model.data.partial import random_partial_view
from model.diffusion import CompletionConfig, EMA, GaussianDiffusion, PartialCompleter
from model.models import build_denoiser
from model.sq.geometry import decode_points
from model.sq.tokens import TOKEN_DIM, TokenCodec

K = 16


@pytest.fixture(scope="module")
def setup():
    chairs = generate_params(48, P=K, seed=0)
    codec = TokenCodec(K=K).fit(chairs)
    return chairs, codec, codec.encode(chairs)


@pytest.mark.parametrize("cfg", [dict(type="transformer", d_model=32, depth=2, heads=4), dict(type="unet", base=16)])
@pytest.mark.parametrize("num_classes", [0, 3])
def test_denoiser_shapes(cfg, num_classes):
    m = build_denoiser(cfg, TOKEN_DIM, K, num_classes)
    x, t = torch.randn(5, K, TOKEN_DIM), torch.randint(0, 1000, (5,))
    cls = torch.randint(0, max(num_classes, 1), (5,)) if num_classes else None
    assert m(x, t, cls).shape == x.shape
    assert torch.allclose(m(x, t, cls), torch.zeros_like(x))  # zero-init output layer


def test_schedule_and_q_sample():
    d = GaussianDiffusion(T=1000)
    assert (d.alphas_cumprod[1:] < d.alphas_cumprod[:-1]).all() and d.alphas_cumprod[-1] < 1e-3
    x0 = torch.randn(4096, 4, 3)
    xt, n = d.q_sample(x0, torch.full((4096,), 500))
    ab = d.alphas_cumprod[500]
    assert abs(((xt - ab.sqrt() * x0) / (1 - ab).sqrt()).std() - 1) < 0.05


def test_loss_decreases_when_overfitting(setup):
    _, _, tok = setup
    torch.manual_seed(0)
    m = build_denoiser(dict(type="transformer", d_model=64, depth=3, heads=4), TOKEN_DIM, K)
    d = GaussianDiffusion(T=1000)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4)
    first = last = None
    for i in range(150):
        loss, logs = d.loss(m, tok[:32])
        opt.zero_grad(); loss.backward(); opt.step()
        first = loss.item() if i == 0 else first
        last = loss.item()
    assert set(logs) == {"pose", "size", "shape", "deform", "exist"}
    assert last < 0.8 * first


def test_group_weights_change_loss(setup):
    _, _, tok = setup
    m = build_denoiser(dict(type="transformer", d_model=32, depth=1, heads=4), TOKEN_DIM, K)
    torch.manual_seed(0); l1 = GaussianDiffusion().loss(m, tok[:8])[0]
    torch.manual_seed(0); l2 = GaussianDiffusion(group_weights={"deform": 0.0}).loss(m, tok[:8])[0]
    assert l2 < l1


def test_ema_tracks_model():
    m = torch.nn.Linear(3, 3)
    ema = EMA(m, 0.9)
    with torch.no_grad():
        m.weight.add_(1.0)
    for _ in range(50):
        ema.update(m)
    assert torch.allclose(ema.model.weight, m.weight, atol=1e-2)


def test_reverse_from_partial_noise_shapes_and_clip(setup):
    _, _, tok = setup
    m = build_denoiser(dict(type="transformer", d_model=32, depth=1, heads=4), TOKEN_DIM, K)
    d = GaussianDiffusion()
    x_t, _ = d.q_sample(tok[:3], torch.full((3,), 300))
    out = d.reverse(m, x_t, 300, num_steps=10, eta=0.5)
    assert out.shape == tok[:3].shape and torch.isfinite(out).all()
    sample = d.sample(m, (2, K, TOKEN_DIM), num_steps=5)
    assert sample.shape == (2, K, TOKEN_DIM)


def test_guidance_reduces_data_loss(setup):
    """With an (untrained) denoiser the only thing that can fit the observation is the guidance term."""
    chairs, codec, _ = setup
    rng = np.random.default_rng(0)
    p = {k: v[0:1] for k, v in chairs.items()}
    gt = decode_points(p, 1024)[0].numpy()
    part, _ = random_partial_view(gt, rng)
    init = simulate_partial_init(p, part, rng, trans_noise=0.03, scale_noise=0.15)
    m = build_denoiser(dict(type="transformer", d_model=32, depth=1, heads=4), TOKEN_DIM, K)
    d = GaussianDiffusion()
    res = {}
    for lam in (0.0, 0.05):
        cfg = CompletionConfig(strength=0.1, num_steps=20, num_samples=2, guidance_lambda=lam, n_obs_points=512)
        comp = PartialCompleter(m, d, codec, "cpu", cfg)
        g = torch.Generator().manual_seed(0)
        out = comp.refine(init, part, generator=g)
        res[lam] = out["data_loss_final"].mean().item()
        assert out["params"]["scale"].shape == (2, K, 3)
    assert res[0.05] < res[0.0]


def test_free_empty_and_guide_exist_paths(setup):
    chairs, codec, _ = setup
    rng = np.random.default_rng(1)
    p = {k: v[1:2] for k, v in chairs.items()}
    part, _ = random_partial_view(decode_points(p, 512)[0].numpy(), rng)
    init = simulate_partial_init(p, part, rng, min_points=80)
    m = build_denoiser(dict(type="transformer", d_model=32, depth=1, heads=4), TOKEN_DIM, K)
    cfg = CompletionConfig(strength=0.3, num_steps=6, num_samples=3, free_empty=True, guide_exist=True, n_obs_points=256)
    out = PartialCompleter(m, GaussianDiffusion(), codec, "cpu", cfg).refine(init, part)
    assert out["tokens"].shape == (3, K, TOKEN_DIM) and torch.isfinite(out["tokens"]).all()
    assert out["init_tokens"].shape == (1, K, TOKEN_DIM)
    assert out["data_loss_final"].shape == (3,)


def test_strength_zero_returns_the_initial_guess(setup):
    chairs, codec, _ = setup
    p = {k: v[2:3] for k, v in chairs.items()}
    part = decode_points(p, 256)[0].numpy()
    m = build_denoiser(dict(type="transformer", d_model=32, depth=1, heads=4), TOKEN_DIM, K)
    out = PartialCompleter(m, GaussianDiffusion(), codec, "cpu", CompletionConfig(strength=0.0, num_samples=2)).refine(p, part)
    assert torch.allclose(out["tokens"], out["init_tokens"].expand(2, -1, -1))
    assert torch.allclose(out["data_loss_final"], out["data_loss_init"].expand(2))
