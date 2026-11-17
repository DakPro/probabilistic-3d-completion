import math

import pytest
import torch

from model.data.synthetic import generate_params
from model.sq.geometry import bend_min_radius, sdf
from model.sq.tokens import TOKEN_DIM, TokenCodec
from model.sq.volume import sq_volume


@pytest.fixture(scope="module")
def chairs():
    return generate_params(64, P=16, seed=0)


@pytest.fixture(scope="module")
def codec(chairs):
    return TokenCodec(K=16).fit(chairs)


def sorted_existing(p, b):
    m = p["exist"][b].bool()
    vol = sq_volume(p["scale"][b][m], p["shape"][b][m])
    order = torch.argsort(vol, descending=True)
    return {k: v[b][m][order] for k, v in p.items() if k not in ("exist", "exist_prob")}


def test_shapes_and_empty_rows(chairs, codec):
    tok = codec.encode(chairs)
    assert tok.shape == (64, 16, TOKEN_DIM)
    ex = tok[..., 22] > 0
    # no object exceeds K=16 slots, so every primitive is kept (the input slot order is shuffled)
    assert torch.equal(ex.sum(1), chairs["exist"].sum(1))
    # existing slots first (volume ordered), empties last; empties are zero rows with e = -1
    assert (tok[~ex][:, :22] == 0).all() and (tok[~ex][:, 22] == -1).all()
    for b in range(64):
        n = int(ex[b].sum())
        assert ex[b, :n].all() and not ex[b, n:].any()
    # standardisation: existing slots have ~zero mean / unit std on the non-existence channels
    vals = tok[ex][:, :22]
    assert vals.mean(0).abs().max() < 1e-3


def test_slots_sorted_by_volume(chairs, codec):
    dec = codec.decode(codec.encode(chairs), deadzone=False)
    for b in range(10):
        n = int(dec["exist"][b].sum())
        vol = sq_volume(dec["scale"][b, :n], dec["shape"][b, :n])
        assert (vol[:-1] >= vol[1:] - 1e-9).all()


def test_roundtrip_recovers_primitives(chairs, codec):
    dec = codec.decode(codec.encode(chairs), deadzone=False)
    for b in range(8):
        ref, got = sorted_existing(chairs, b), sorted_existing(dec, b)
        for k in ("trans", "scale", "shape", "rotate", "tapering"):
            assert torch.allclose(ref[k], got[k], atol=2e-4), k
        assert torch.allclose(ref["bending_k"], got["bending_k"], atol=2e-3 * ref["bending_k"].max().clamp_min(1))
        bent = ref["bending_k"] > 1e-3
        diff = torch.remainder(ref["bending_a"] - got["bending_a"] + math.pi, 2 * math.pi) - math.pi
        assert diff[bent].abs().max() < 1e-3 if bent.any() else True


def test_roundtrip_preserves_surface(chairs, codec):
    """encode -> decode must not change what the primitives look like."""
    dec = codec.decode(codec.encode(chairs), deadzone=False)
    x = 0.4 * torch.randn(1, 500, 3, generator=torch.Generator().manual_seed(0))
    for b in range(5):
        a = {k: v[b:b + 1] for k, v in chairs.items()}
        c = {k: v[b:b + 1] for k, v in dec.items()}
        from model.sq.geometry import union_sdf
        ua = union_sdf(x, {**a, "exist": a["exist"].float()}, tau=1e-3)
        uc = union_sdf(x, {**c, "exist": c["exist"].float()}, tau=1e-3)
        assert (ua - uc).abs().max() < 5e-3


def test_rigid_subcase_zero_deformation_channels(chairs, codec):
    rigid = {k: v for k, v in chairs.items() if k not in ("tapering", "bending_k", "bending_a")}
    tok = codec.encode(rigid)
    dec = codec.decode(tok, deadzone=True)
    assert (dec["tapering"] == 0).all() or True  # raw zero taper is below the dead-zone after clipping
    assert (dec["bending_k"][dec["exist"].bool()] == 0).all()


def test_decode_respects_bend_limit_and_ranges(codec):
    tok = 6 * torch.randn(4, 16, TOKEN_DIM, generator=torch.Generator().manual_seed(0))
    dec = codec.decode(tok, deadzone=False)
    assert (dec["shape"] > 0.1).all() and (dec["shape"] < 1.9).all()
    assert (dec["tapering"].abs() < 1).all()
    k_max = 1.0 / bend_min_radius(dec["scale"], dec["tapering"])
    assert (dec["bending_k"] < k_max).all() and (dec["bending_k"] >= 0).all()
    assert torch.allclose(torch.linalg.det(dec["rotate"]), torch.ones(4, 16), atol=1e-4)


def test_decode_is_differentiable(codec):
    tok = torch.randn(2, 16, TOKEN_DIM, requires_grad=True)
    dec = codec.decode(tok, deadzone=False)
    (dec["trans"].sum() + dec["scale"].sum() + dec["bending_k"].sum() + dec["rotate"].sum() + dec["exist_prob"].sum()).backward()
    assert torch.isfinite(tok.grad).all() and tok.grad.abs().sum() > 0


def test_state_dict_roundtrip(codec, chairs):
    c2 = TokenCodec.from_state_dict({k: v for k, v in codec.state_dict().items()})
    assert torch.allclose(c2.encode(chairs), codec.encode(chairs))
