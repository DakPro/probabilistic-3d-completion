"""M1 token checks on the SYNTHETIC SuperDec fits: round trip, zero padding, descending volume sort, ablation
codecs, normalisation statistics, serialisation."""
import torch

from std_diffusion import geometry as G
from std_diffusion.tokens import TokenCodec, as_params


def _valid(p):
    return p["exist"][..., 0] > 0.5


def test_token_round_trip(train_params):
    c = TokenCodec(K_max=16).fit_stats(train_params)
    tok = c.encode(train_params)
    assert tok.shape == (train_params["scale"].shape[0], 16, 15) and tok.dtype == torch.float32
    q, s = c.decode(tok), c.sort(train_params)
    v = _valid(s)
    assert torch.equal(_valid(q), v)
    for k in ("scale", "shape", "trans"):
        assert (q[k].double() - s[k])[v].abs().max() < 1e-5, k
    # rotations: fits are float32 matrices; decoded = Gram-Schmidt of their first two columns
    assert (q["rotate"].double() - s["rotate"])[v].abs().max() < 1e-5
    # re-encoding the decoded params is exact up to float32
    assert (c.encode(q) - tok).abs().max() < 1e-4


def test_padding_rows_exactly_zero(train_params):
    for K in (16, 128):
        c = TokenCodec(K_max=K).fit_stats(train_params)
        tok = c.encode(train_params)
        n = _valid(as_params(train_params)).sum(1)
        for i in range(tok.shape[0]):
            assert (tok[i, n[i]:] == 0).all()
            assert (tok[i, : n[i], -1] == 1).all()
        assert tok.shape[1] == K


def test_sort_is_descending_volume(train_params):
    c = TokenCodec().fit_stats(train_params)
    q = c.decode(c.encode(train_params))
    V = G.sq_volume(q["scale"].double(), q["shape"].double())
    v = _valid(q)
    for i in range(V.shape[0]):
        vi = V[i][v[i]]
        assert (vi[1:] <= vi[:-1] * (1 + 1e-5)).all()
        # valid slots are a prefix
        assert v[i][: int(v[i].sum())].all()


def test_y_and_native_orders(train_params):
    cy = TokenCodec(order="y").fit_stats(train_params)
    q = cy.decode(cy.encode(train_params))
    v = _valid(q)
    for i in range(q["trans"].shape[0]):
        ty = q["trans"][i, v[i], 1]
        assert (ty[1:] >= ty[:-1] - 1e-6).all()
    cn = TokenCodec(order="native").fit_stats(train_params)
    qn = cn.decode(cn.encode(train_params))
    assert torch.equal(_valid(qn), _valid(as_params(train_params)))


def test_normalisation_stats(train_params):
    c = TokenCodec().fit_stats(train_params)
    tok = c.encode(train_params)
    v = tok[..., -1] > 0.5
    x = tok[v][:, :14]
    assert x.mean(0).abs().max() < 1e-4
    assert (x.std(0) - 1).abs().max() < 1e-3


def test_ablation_codecs(train_params):
    # Euler: 12 dims
    ce = TokenCodec(rot="euler").fit_stats(train_params)
    te = ce.encode(train_params)
    assert te.shape[-1] == 12
    q, s = ce.decode(te), ce.sort(train_params)
    v = _valid(s)
    assert (q["rotate"].double() - s["rotate"])[v].abs().max() < 1e-4
    # A0: no existence, random order, pad with copies -> every slot is an existing primitive
    c0 = TokenCodec(rot="euler", order="random", existence=False).fit_stats(train_params)
    t0 = c0.encode(train_params)
    assert t0.shape[-1] == 11
    q0 = c0.decode(t0)
    assert (q0["exist"] == 1).all()
    s0 = as_params(train_params)
    for i in range(3):
        ex = s0["trans"][i][_valid(s0)[i]].float()
        d = torch.cdist(q0["trans"][i], ex).min(1).values
        assert d.max() < 1e-5
    # +-1 existence
    cp = TokenCodec(exist_values=(-1.0, 1.0)).fit_stats(train_params)
    tp = cp.encode(train_params)
    assert set(tp[..., -1].unique().tolist()) <= {-1.0, 1.0}
    assert torch.equal(_valid(cp.decode(tp)), _valid(cp.sort(train_params)))


def test_codec_state_round_trip(train_params):
    c = TokenCodec(K_max=128, order="y").fit_stats(train_params)
    c2 = TokenCodec.from_state(c.state_dict())
    assert torch.equal(c.encode(train_params), c2.encode(train_params))
