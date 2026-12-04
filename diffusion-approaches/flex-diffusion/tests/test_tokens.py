"""M1 codec checks: 23-dim round trip on real pseudo-GT (surface CD < 1e-6), exact round trip for unbent/untapered
primitives, zero padding, descending volume sort, tie-breaking, ablation encodings, normalisation."""
import math

import numpy as np
import pytest
import torch

from conftest import load_fits_cached, load_val_params, prim
from flex_diffusion import data
from flex_diffusion import geometry as G
from flex_diffusion.tokens import TokenCodec


def _surface_cd_per_slot(p, q, perm, n=16):
    """Max-over-points distance between slot perm[i] of p and slot i of q on the same fixed (eta, omega) grid."""
    a = G.surface_points_grid(p, n, n)                         # (B,P,N,3)
    b = G.surface_points_grid(q, n, n)[:, : a.shape[1]]
    a = a.gather(1, perm[:, :, None, None].expand(-1, -1, a.shape[2], 3))
    return (a - b).norm(dim=-1).amax(-1)                      # (B,P), pointwise (stronger than Chamfer)


@pytest.fixture(scope="module")
def real():
    p = load_val_params(64)
    codec = TokenCodec().fit(data.params_torch(load_fits_cached("train", 0.8)))
    return p, codec


def test_layout_23():
    c = TokenCodec()
    assert c.dim == 23 and c.n_geo == 22
    assert [(k, s.stop - s.start) for k, s in c.slices.items()] == \
        [("t", 3), ("rot", 6), ("a", 3), ("eps", 2), ("tau", 2), ("b", 6), ("e", 1)]
    assert TokenCodec(rotation="euler").dim == 20 and TokenCodec(existence=False).dim == 22


def test_round_trip_real_pseudo_gt(real):
    """params -> token -> params on 64 real val chairs: surface CD < 1e-6 for every valid primitive."""
    p, codec = real
    tok, perm = codec.encode(p, return_perm=True)
    assert tok.shape == (64, 16, 23) and tok.dtype == torch.float64
    q = codec.decode(tok)
    act = G.active_mask(p)
    act_sorted = act.gather(1, perm)
    assert (G.active_mask(q) == act_sorted).all()
    d = _surface_cd_per_slot(p, q, perm)
    assert d[act_sorted].max() < 1e-6, d[act_sorted].max()
    # float32 tokens (what training sees): still sub-micrometre in ONet units
    q32 = codec.decode(tok.float().double())
    assert _surface_cd_per_slot(p, q32, perm)[act_sorted].max() < 1e-4


def test_exact_round_trip_unbent_untapered(real):
    p, codec = real
    p = G.sanitize(G.rigidify(p))          # sanitize: the npz stores float32 R (orthonormal to ~5e-7 only)
    q = codec.decode(codec.encode(p, return_perm=True)[0])
    perm = codec.permutation(p)
    act = G.active_mask(p).gather(1, perm)
    for k in ("trans", "scale", "shape", "rotate", "tapering", "bending_k"):
        src = p[k].gather(1, perm.view(*perm.shape, *([1] * (p[k].dim() - 2))).expand_as(p[k]))
        assert (src[act] - q[k][act]).abs().max() < 1e-12, k
    assert (q["tapering"][act] == 0).all() and (q["bending_k"][act] == 0).all()


def test_padding_zero_and_descending_volume(real):
    p, codec = real
    tok = codec.encode(p)
    valid = codec.valid_mask(tok)
    nv = valid.sum(1)
    assert (valid == (torch.arange(16)[None] < nv[:, None])).all()           # valid slots first
    assert (tok[~valid] == 0).all()                                           # padding rows exactly zero (incl. e)
    assert set(tok[..., 22].unique().tolist()) <= {0.0, 1.0}
    q = codec.decode(tok)
    v = G.params_flex_volume(q)
    dv = (v[:, :-1] - v[:, 1:]) / v[:, :-1]
    pair = valid[:, :-1] & valid[:, 1:]
    assert (dv[pair] > -1e-6).all()                                            # non-increasing (1e-6 tie rounding)
    # K_max = 128: same tokens, then zero rows
    c128 = TokenCodec(K_max=128)
    c128.mean, c128.std = codec.mean, codec.std
    t128 = c128.encode(p)
    assert t128.shape[1] == 128 and torch.equal(t128[:, :16], tok) and (t128[:, 16:] == 0).all()


def test_tie_break_by_ty():
    a = prim([0.1, 0.1, 0.1], [1, 1], [0, 0], [0, 0, 0], [0, 0, 0], t=[0, 0.3, 0])
    b = prim([0.1, 0.1, 0.1], [1, 1], [0, 0], [0, 0, 0], [0, 0, 0], t=[0, -0.2, 0])
    c = prim([0.1, 0.1, 0.1 * (1 + 3e-7)], [1, 1], [0, 0], [0, 0, 0], [0, 0, 0], t=[0, 0.1, 0])  # tie at 1e-6
    big = prim([0.2, 0.1, 0.1], [1, 1], [0, 0], [0, 0, 0], [0, 0, 0], t=[0, 0.5, 0])
    p = {k: torch.cat([a[k], b[k], c[k], big[k]], 1) for k in a}
    perm = TokenCodec().permutation(p)
    assert perm[0].tolist() == [3, 1, 2, 0]                                    # largest, then ties by ascending t_y
    assert TokenCodec(order="y").permutation(p)[0].tolist() == [1, 2, 0, 3]
    assert TokenCodec(order="native").permutation(p)[0].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("kw", [dict(bend_enc="raw"), dict(bend_enc="k"), dict(taper_enc="atanh"),
                                dict(rotation="euler"), dict(exist_pm1=True), dict(normalize=False),
                                dict(order="volume_sq"), dict(order="y"), dict(order="random"),
                                dict(order="native")])
def test_ablation_encodings_round_trip(real, kw):
    p, _ = real
    p = G.index(p, slice(0, 16))
    codec = TokenCodec(**kw).fit(p)
    tok, perm = codec.encode(p, return_perm=True, generator=torch.Generator().manual_seed(0))
    assert tok.shape[-1] == codec.dim
    q = codec.decode(tok)
    act = G.active_mask(p).gather(1, perm)
    assert (G.active_mask(q) == act).all()
    tol = 1e-5 if kw.get("rotation") == "euler" else 1e-6                     # Euler near gimbal lock
    assert _surface_cd_per_slot(p, q, perm)[act].max() < tol


def test_no_existence_A0_round_trip(real):
    p, _ = real
    p = G.index(p, slice(0, 8))
    codec = TokenCodec(existence=False, rotation="euler", order="random").fit(p)
    tok = codec.encode(p, generator=torch.Generator().manual_seed(0))
    assert tok.shape == (8, 16, 19) and (tok.abs().sum(-1) > 0).all()        # every slot filled by a copy
    q = codec.decode(tok)
    nq = G.active_mask(q).sum(1)
    assert (nq == G.active_mask(p).sum(1)).all()                               # duplicates removed
    vp = torch.sort(G.params_flex_volume(p) * G.active_mask(p), 1).values
    vq = torch.sort(G.params_flex_volume(q) * G.active_mask(q), 1).values
    assert torch.allclose(vp, vq, rtol=1e-4)


def test_normalisation_and_state_dict(real):
    _, codec = real
    p = data.params_torch(G.index(load_fits_cached("train", 0.8), slice(0, 3318)))
    tok = codec.encode(p)
    v = tok[codec.valid_mask(tok)][:, :22]
    assert v.mean(0).abs().max() < 1e-6 and (v.std(0) - 1).abs().max() < 1e-3
    c2 = TokenCodec.from_state_dict(codec.state_dict())
    assert torch.equal(c2.encode(p), tok) and c2.config() == codec.config()


def test_bend_encoding_is_scale_invariant_and_zero_for_unbent():
    """b = k s (cos a, sin a): unbent -> exactly 0 whatever a; uniform rescaling of a bent prim leaves b fixed."""
    c = TokenCodec()
    p1 = prim([0.1, 0.2, 0.3], [0.5, 0.5], [0.1, 0.2], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    assert (c.encode_raw(p1)[..., c.slices["b"]] == 0).all()
    p2 = prim([0.1, 0.2, 0.3], [0.5, 0.5], [0.1, 0.2], [1.0, 2.0, 3.0], [0.4, -2.0, 3.0])
    p3 = dict(p2, scale=p2["scale"] * 2, bending_k=p2["bending_k"] / 2)
    assert torch.allclose(c.encode_raw(p2)[..., c.slices["b"]], c.encode_raw(p3)[..., c.slices["b"]])
