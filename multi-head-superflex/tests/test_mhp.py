import sys
import json
"""Multi-hypothesis SuperFlex: correctness checks runnable on CPU.

Run from multi-head-superflex/:  .venv/bin/python -m pytest tests -q
"""
import math
import os

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from conftest import make_model, pseudo_gt_batch


def _seed(s=0):
    torch.manual_seed(s)
    np.random.seed(s)


# --------------------------------------------------------------------------- model

def test_k3_with_zero_hyp_emb_equals_k1(mh_cfg):
    """Folding K hypotheses into the batch must not change the per-sample
    computation: with hyp_emb = 0 every hypothesis equals the K=1 model."""
    _seed()
    m3 = make_model(mh_cfg, K=3).eval()
    m1 = make_model(mh_cfg, K=1).eval()
    m1.load_state_dict(m3.state_dict(), strict=False)
    with torch.no_grad():
        m3.hyp_emb.zero_()
        x = torch.randn(2, 512, 3) * 0.3
        out1, out3 = m1(x), m3(x)
    from superflex.utils.hypotheses import split_hypotheses
    s3 = split_hypotheses(out3, 3)
    for key in ('scale', 'shape', 'trans', 'rotate', 'exist', 'tapering'):
        for k in range(3):
            torch.testing.assert_close(s3[key][:, k], out1[key], atol=1e-5, rtol=1e-4)


def test_fold_order_is_sample_major(mh_cfg):
    """Row b*K + k must be (sample b, hypothesis k): running sample 1 alone has
    to reproduce rows K..2K-1 of the batched run, and its score_logits row."""
    _seed()
    m = make_model(mh_cfg, K=3).eval()
    x = torch.randn(2, 512, 3) * 0.3
    with torch.no_grad():
        full, solo = m(x), m(x[1:2])
    torch.testing.assert_close(full['scale'][3:6], solo['scale'], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(full['score_logits'][1:2], solo['score_logits'], atol=1e-5, rtol=1e-4)


def test_hypotheses_distinct_at_init(mh_cfg):
    _seed()
    m = make_model(mh_cfg, K=3).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 512, 3) * 0.3)
    s = out['trans'].view(2, 3, 16, 3)
    assert (s[:, 0] - s[:, 1]).abs().max() > 1e-4


def test_k1_has_no_mhp_params(mh_cfg):
    m = make_model(mh_cfg, K=1)
    assert not hasattr(m, 'hyp_emb') and not hasattr(m, 'score_head')
    out = m.eval()(torch.randn(1, 256, 3) * 0.3)
    assert 'score_logits' not in out


def test_select_hypothesis(mh_cfg):
    from superflex.utils.hypotheses import select_hypothesis, top_hypothesis
    _seed()
    m = make_model(mh_cfg, K=3).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 256, 3) * 0.3)
    sel = select_hypothesis(out, torch.tensor([2, 0]), 3)
    torch.testing.assert_close(sel['scale'][0], out['scale'][2])
    torch.testing.assert_close(sel['scale'][1], out['scale'][3])
    assert sel['assign_matrix'].shape[0] == 2 and 'score_logits' not in sel
    top = top_hypothesis(out, 3)
    best = out['score_logits'].argmax(1)
    torch.testing.assert_close(top['trans'][1], out['trans'][3 + best[1]])


# --------------------------------------------------------------------------- loss

def _inner_cfg(mh_cfg):
    return OmegaConf.create(OmegaConf.to_container(mh_cfg.loss, resolve=True))


def test_per_sample_reduction_matches_mean(mh_cfg):
    from superflex.loss.loss import LossGeometric
    _seed()
    m = make_model(mh_cfg, K=1).eval()
    batch = pseudo_gt_batch(B=2)
    loss_fn = LossGeometric(_inner_cfg(mh_cfg))
    with torch.no_grad():
        out = m(batch['points'])
        _seed(1); l_mean, _ = loss_fn(batch, out)
        _seed(1); l_ps, _ = loss_fn(batch, out, reduction='none')
    assert l_ps.shape == (2,)
    torch.testing.assert_close(l_ps.mean(), l_mean, atol=1e-5, rtol=1e-4)


def test_gt_replication_aligns_with_hypotheses(mh_cfg):
    """With identical hypotheses, the (B,K) per-hypothesis losses must be
    constant along K but differ across samples. A misaligned repeat (tile vs
    repeat_interleave) would mix samples and break both properties."""
    from superflex.loss.loss import LossMultiHypothesis
    _seed()
    m = make_model(mh_cfg, K=3).eval()
    with torch.no_grad():
        m.hyp_emb.zero_()
    batch = pseudo_gt_batch(B=2)
    mh = LossMultiHypothesis(_inner_cfg(mh_cfg))
    with torch.no_grad():
        out = m(batch['points'])
        per, _ = mh.inner(mh._replicate_batch(batch), out, reduction='none')
    per = per.view(2, 3)
    # Not exactly constant: the upstream surface sampler draws from one PRNG
    # sequentially across batch rows, so each copy gets different surface
    # samples (~0.3% noise). Misalignment would give ~2x differences here.
    rel_spread = (per - per[:, :1]).abs() / per[:, :1].abs()
    assert rel_spread.max() < 0.01, per
    assert (per[0, 0] - per[1, 0]).abs() > 0.1 * per.abs().max(), per


def test_mhp_loss_backward(mh_cfg):
    from superflex.loss.loss import Loss
    _seed()
    m = make_model(mh_cfg, K=3).train()
    batch = pseudo_gt_batch(B=2)
    loss, ld = Loss(mh_cfg.loss)(batch, m(batch['points']))
    assert torch.isfinite(loss)
    loss.backward()
    assert m.hyp_emb.grad.abs().sum() > 0
    assert m.score_head.weight.grad.abs().sum() > 0
    for k in ('mh_main', 'mh_score_ce', 'mh_obs_cons', 'mh_win_0', 'iou'):
        assert k in ld and np.isfinite(ld[k]), k
    assert abs(sum(ld[f'mh_win_{k}'] for k in range(3)) - 1) < 1e-6


def test_obs_consistency_finite_when_nothing_exists(mh_cfg):
    """If every primitive of a hypothesis is predicted absent, the observed-
    consistency term must stay a sane distance, not the 1e3 masking constant."""
    from superflex.loss.loss import LossMultiHypothesis
    _seed()
    m = make_model(mh_cfg, K=3).eval()
    batch = pseudo_gt_batch(B=1)
    mh = LossMultiHypothesis(_inner_cfg(mh_cfg))
    with torch.no_grad():
        out = m(batch['points'])
    out['exist'] = torch.full_like(out['exist'], 0.01)
    obs = mh._observed_consistency(mh._replicate_batch(batch), out)
    assert obs.shape == (3,) and (obs < 10).all(), obs


# --------------------------------------------------------------------------- trainer

def test_trainer_evaluate_k3(mh_cfg):
    from superflex.loss.loss import Loss
    from trainer import Trainer
    _seed()
    m = make_model(mh_cfg, K=3)
    loader = [pseudo_gt_batch(B=2, seed=s) for s in range(2)]
    tcfg = OmegaConf.create({'num_epochs': 1, 'save_path': None})
    tr = Trainer(m, None, None, {'val': loader}, Loss(mh_cfg.loss), tcfg)
    metrics = tr.evaluate(0)
    for k in ('iou', 'iou_top1', 'iou_oracle', 'iou_mean', 'mh_main', 'iou_obs_select', 'obs_select_acc'):
        assert k in metrics and np.isfinite(metrics[k]), k
    assert metrics['iou_oracle'] >= metrics['iou_top1'] - 1e-6
    assert metrics['iou_oracle'] >= metrics['iou_obs_select'] - 1e-6
    assert metrics['iou_oracle'] >= metrics['iou_mean'] - 1e-6


@pytest.mark.slow
def test_tiny_overfit(mh_cfg):
    """A few optimiser steps on one fixed batch must reduce the WTA loss."""
    from superflex.loss.loss import Loss
    _seed()
    m = make_model(mh_cfg, K=3).train()
    batch = pseudo_gt_batch(B=2, n_points=1024)
    loss_fn = Loss(mh_cfg.loss)
    opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    hist = []
    for _ in range(25):
        loss, ld = loss_fn(batch, m(batch['points']))
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(ld['mh_main'])
    assert np.mean(hist[-5:]) < np.mean(hist[:5]), hist


# --------------------------------------------------------------------------- data

@pytest.mark.skipif(not os.path.exists('data/output_npz/exp3/iou_tb/train.npz'),
                    reason='run scripts/link_pseudo_gt.sh first')
def test_pseudo_gt_loads_and_filters(mh_cfg):
    """Alex's npz/csv must load through the real dataloader code path, and the
    IoU >= 0.8 filter must keep the counts his README reports."""
    from superflex.data.dataloader import ObjectDataset
    train = ObjectDataset('train', mh_cfg.shapenet)
    val = ObjectDataset('val', mh_cfg.shapenet)
    assert len(val.gt_mapping) == 2276
    assert train.valid_models is not None
    import pandas as pd
    df = pd.read_csv('data/output_npz/exp3/iou_tb/train_metrics.csv')
    # 8435 rows kept in the original chair+table split; the full split (28bbeff, + car) keeps more
    assert (df['iou'] >= 0.8).sum() >= 8435
    assert len(train.valid_models) == df.loc[df['iou'] >= 0.8, 'name'].nunique()
    i = train.gt_mapping[next(iter(train.valid_models))]
    assert train.gt_data['scale'][i].shape == (16, 3)
    assert train.gt_data['bending'][i].shape == (16, 6)


# --------------------------------------------------------------------------- PVCNN torch ops

def test_torch_pvcnn_ops_match_reference():
    """Pure-PyTorch voxelize/devoxelize vs a literal loop transcription of the
    CUDA kernels (src/voxelization/vox.cu, src/interpolate/trilinear_devox.cu)."""
    from superflex.functional.torch_ops import avg_voxelize, trilinear_devoxelize
    g = torch.Generator().manual_seed(0)
    B, C, N, R = 2, 3, 50, 4
    feats = torch.randn(B, C, N, generator=g, dtype=torch.float64)
    vc = torch.randint(0, R, (B, 3, N), generator=g)
    ref = torch.zeros(B, C, R, R, R, dtype=torch.float64)
    cnt = torch.zeros(B, R, R, R)
    for b in range(B):
        for n in range(N):
            x, y, z = vc[b, :, n].tolist()
            ref[b, :, x, y, z] += feats[b, :, n]
            cnt[b, x, y, z] += 1
    ref = ref / cnt.clamp(min=1).unsqueeze(1)
    torch.testing.assert_close(avg_voxelize(feats, vc, R), ref)

    grid = torch.randn(B, C, R, R, R, generator=g, dtype=torch.float64)
    pc = torch.rand(B, 3, N, generator=g, dtype=torch.float64) * (R - 1)
    pc[0, :, 0] = R - 1  # upper boundary
    ref = torch.zeros(B, C, N, dtype=torch.float64)
    for b in range(B):
        for n in range(N):
            c = pc[b, :, n]
            lo = c.floor().long()
            hi = (lo + 1).clamp(max=R - 1)
            d = c - lo
            for ix, wx in ((lo[0], 1 - d[0]), (hi[0], d[0])):
                for iy, wy in ((lo[1], 1 - d[1]), (hi[1], d[1])):
                    for iz, wz in ((lo[2], 1 - d[2]), (hi[2], d[2])):
                        ref[b, :, n] += grid[b, :, ix, iy, iz] * wx * wy * wz
    torch.testing.assert_close(trilinear_devoxelize(grid, pc, R), ref)

    f = feats.clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda t: avg_voxelize(t, vc, R), (f,))
    gr = grid.clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda t: trilinear_devoxelize(t, pc, R), (gr,))


def test_backend_env_selects_torch():
    import superflex.functional as F
    assert F.BACKEND == 'torch'


def test_iou_subsample_keeps_pairs_and_shrinks():
    from superflex.loss.loss import subsample_iou_points
    B, M = 3, 1000
    pts = torch.randn(B, M, 3)
    occ = pts[..., 0] > 0  # occupancy is a function of the point, so pairing is checkable
    b = subsample_iou_points({'points_iou': pts, 'occupancies': occ, 'x': 1}, 100)
    assert b['points_iou'].shape == (B, 100, 3) and b['occupancies'].shape == (B, 100)
    assert torch.equal(b['occupancies'], b['points_iou'][..., 0] > 0)
    assert b['x'] == 1
    assert subsample_iou_points({'points_iou': pts, 'occupancies': occ}, None)['points_iou'] is pts


def test_mhp_loss_with_large_points_iou(mh_cfg):
    """100k IoU points (as the real dataloader gives) must be subsampled before
    the B*K replication; loss still finite and all hypotheses see the same points."""
    from superflex.loss.loss import Loss
    assert mh_cfg.loss.n_samples_iou == 4096
    _seed()
    m = make_model(mh_cfg, K=3).train()
    batch = pseudo_gt_batch(B=2, n_iou=20000)
    loss, ld = Loss(mh_cfg.loss)(batch, m(batch['points']))
    assert torch.isfinite(loss)
    loss.backward()


def test_chamfer_rewrite_matches_dense():
    """Memory-light masked chamfer must equal the original dense broadcast
    version in value and gradient."""
    from superflex.loss.loss import LossGeometric
    from omegaconf import OmegaConf
    g = torch.Generator().manual_seed(0)
    B, P, N = 2, 4, 64
    pred = torch.randn(B, P, N, 3, generator=g, dtype=torch.float64, requires_grad=True)
    gt = torch.randn(B, P, N, 3, generator=g, dtype=torch.float64, requires_grad=True)
    mask = (torch.rand(B, P, 1, generator=g) > 0.3).double()

    def dense(pred, gt):
        d = torch.norm(pred.unsqueeze(3) - gt.unsqueeze(2), dim=-1)
        c = d.min(dim=3)[0].mean(dim=2) + d.min(dim=2)[0].mean(dim=2)
        m = mask.squeeze(-1)
        return (c * m).sum(dim=1) / (m.sum(dim=1) + 1e-6)

    L = LossGeometric(OmegaConf.create({'n_samples': 16}))
    new = L.geometric_error_cd(pred, gt, mask, per_sample=True)
    ref = dense(pred, gt)
    torch.testing.assert_close(new, ref)
    gn = torch.autograd.grad(new.sum(), (pred, gt))
    gr = torch.autograd.grad(ref.sum(), (pred, gt))
    for a, b in zip(gn, gr):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(L.geometric_error_cd(pred, gt, mask), dense(pred, gt).new_tensor(
        ((dense(pred, gt) * (mask.squeeze(-1).sum(1) + 1e-6)).sum() / (mask.sum() + 1e-6)).item()))


# --------------------------------------------------------------------------- cache

def _fake_shapenet(root, split, names, n=20000):
    cat = os.path.join(root, '03001627')
    os.makedirs(cat, exist_ok=True)
    g = np.random.default_rng(0)
    for m in names:
        d = os.path.join(cat, m)
        os.makedirs(d, exist_ok=True)
        pts = g.normal(size=(n, 3)).astype(np.float16) * 0.3
        np.savez(os.path.join(d, 'pointcloud.npz'), points=pts, normals=g.normal(size=(n, 3)).astype(np.float16))
        q = (g.random((n, 3)).astype(np.float16) - 0.5) * 1.1
        np.savez(os.path.join(d, 'points.npz'), points=q, occupancies=np.packbits(g.random(n) > 0.8))
    with open(os.path.join(cat, f'{split}.lst'), 'a') as f:
        f.write('\n'.join(names) + '\n')


@pytest.mark.skipif(not os.path.exists('data/output_npz/exp3/iou_tb/train.npz'),
                    reason='run scripts/link_pseudo_gt.sh first')
def test_cache_build_and_train_eval(mh_cfg, tmp_path):
    """Build train/val caches from fake ShapeNet files (real pseudo-GT ids), check
    determinism and view handling, then run a training epoch + eval from them."""
    import pandas as pd
    from superflex.data.cache import build_cache, CachedShapeNet
    from superflex.loss.loss import Loss
    from trainer import Trainer
    df = pd.read_csv('data/output_npz/exp3/iou_tb/train_metrics.csv')
    tr_names = list(df[(df['iou'] >= 0.8) & (df['category'].astype(str).str.zfill(8) == '03001627')]['name'][:4])
    va_names = list(pd.read_csv('data/output_npz/exp3/iou_tb/val_metrics.csv')['name'][:3])
    root = str(tmp_path / 'ShapeNet')
    _fake_shapenet(root, 'train', tr_names)
    _fake_shapenet(root, 'val', va_names)
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    cfg.shapenet.path = root
    cfg.shapenet.categories = ['03001627']

    tr = build_cache(cfg, 'train', str(tmp_path / 'tr.pt'), views=2, n_iou=512, workers=1)
    tr2 = build_cache(cfg, 'train', str(tmp_path / 'tr2.pt'), views=2, n_iou=512, workers=1)
    assert len(tr['model_id']) == 4 and set(tr['model_id']) == set(tr_names)
    for k in tr['data']:
        assert torch.equal(tr['data'][k], tr2['data'][k]), f'{k} not deterministic'
    d = tr['data']
    assert d['points'].shape == (4, 2, 4096, 3) and d['points'].dtype == torch.float16
    assert d['points_iou'].shape == (4, 2, 512, 3) and d['occupancies'].dtype == torch.bool
    assert d['gt_scale'].shape == (4, 2, 16, 3)
    assert not torch.equal(d['points'][:, 0], d['points'][:, 1]), 'views should differ (augmentation)'
    build_cache(cfg, 'val', str(tmp_path / 'va.pt'), views=1, n_iou=1024, variant='partial', workers=1)

    ds = CachedShapeNet(str(tmp_path / 'tr.pt'), categories=['03001627'])
    ds.set_epoch(1)
    torch.testing.assert_close(ds[0]['points'], d['points'][0, 1].float())
    ds.set_epoch(2)
    torch.testing.assert_close(ds[0]['points'], d['points'][0, 0].float())

    from torch.utils.data import DataLoader
    _seed()
    m = make_model(cfg, K=3)
    loaders = {'train': DataLoader(ds, batch_size=2), 'val': DataLoader(CachedShapeNet(str(tmp_path / 'va.pt')), batch_size=2)}
    tcfg = OmegaConf.create({'num_epochs': 1, 'save_path': str(tmp_path / 'ck'), 'save_every_n_epochs': 1, 'evaluate_every_n_epochs': 1})
    os.makedirs(tcfg.save_path)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    Trainer(m, opt, None, loaders, Loss(cfg.loss), tcfg).train()
    assert os.path.exists(os.path.join(tcfg.save_path, 'epoch_1.pt'))


@pytest.mark.skipif(not os.path.exists('data/output_npz/exp3/iou_tb/val.npz'),
                    reason='run scripts/link_pseudo_gt.sh first')
@pytest.mark.parametrize('K,score_hidden', [(1, 0), (3, 0), (3, 16)])
def test_eval_cached_script(mh_cfg, tmp_path, K, score_hidden, monkeypatch):
    import json, importlib.util, sys
    import pandas as pd
    from superflex.data.cache import build_cache
    va_names = list(pd.read_csv('data/output_npz/exp3/iou_tb/val_metrics.csv')['name'][:3])
    root = str(tmp_path / 'ShapeNet')
    _fake_shapenet(root, 'val', va_names)
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    cfg.shapenet.path = root
    cfg.shapenet.categories = ['03001627']
    cfg.superflex.decoder.score_hidden = score_hidden  # eval_cached must infer it from the ckpt
    build_cache(cfg, 'val', str(tmp_path / 'va.pt'), views=1, n_iou=1024, variant='partial', workers=1)
    _seed()
    torch.save({'model_state_dict': make_model(cfg, K=K).state_dict()}, tmp_path / 'ck.pt')
    spec = importlib.util.spec_from_file_location('eval_cached', 'scripts/eval_cached.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, 'argv', ['x', '--ckpt', str(tmp_path / 'ck.pt'), '--k', str(K),
                                      '--val', str(tmp_path / 'va.pt'), '--out', str(tmp_path / 'm.json')])
    mod.main()
    m = json.load(open(tmp_path / 'm.json'))
    assert m['n'] == 3 and 'iou' in m
    assert ('iou_oracle' in m) == (K > 1)


def test_hyp_emb_std_config(mh_cfg):
    c = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    c.superflex.decoder.hyp_emb_std = 1.0
    _seed()
    big = make_model(c, K=3).hyp_emb.std().item()
    _seed()
    small = make_model(mh_cfg, K=3).hyp_emb.std().item()
    assert 0.8 < big < 1.2 and small < 0.05


def test_wta_epsilon_annealing(mh_cfg):
    from superflex.loss.loss import Loss
    c = OmegaConf.create(OmegaConf.to_container(mh_cfg.loss, resolve=True))
    L = Loss(c).impl
    assert L.current_epsilon() == pytest.approx(0.05)  # default: constant
    c.wta_epsilon_start = 0.9  # clamped to (K-1)/K
    c.wta_anneal_frac = 0.5
    W = Loss(c)
    W.set_progress(0.0); assert W.impl.current_epsilon() == pytest.approx(2 / 3)
    W.set_progress(0.25); assert W.impl.current_epsilon() == pytest.approx((2 / 3 + 0.05) / 2)
    W.set_progress(0.5); assert W.impl.current_epsilon() == pytest.approx(0.05)
    W.set_progress(1.0); assert W.impl.current_epsilon() == pytest.approx(0.05)


def test_uniform_epsilon_trains_all_hypotheses(mh_cfg):
    """At epsilon=(K-1)/K every hypothesis gets equal weight, so all receive gradient."""
    from superflex.loss.loss import Loss
    c = OmegaConf.create(OmegaConf.to_container(mh_cfg.loss, resolve=True))
    c.wta_epsilon_start = 2 / 3
    L = Loss(c); L.set_progress(0.0)
    _seed()
    m = make_model(mh_cfg, K=3).train()
    batch = pseudo_gt_batch(B=2)
    loss, ld = L(batch, m(batch['points']))
    loss.backward()
    assert ld['mh_eps'] == pytest.approx(2 / 3)
    g = m.hyp_emb.grad.norm(dim=1)
    assert (g > 0.1 * g.max()).all(), g


def test_score_detach_blocks_trunk_gradient(mh_cfg):
    """With score_detach, the score logits give no gradient to the shared decoder."""
    import torch
    for detach in (False, True):
        mh_cfg.superflex.decoder.score_detach = detach
        mh_cfg.superflex.decoder.score_hidden = 32
        torch.manual_seed(0)
        m = make_model(mh_cfg, 3)
        out = m(torch.randn(2, 1024, 3))
        out['score_logits'].sum().backward()
        trunk = [p.grad for n, p in m.named_parameters()
                 if n.startswith('layers') and p.grad is not None and p.grad.abs().sum() > 0]
        head = [p.grad for n, p in m.named_parameters() if n.startswith('score_head') and p.grad is not None]
        assert head, 'score head must still train'
        assert bool(trunk) == (not detach)


@pytest.mark.skipif(not os.path.exists('data/output_npz/exp3/iou_tb/val.npz'),
                    reason='run scripts/link_pseudo_gt.sh first')
def test_score_selector_extract_and_fit(mh_cfg, tmp_path):
    import importlib.util
    import pandas as pd
    from superflex.data.cache import build_cache
    names = list(pd.read_csv('data/output_npz/exp3/iou_tb/val_metrics.csv')['name'][:4])
    root = str(tmp_path / 'ShapeNet')
    _fake_shapenet(root, 'val', names)
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    cfg.shapenet.path = root
    cfg.shapenet.categories = ['03001627']
    build_cache(cfg, 'val', str(tmp_path / 'va.pt'), views=2, n_iou=1024, variant='partial', workers=1)
    cfg.superflex.decoder.score_hidden = 16
    _seed()
    torch.save({'model_state_dict': make_model(cfg, K=3).state_dict()}, tmp_path / 'ck.pt')
    spec = importlib.util.spec_from_file_location('score_selector', 'scripts/score_selector.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.main(['extract', '--ckpt', str(tmp_path / 'ck.pt'), '--k', '3', '--data', str(tmp_path / 'va.pt'),
              '--batch-size', '3', '--out', str(tmp_path / 'f.pt')])
    f = torch.load(tmp_path / 'f.pt', weights_only=False)
    assert f['feat'].shape[:2] == (8, 3) and f['iou'].shape == (8, 3)
    assert torch.isfinite(f['feat'].float()).all()
    assert sorted(f['obj'].tolist()) == sorted(list(range(4)) * 2)  # same object id across views
    res = mod.main(['fit', '--train', str(tmp_path / 'f.pt'), '--val', str(tmp_path / 'f.pt'),
                    '--epochs', '3', '--holdout', '0.25', '--batch-size', '4', '--out', str(tmp_path / 's.pt')])
    r = res['f.pt']['new']
    assert r['iou_oracle'] >= r['iou_top1'] - 1e-6


def test_topcut_removes_top():
    import random
    from superflex.data.transform_occlusions import TopCut
    random.seed(0)
    pts = np.random.default_rng(0).uniform(-1, 1, (5000, 3)).astype(np.float32)
    nrm = np.zeros_like(pts)
    t = TopCut(p=1.0, axis=1, frac_range=(0.5, 0.5))(points=pts, normals=nrm)
    assert t['points'][:, 1].max() <= 0.0 + 1e-3  # cut at the middle of [-1, 1]
    assert 0.4 < len(t['points']) / len(pts) < 0.6
    assert t['normals'].shape == t['points'].shape


def test_uncertainty_metrics():
    from superflex.utils.uncertainty import auroc, spearman, sparsification, pairwise_disagreement, expected_calibration_error
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-9
    e = np.linspace(0, 1, 100)
    s = sparsification(e, e)  # perfect uncertainty == oracle
    assert abs(s['ause']) < 1e-9 and s['uncertainty'][-1] < s['uncertainty'][0]  # dropping uncertain objects lowers error
    occ = torch.zeros(1, 3, 10, dtype=torch.bool); occ[:, :, :5] = True
    assert pairwise_disagreement(occ).item() == 0
    occ[0, 2] = ~occ[0, 2]
    assert abs(pairwise_disagreement(occ).item() - 2 / 3) < 1e-6
    assert expected_calibration_error([1.0, 1.0], [1, 1]) == 0


@pytest.mark.skipif(not os.path.exists('data/output_npz/exp3/iou_tb/val.npz'),
                    reason='run scripts/link_pseudo_gt.sh first')
def test_topcut_cache_uncertainty_eval_and_render(mh_cfg, tmp_path):
    import importlib.util
    import pandas as pd
    from superflex.data.cache import build_cache
    names = list(pd.read_csv('data/output_npz/exp3/iou_tb/val_metrics.csv')['name'][:3])
    root = str(tmp_path / 'ShapeNet')
    _fake_shapenet(root, 'val', names)
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    cfg.shapenet.path = root
    cfg.shapenet.categories = ['03001627']
    build_cache(cfg, 'val', str(tmp_path / 'va.pt'), views=1, n_iou=1024, variant='topcut', workers=1)
    c = torch.load(tmp_path / 'va.pt', weights_only=False)
    assert c['variant'] == 'topcut'
    _seed()
    torch.save({'model_state_dict': make_model(cfg, K=3).state_dict()}, tmp_path / 'ck.pt')
    load = lambda n: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(
        importlib.util.spec_from_file_location(n, f'scripts/{n}.py'))
    res = load('uncertainty_eval').main(['--ckpt', str(tmp_path / 'ck.pt'), '--k', '3', '--val', str(tmp_path / 'va.pt'),
                                         '--n-point', '512', '--batch-size', '2', '--out', str(tmp_path / 'u.json'),
                                         '--save-arrays', str(tmp_path / 'u.npz')])
    r = res['va']
    assert r['n'] == 3 and r['iou_oracle'] >= r['iou_top1'] - 1e-6
    assert 0 <= r['object']['disagreement_mean'] <= 1
    ll = load('likelihood_eval').main(['--ckpt', str(tmp_path / 'ck.pt'), '--val', str(tmp_path / 'va.pt'),
                                       '--n-point', '256', '--batch-size', '2', '--out', str(tmp_path / 'll.json')])
    assert ll['k'] == 3 and ll['va']['n_objects'] == 1 and ll['va']['ll_joint_pp'] < 0
    load('plot_hypotheses').main(['--ckpt', str(tmp_path / 'ck.pt'), '--k', '3', '--val', str(tmp_path / 'va.pt'),
                                    '--top', '1', '--random', '1', '--n-query', '512', '--out', str(tmp_path / 'r')])
    pngs = [f for f in os.listdir(tmp_path / 'r') if f.endswith('.png')]
    assert len(pngs) == 2
    # the same eval in a fresh CPU-only process through scripts/cpu_run.py
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != 'SUPERFLEX_PVCNN'}
    subprocess.run([sys.executable, 'scripts/cpu_run.py', 'scripts/uncertainty_eval.py', '--ckpt', str(tmp_path / 'ck.pt'),
                    '--k', '3', '--val', str(tmp_path / 'va.pt'), '--n-point', '512', '--batch-size', '2',
                    '--out', str(tmp_path / 'u2.json')], check=True, env=env, capture_output=True)
    assert json.load(open(tmp_path / 'u2.json'))['va']['n'] == 3


def test_softmin_wta_weights(mh_cfg):
    from superflex.loss.loss import LossMultiHypothesis
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg.loss, resolve=True))
    cfg.wta_mode = 'softmin'; cfg.wta_temp_start = 1.0; cfg.wta_temp_end = 0.001; cfg.wta_anneal_frac = 0.5
    L = LossMultiHypothesis(cfg)
    L.set_progress(0.0); assert abs(L.current_temperature() - 1.0) < 1e-9
    L.set_progress(0.25); assert abs(L.current_temperature() - np.sqrt(1e-3)) < 1e-9  # geometric midpoint
    L.set_progress(0.9); assert abs(L.current_temperature() - 1e-3) < 1e-12
    _seed()
    m = make_model(mh_cfg, K=3)
    batch = pseudo_gt_batch(B=2)
    L.set_progress(0.0)
    _, d0 = L(batch, m(batch['points'].float()))
    L.set_progress(1.0)
    _, d1 = L(batch, m(batch['points'].float()))
    assert 1 / 3 - 1e-6 <= d0['mh_w_max'] < d1['mh_w_max'] <= 1 + 1e-6
    assert 'mh_temp' in d1 and 'mh_eps' not in d1


def test_mixed_cache(tmp_path):
    from superflex.data.cache import MixedCachedShapeNet, FORMAT_VERSION
    def fake(path, n, val):
        torch.save({'format_version': FORMAT_VERSION, 'split': 'train', 'variant': 'x', 'views': 2, 'n_iou': 4, 'seed': 0,
                    'model_id': [f'm{val}{i}' for i in range(n)], 'category': ['03001627'] * n,
                    'data': {'points': torch.full((n, 2, 3, 3), float(val)), 'points_iou': torch.zeros(n, 2, 4, 3),
                             'occupancies': torch.zeros(n, 2, 4, dtype=torch.bool)}}, path)
    fake(tmp_path / 'a.pt', 3, 1); fake(tmp_path / 'b.pt', 2, 2)
    ds = MixedCachedShapeNet([str(tmp_path / 'a.pt'), str(tmp_path / 'b.pt')])
    assert len(ds) == 5
    assert [ds[i]['model_id'] for i in range(5)] == ['m10', 'm11', 'm12', 'm20', 'm21']
    ds.set_epoch(1)
    assert all(p.epoch == 1 for p in ds.parts)


def test_unobserved_wta_select(mh_cfg):
    """wta_select=unobserved picks the winner by IoU on query points away from the input."""
    from superflex.loss.loss import LossMultiHypothesis
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg.loss, resolve=True))
    cfg.wta_select = 'unobserved'; cfg.wta_obs_radius = 0.05
    L = LossMultiHypothesis(cfg)
    _seed()
    m = make_model(mh_cfg, K=3)
    batch = pseudo_gt_batch(B=2)
    out = m(batch['points'].float())
    err = L._unobserved_error(batch, out, 3)
    assert err.shape == (2, 3) and (err >= 0).all() and (err <= 1).all()
    loss, d = L(batch, out)
    assert torch.isfinite(loss)
    assert 0 <= d['mh_unobs_err_win'] <= 1 and d['mh_unobs_err_spread'] >= 0
    loss.backward()
    # all query points observed -> every hypothesis has error 0 (empty unobserved region)
    b2 = dict(batch); b2['points_iou'] = batch['points'][:, :batch['points_iou'].shape[1]].clone()
    assert (L._unobserved_error(b2, out, 3) == 0).all()


def test_hyp_heads(mh_cfg, tmp_path):
    """Per-hypothesis heads: init from a K=1 checkpoint's shared head, separate outputs per k,
    gradients reach every head, and eval scripts infer the option from the checkpoint."""
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    _seed()
    base = make_model(cfg, K=1)
    cfg.superflex.decoder.hyp_heads = True
    m = make_model(cfg, K=3)
    m.load_state_dict(base.state_dict())
    for h in m.hyp_heads:
        for (n, p), (_, p0) in zip(h.named_parameters(), m.heads.named_parameters()):
            assert torch.equal(p, p0), n
    batch = pseudo_gt_batch(B=2)
    m.eval()  # no dropout: compare two forward passes
    out = m(batch['points'].float())
    assert out['scale'].shape[0] == 6 and out['score_logits'].shape == (2, 3)
    with torch.no_grad():
        m.hyp_heads[1].t_head.bias.add_(0.5)
    out2 = m(batch['points'].float())
    d = (out2['trans'] - out['trans']).abs().view(2, 3, -1).amax(-1)
    assert (d[:, 1] > 0.1).all() and (d[:, [0, 2]] < 1e-5).all()  # only hypothesis 1 moved
    from superflex.loss.loss import LossMultiHypothesis
    loss, _ = LossMultiHypothesis(OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True)))(batch, out2)
    loss.backward()
    assert all(h.scale_head.weight.grad is not None for h in m.hyp_heads)
    torch.save({'model_state_dict': m.state_dict()}, tmp_path / 'ck.pt')
    import importlib.util
    spec = importlib.util.spec_from_file_location('ue', 'scripts/uncertainty_eval.py')
    ue = importlib.util.module_from_spec(spec); spec.loader.exec_module(ue)
    m2 = ue.load_model(str(tmp_path / 'ck.pt'), 3, 'configs/multihypothesis/train.yaml', 'cpu')
    assert hasattr(m2, 'hyp_heads')


def test_score_params_and_soft_targets(mh_cfg, tmp_path):
    """score_params: the score head sees each hypothesis' own parameters (so different heads
    can get different scores); score_soft_temp: soft CE targets; eval scripts infer it."""
    from superflex.loss.loss import LossMultiHypothesis
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    cfg.superflex.decoder.hyp_heads = True
    cfg.superflex.decoder.score_params = True
    cfg.superflex.decoder.score_detach = True
    _seed()
    m = make_model(cfg, K=3).eval()
    batch = pseudo_gt_batch(B=2)
    out = m(batch['points'].float())
    assert out['score_logits'].shape == (2, 3)
    v = m.hypothesis_param_vector(out)
    assert v.shape[0] == 6 and v.shape[1] == m.score_param_proj[0].in_features
    lc = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    lc.score_soft_temp = 0.05; lc.wta_select = 'unobserved'
    m.train()
    out = m(batch['points'].float())
    loss, d = LossMultiHypothesis(lc)(batch, out)
    loss.backward()
    assert m.score_param_proj[0].weight.grad is not None and m.score_param_proj[0].weight.grad.abs().sum() > 0
    torch.save({'model_state_dict': m.state_dict()}, tmp_path / 'ck.pt')
    import importlib.util
    spec = importlib.util.spec_from_file_location('ue', 'scripts/uncertainty_eval.py')
    ue = importlib.util.module_from_spec(spec); spec.loader.exec_module(ue)
    assert hasattr(ue.load_model(str(tmp_path / 'ck.pt'), 3, 'configs/multihypothesis/train.yaml', 'cpu'), 'score_param_proj')


def test_decoder_dropout_config(mh_cfg):
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    cfg.superflex.decoder.dropout = 0.0
    m = make_model(cfg, K=3).train()
    x = pseudo_gt_batch(B=2)['points'].float()
    with torch.no_grad():
        a, b = m(x), m(x)
    assert torch.allclose(a['trans'], b['trans'])  # no dropout -> deterministic in train mode


@pytest.mark.skipif(not os.path.exists('data/output_npz/exp3/iou_tb/val.npz'),
                    reason='run scripts/link_pseudo_gt.sh first')
def test_case_gallery_export_and_demo(mh_cfg, tmp_path):
    """case_gallery buckets/renders/tables (also from saved arrays); export_mhp_model writes a
    reloadable model folder; mhp_demo runs it on a .ply and on a cached object."""
    import importlib.util
    import pandas as pd
    from superflex.data.cache import build_cache
    names = list(pd.read_csv('data/output_npz/exp3/iou_tb/val_metrics.csv')['name'][:6])
    root = str(tmp_path / 'ShapeNet')
    _fake_shapenet(root, 'val', names)
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg, resolve=True))
    cfg.shapenet.path = root
    cfg.shapenet.categories = ['03001627']
    build_cache(cfg, 'val', str(tmp_path / 'va.pt'), views=1, n_iou=1024, variant='topcut', workers=1)
    _seed()
    cfg.superflex.decoder.hyp_heads = True
    cfg.superflex.decoder.score_params = True
    torch.save({'model_state_dict': make_model(cfg, K=3).state_dict(), 'optimizer': {}}, tmp_path / 'ck.pt')
    OmegaConf.save(cfg, tmp_path / 'config.yaml')
    load = lambda n: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(
        importlib.util.spec_from_file_location(n, f'scripts/{n}.py'))
    gal = load('case_gallery')
    common = ['--ckpt', str(tmp_path / 'ck.pt'), '--k', '3', '--config', str(tmp_path / 'config.yaml'),
              '--val', str(tmp_path / 'va.pt'), '--per-bucket', '1', '--n-point', '256', '--n-query', '256',
              '--batch-size', '2', '--dpi', '40']
    res = gal.main(common + ['--out', str(tmp_path / 'g')])['va']
    picked = [m for v in res.values() for m in v]
    assert len(picked) == len(set(picked)) and 1 <= len(picked) <= 6
    d = tmp_path / 'g' / 'va'
    for f in ('cases.csv', 'README.md', 'index.json', 'sparsification.png', 'scatter_disagreement_vs_error.png'):
        assert (d / f).exists(), f
    assert len(list(d.glob('*/*.png'))) == len(picked)
    assert len(pd.read_csv(d / 'cases.csv')) == 6
    load('uncertainty_eval').main(['--ckpt', str(tmp_path / 'ck.pt'), '--k', '3', '--val', str(tmp_path / 'va.pt'),
                                   '--n-point', '256', '--batch-size', '2', '--save-arrays', str(tmp_path / 'u.npz')])
    assert gal.main(common + ['--arrays', str(tmp_path / 'u.npz'), '--no-render', '--out', str(tmp_path / 'g2')])['va']
    rt = load('uncertainty_eval').main(['--ckpt', str(tmp_path / 'ck.pt'), '--k', '3', '--config', str(tmp_path / 'config.yaml'),
                                        '--val', str(tmp_path / 'va.pt'), '--n-point', '256', '--batch-size', '3',
                                        '--tto', '--tto-steps', '3', '--probs', 'residual',
                                        '--save-arrays', str(tmp_path / 'ut.npz')])['va']
    cal = load('residual_temperature').main([str(tmp_path / 'ut.npz')])['va']
    assert cal['T'] > 0 and cal['n_test'] == 3 and 0 <= cal['residual']['top1_is_best'] <= 1
    t = rt['tto']
    assert rt['n'] == 6 and 0 <= t['top1_is_best_residual'] <= 1
    assert t['iou_residual_pick'] <= rt['iou_oracle'] + 1e-6 and t['iou_score_pick'] <= rt['iou_oracle'] + 1e-6
    assert abs(t['iou_residual_pick'] - rt['iou_top1']) < 1e-6  # --probs residual: top-1 = residual pick

    meta = load('export_mhp_model').main(['--ckpt', str(tmp_path / 'ck.pt'), '--config', str(tmp_path / 'config.yaml'),
                                          '--k', '3', '--out', str(tmp_path / 'm'), '--examples', str(tmp_path / 'va.pt'),
                                          '--example-ids', names[0][:8]])
    assert meta['examples'] == [f'va_{names[0][:8]}.ply'] and 'optimizer' not in torch.load(tmp_path / 'm' / 'ckpt.pt')
    demo = load('mhp_demo')
    s = demo.main(['--model', str(tmp_path / 'm'), '--input', str(tmp_path / 'm' / 'examples' / meta['examples'][0]),
                   '--resolution', '8', '--out', str(tmp_path / 'demo')])
    assert len(s['probabilities']) == 3 and abs(sum(s['probabilities']) - 1) < 1e-4 and 0 <= s['disagreement'] <= 1
    assert (tmp_path / 'demo' / 'hypotheses.png').exists() and (tmp_path / 'demo' / 'summary.json').exists()
    assert len(list((tmp_path / 'demo').glob('hypothesis_*.ply'))) == 3
    s2 = demo.main(['--model', str(tmp_path / 'm'), '--cache', str(tmp_path / 'va.pt'), '--id', names[0][:8],
                    '--no-png', '--resolution', '8', '--out', str(tmp_path / 'demo2')])
    np.testing.assert_allclose(s2['probabilities'], s['probabilities'], atol=1e-5)
    s3 = demo.main(['--model', str(tmp_path / 'm'), '--cache', str(tmp_path / 'va.pt'), '--id', names[0][:8],
                    '--no-png', '--resolution', '8', '--tto', '--tto-steps', '2', '--out', str(tmp_path / 'demo3')])
    assert len(s3['tto']['residual_after']) == 3 and 0 <= s3['disagreement'] <= 1
    torch.save({'model_state_dict': make_model(mh_cfg, K=3).state_dict()}, tmp_path / 'old.pt')  # pre-hyp_heads run
    torch.save({'model_state_dict': make_model(mh_cfg, K=1).state_dict()}, tmp_path / 'k1.pt')  # original SuperFlex
    files = load('compare_runs').main(['--runs', f'K1={tmp_path / "k1.pt"}', f'old={tmp_path / "old.pt"}',
                                       f'new={tmp_path / "ck.pt"}', f'new+TTO={tmp_path / "ck.pt"}@tto', '--tto-steps', '2',
                                       '--val', str(tmp_path / 'va.pt'), '--ids', names[0][:8], names[1][:8],
                                       '--n-query', '256', '--dpi', '40', '--out', str(tmp_path / 'cmp')])
    assert len(files) == 2 and all(os.path.exists(f) for f in files)
    r1 = load('uncertainty_eval').main(['--ckpt', str(tmp_path / 'k1.pt'), '--k', '1', '--val', str(tmp_path / 'va.pt'),
                                        '--n-point', '256', '--batch-size', '3', '--tto', '--tto-steps', '2'])['va']
    assert r1['iou_top1'] == r1['iou_oracle'] and 'object' not in r1 and 'iou_gain_mean' in r1['tto']


def test_disagreement_empty_region_is_agreement():
    """Hypotheses that predict nothing in a (masked) region agree there: disagreement 0, not 1."""
    from superflex.utils.uncertainty import pairwise_disagreement
    empty = torch.zeros(2, 3, 50, dtype=torch.bool)
    assert torch.equal(pairwise_disagreement(empty), torch.zeros(2))
    occ = torch.zeros(1, 3, 4, dtype=torch.bool)
    occ[0, 0, 0] = True  # only hypothesis 0 occupies anything: pairs (0,1),(0,2) IoU 0, pair (1,2) agrees
    torch.testing.assert_close(pairwise_disagreement(occ), torch.tensor([2 / 3]))
    assert torch.equal(pairwise_disagreement(occ[:, :1]), torch.zeros(1))  # K=1: nothing to disagree with


# --------------------------------------------------------------------------- test-time refinement

def _sphere_out(centres, radius=0.2, exist=None):
    """Synthetic out_dict: one spherical primitive per centre (R rows x N primitives)."""
    c = torch.as_tensor(centres, dtype=torch.float)  # (R, N, 3)
    R, N, _ = c.shape
    return {'scale': torch.full((R, N, 3), radius), 'shape': torch.ones(R, N, 2),
            'rotate': torch.eye(3).expand(R, N, 3, 3).clone(), 'trans': c.clone(),
            'exist': (torch.ones(R, N, 1) if exist is None else torch.as_tensor(exist, dtype=torch.float)),
            'tapering': torch.zeros(R, N, 2)}


def _sphere_points(centre, radius=0.2, n=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(n, 3, generator=g)
    return torch.as_tensor(centre, dtype=torch.float) + radius * d / d.norm(dim=1, keepdim=True)


def test_tto_zero_steps_is_identity():
    from superflex.tto import PartialRefiner
    out = _sphere_out([[[0.0, 0, 0], [0.5, 0, 0]]])
    out['shape'] = torch.tensor([[[0.4, 1.3], [1.0, 0.7]]])
    out['tapering'] = torch.tensor([[[0.2, -0.1], [0.0, 0.3]]])
    ref, info = PartialRefiner(steps=0)(out, _sphere_points([0, 0, 0])[None], K=1)
    for k in ('scale', 'shape', 'rotate', 'trans', 'tapering'):
        torch.testing.assert_close(ref[k], out[k], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(info['residual_after'], info['residual_before'])


def test_tto_fits_observed_and_keeps_unobserved():
    """Observed sphere is pulled onto the points; a far primitive with no points stays put."""
    from superflex.tto import PartialRefiner
    true_c = [0.0, 0.0, 0.0]
    out = _sphere_out([[[0.04, -0.02, 0.0], [0.0, 0.6, 0.0]]])
    x = _sphere_points(true_c)[None]
    ref, info = PartialRefiner(steps=150, lr=5e-3, w_prior=0.01)(out, x, K=1)
    assert info['residual_after'][0, 0] < 0.3 * info['residual_before'][0, 0]
    assert (ref['trans'][0, 0] - torch.tensor(true_c)).norm() < 0.015
    assert (ref['trans'][0, 1] - out['trans'][0, 1]).norm() < 1e-3      # unobserved primitive
    torch.testing.assert_close(ref['scale'][0, 1], out['scale'][0, 1], atol=1e-3, rtol=0)


def test_tto_rows_independent_and_hypothesis_layout():
    """Refining B*K rows together equals refining each row alone; points are shared per sample."""
    from superflex.tto import PartialRefiner
    cs = [[[0.03, 0, 0]], [[0.0, 0.05, 0]], [[-0.02, 0, 0.02]], [[0.0, 0, 0]]]  # B=2, K=2 rows
    out = _sphere_out(cs)
    pts = torch.stack([_sphere_points([0, 0, 0], seed=1), _sphere_points([0.01, 0, 0], seed=2)])
    rf = PartialRefiner(steps=20)
    ref, info = rf(out, pts, K=2)
    assert info['residual_after'].shape == (2, 2)
    for r in range(4):
        single = {k: v[r:r + 1] for k, v in out.items()}
        ref1, _ = rf(single, pts[r // 2:r // 2 + 1], K=1)
        torch.testing.assert_close(ref1['trans'], ref['trans'][r:r + 1], atol=1e-5, rtol=1e-5)


def test_tto_on_model_output(mh_cfg):
    from superflex.tto import PartialRefiner, residual_probs
    _seed()
    m = make_model(mh_cfg, K=3).eval()
    x = torch.rand(2, 4096, 3) - 0.5
    with torch.no_grad():
        out = m(x.cuda() if torch.cuda.is_available() else x)
    ref, info = PartialRefiner(steps=5)(out, x.to(out['scale'].device), K=3)
    assert ref['scale'].shape == out['scale'].shape and ref['score_logits'] is out['score_logits']
    assert torch.isfinite(info['residual_after']).all() and info['residual_after'].shape == (2, 3)
    p = residual_probs(info['residual_after'], 0.01)
    torch.testing.assert_close(p.sum(1), torch.ones(2))


def test_residual_temperature_recovers_informative_residuals():
    """If the lowest residual is usually the best hypothesis, the fitted probabilities beat chance
    and the score head (here uniform) on held-out objects."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('rt', 'scripts/residual_temperature.py')
    rt = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt)
    g = np.random.default_rng(0)
    iou_k = g.random((400, 3))
    resid = 0.02 * (1 - iou_k) + 0.004 * g.random((400, 3))
    r = rt.calibrate(resid, iou_k, np.full((400, 3), 1 / 3))
    assert r['residual']['top1_is_best'] > 0.6 and r['residual']['nll_best'] < r['score']['nll_best']


# --------------------------------------------------------------------------- likelihood (NP view)

def test_mixture_score_loss_gradient_is_pi_minus_r():
    """CE(r, pi) with r = posterior responsibilities must have logit gradient pi - r, which is
    exactly the gradient of the tempered mixture NLL -log sum_k pi_k exp(ell_k / T)."""
    from superflex.utils.likelihood import mixture_score_loss, mixture_loglik
    _seed()
    logits = torch.randn(5, 3, requires_grad=True)
    ell = torch.randn(5, 3) * 0.05
    loss, r, _ = mixture_score_loss(logits, ell, temp=0.02)
    loss.backward()
    g1 = logits.grad.clone()
    pi = torch.softmax(logits.detach(), 1)
    torch.testing.assert_close(g1, (pi - r) / 5)
    logits.grad = None
    nll = -mixture_loglik(ell / 0.02, torch.log_softmax(logits, 1)).mean()
    nll.backward()
    torch.testing.assert_close(logits.grad, g1)
    assert torch.allclose(r.sum(1), torch.ones(5))
    # without the prior, r is the E9-style soft target softmax(ell / T)
    _, r0, _ = mixture_score_loss(logits, ell, temp=0.02, use_prior=False)
    torch.testing.assert_close(r0, torch.softmax(ell / 0.02, 1))


def test_soft_occupancy_loglik():
    from superflex.utils.likelihood import soft_occupancy_loglik
    s = torch.tensor([-1.0, 1.0, float('inf'), 0.0])
    gt = torch.tensor([True, False, False, True])
    ll = soft_occupancy_loglik(s, gt, tau=0.01, floor=0.01)
    assert torch.isfinite(ll).all()
    torch.testing.assert_close(ll[:3], torch.full((3,), math.log(0.99)), atol=1e-6, rtol=0)
    torch.testing.assert_close(ll[3], torch.tensor(math.log(0.5)))


def test_mixture_wta_mode_trains_score_and_geometry(mh_cfg):
    from superflex.loss.loss import LossMultiHypothesis
    cfg = OmegaConf.create(OmegaConf.to_container(mh_cfg.loss, resolve=True))
    cfg.wta_mode = 'mixture'; cfg.wta_select = 'unobserved'
    cfg.wta_epsilon_start = 0.667; cfg.wta_epsilon = 0.05
    L = LossMultiHypothesis(cfg)
    _seed()
    m = make_model(mh_cfg, K=3).train()
    batch = pseudo_gt_batch(B=2)
    out = m(batch['points'].float())
    ell = L._mean_loglik(batch, out, 3)
    assert ell.shape == (2, 3) and (ell <= 0).all()
    L.set_progress(0.0)
    loss, d = L(batch, out)
    loss.backward()
    assert torch.isfinite(loss)
    assert m.score_head.weight.grad.abs().sum() > 0 and m.hyp_emb.grad.abs().sum() > 0
    for k in ('mh_mix_nll', 'mh_resp_entropy', 'mh_resp_max', 'mh_ll_spread'):
        assert k in d and np.isfinite(d[k]), k
    assert 0 <= d['mh_resp_entropy'] <= 1 + 1e-6
    assert abs(sum(d[f'mh_win_{k}'] for k in range(3)) - 1) < 1e-6


def test_likelihood_eval_metrics(mh_cfg, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('le', 'scripts/likelihood_eval.py')
    le = importlib.util.module_from_spec(spec); spec.loader.exec_module(le)
    _seed()
    b = pseudo_gt_batch(B=4)
    ds = [{'points': b['points'][i], 'points_iou': b['points_iou'][i], 'occupancies': b['occupancies'][i],
           'model_id': f'obj{i}'} for i in range(4)]
    for K in (3, 1):
        m = make_model(mh_cfg, K=K).eval()
        d, names = le.collect(m, ds, 'cpu', batch_size=2, n_point=512)
        assert names == [f'obj{i}' for i in range(4)] and d['sdf'].shape == (4, K, 512)
        r = le.evaluate(d, taus=[0.01, 0.03], floors=[1e-3, 1e-2])
        assert r['ll_joint_pp'] <= r['ll_best_pp'] + 1e-6 and r['ll_joint_pp'] < 0
        assert r['tau'] in (0.01, 0.03) and r['n_objects'] == 2
        if K == 1:
            assert abs(r['score_gain_nats']) < 1e-5 and abs(r['ideal_gain_nats']) < 1e-5
    # uniform pi carries no information; pi one-hot on the best hypothesis gains the ideal amount
    m = make_model(mh_cfg, K=3).eval()
    d, _ = le.collect(m, ds, 'cpu', batch_size=2, n_point=512)
    d['probs'] = torch.full((4, 3), 1 / 3)
    r = le.summarise(d, 0.01, 1e-2)
    assert abs(r['score_gain_nats']) < 1e-5 and abs(r['log_score_best'] + math.log(3)) < 1e-5
    ell, n = le._ell(d, 0.01, 1e-2)
    d['probs'] = torch.nn.functional.one_hot(ell.argmax(1), 3).float() * (1 - 2e-6) + 1e-6
    r = le.summarise(d, 0.01, 1e-2)
    assert abs(r['score_gain_nats'] - r['ideal_gain_nats']) < 1e-3
    assert r['ideal_gain_nats'] <= math.log(3) + 1e-6
    # the best constant pi gains >= 0 on the set it was fitted on; a score head equal to it has no per-object gain
    cpi = le.fit_const_pi(ell)
    assert abs(cpi.sum() - 1) < 1e-5
    d['probs'] = cpi.expand(4, 3).clone()
    r = le.summarise(d, 0.01, 1e-2, cpi, cpi)
    assert r['const_gain_nats'] >= -1e-6 and abs(r['per_object_gain_nats']) < 1e-5
    r = le.evaluate(d, taus=[0.01], floors=[1e-2], dump=str(tmp_path / 'dump.pt'))
    assert 'per_object_gain_nats' in r['unobserved'] and torch.load(tmp_path / 'dump.pt')['ell'].shape == (2, 3)
