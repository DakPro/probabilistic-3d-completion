"""LatentSuperFlex (CVAE): correctness checks, CPU only.

Run from ben-latent-variable/:  ../multi-head-superflex/.venv/bin/python -m pytest tests -q
"""
import os

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from conftest import mhp_conftest, MHP_ROOT

pseudo_gt_batch = mhp_conftest.pseudo_gt_batch


def _seed(s=0):
    torch.manual_seed(s)
    np.random.seed(s)


def _model(cfg, **latent):
    from train_latent import _model_ctx
    from lvsf.model import LatentSuperFlex
    c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for k, v in latent.items():
        c.latent[k] = v
    return LatentSuperFlex(_model_ctx(c))


def _superflex(cfg):
    from superflex.superflex import SuperFlex
    c = OmegaConf.create(OmegaConf.to_container(cfg.superflex, resolve=True))
    c.decoder.n_hypotheses = 1
    return SuperFlex(c)


KEYS = ('scale', 'shape', 'rotate', 'trans', 'exist', 'tapering')


@pytest.mark.parametrize('cond', ['film', 'query', 'heads', 'film+query+heads'])
def test_zero_init_reproduces_superflex(cfg, cond):
    """Loaded from a K=1 SuperFlex state dict, the fresh latent model gives SuperFlex's output for any z."""
    _seed()
    base = _superflex(cfg).eval()
    m = _model(cfg, cond=cond).eval()
    m.load_state_dict(base.state_dict())
    x = pseudo_gt_batch(B=2)['points']
    with torch.no_grad():
        ref = base(x)
        for z in (torch.zeros(6, 16), torch.randn(6, 16) * 3):
            out = m(x, S=3, z=z)
            for k in KEYS:
                torch.testing.assert_close(out[k], ref[k].repeat_interleave(3, 0), msg=f'{cond}: {k}')


@pytest.mark.skipif(not os.path.exists(os.path.join(MHP_ROOT, 'checkpoints/robust/ckpt.pt')), reason='no robust ckpt')
def test_loads_robust_checkpoint(cfg):
    sd = torch.load(os.path.join(MHP_ROOT, 'checkpoints/robust/ckpt.pt'), map_location='cpu', weights_only=False)
    sd = sd.get('model_state_dict', sd)
    m = _model(cfg)
    m.load_state_dict(sd)  # strict: only latent modules may be missing
    torch.testing.assert_close(m.state_dict()['init_queries'], sd['init_queries'])


def test_sample_folding_and_outputs(cfg):
    """S samples are rows b*S+s; same z within an object gives the same output; prior samples differ."""
    _seed()
    m = _model(cfg).eval()
    for f in m.film:  # make z matter
        torch.nn.init.normal_(f[-1].weight, std=0.5)
    x = pseudo_gt_batch(B=2)['points']
    with torch.no_grad():
        out = m(x, S=4)
        assert out['scale'].shape[0] == 8 and out['score_logits'].shape == (2, 4)
        assert torch.all(out['score_logits'] == 0)
        assert out['lat_mu_p'].shape == (2, 16) and out['lat_z'].shape == (8, 16)
        assert not torch.allclose(out['trans'][0], out['trans'][1])  # different samples differ
        z = torch.randn(2, 16).repeat_interleave(4, 0)
        o2 = m(x, S=4, z=z)
        torch.testing.assert_close(o2['trans'][0], o2['trans'][3])
        assert not torch.allclose(o2['trans'][0], o2['trans'][4])  # object 0 vs object 1
        o_mean = m(x, use_mean=True)
        o_mean2 = m(x, use_mean=True)
        torch.testing.assert_close(o_mean['trans'], o_mean2['trans'])


def test_standard_prior(cfg):
    m = _model(cfg, prior='standard')
    assert not hasattr(m, 'prior_net')
    out = m(pseudo_gt_batch(B=2)['points'])
    assert torch.all(out['lat_mu_p'] == 0) and torch.all(out['lat_logvar_p'] == 0)


def test_kl_matches_torch():
    from lvsf.loss import kl_normal
    _seed()
    mq, lq, mp, lp = (torch.randn(4, 5) for _ in range(4))
    ref = torch.distributions.kl_divergence(torch.distributions.Normal(mq, (0.5 * lq).exp()),
                                            torch.distributions.Normal(mp, (0.5 * lp).exp()))
    torch.testing.assert_close(kl_normal(mq, lq, mp, lp), ref)


def test_free_bits_and_beta_anneal(cfg):
    from lvsf.loss import LatentLoss
    c = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    c.beta, c.beta_start, c.beta_anneal_frac, c.free_bits = 1.0, 0.0, 0.5, 0.5
    L = LatentLoss(c)
    L.set_progress(0.0); assert L.current_beta() == 0.0
    L.set_progress(0.25); assert abs(L.current_beta() - 0.5) < 1e-9
    L.set_progress(0.9); assert L.current_beta() == 1.0


def test_loss_backward_reaches_latent_modules(cfg):
    """The joint CVAE loss trains every latent module (under prior_fit the KL trains only the prior;
    see test_prior_fit_kl_trains_only_the_prior)."""
    from lvsf.loss import LatentLoss
    from lvsf.model import full_shape_points
    _seed()
    m = _model(cfg, cond='film+query+heads').train()
    batch = pseudo_gt_batch(B=2)
    c = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    c.kl_mode = 'joint'
    L = LatentLoss(c)
    L.set_progress(1.0)
    out = m(batch['points'], full=full_shape_points(batch, 128))
    loss, d = L(batch, out, m(batch['points']))
    loss.backward()
    assert np.isfinite(d['all']) and d['kl'] >= 0 and 'rec_iou' in d
    for name in ('film.0.2.weight', 'z_query.2.weight', 'z_heads.2.weight', 'prior_net.2.weight',
                 'posterior_net.2.weight', 'full_encoder.mlp.0.weight'):
        g = dict(m.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name


def test_full_shape_points_uses_inside_points():
    from lvsf.model import full_shape_points
    batch = pseudo_gt_batch(B=2, n_iou=2048)
    fp = full_shape_points(batch, n=64, generator=torch.Generator().manual_seed(0))
    assert fp.shape == (2, 64, 3)
    inside = batch['points_iou'][0][batch['occupancies'][0]]
    assert (torch.cdist(fp[0], inside).min(1).values < 1e-3).all()  # cdist float error ~1e-4


def test_full_shape_information_reaches_the_decoder(cfg):
    """The posterior path is live: with the reconstruction loss ALONE (beta = 0), after one step
    (which moves the zero-initialised FiLM output layers off zero) the posterior encoder gets a
    gradient from reconstruction, and two different complete shapes behind the SAME partial
    input give different codes and different decoded assemblies."""
    from lvsf.loss import LatentLoss
    from lvsf.model import full_shape_points
    _seed()
    b = pseudo_gt_batch(B=2, n_points=512, n_iou=1024)
    batch = dict(b)
    batch['points'] = b['points'][:1].repeat(2, 1, 1)  # the same partial input for both shapes
    full = full_shape_points(batch, 128, generator=torch.Generator().manual_seed(0))
    c = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    c.beta, c.beta_start, c.free_bits, c.n_samples_iou = 0.0, 0.0, 0.0, 256
    L = LatentLoss(c)
    m = _model(cfg).train()
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    for step in range(2):
        out = m(batch['points'], full=full, use_mean=True)
        loss, _ = L(batch, out)
        opt.zero_grad(); loss.backward()
        g = m.posterior_net[-1].weight.grad
        if step == 0:
            assert g is None or g.abs().sum() == 0  # FiLM output layers are still exactly zero
        else:
            assert g is not None and g.abs().sum() > 0, 'reconstruction gradient does not reach the posterior'
        opt.step()
    with torch.no_grad():
        out = m(batch['points'], full=full, use_mean=True)
    assert (out['lat_mu_q'][0] - out['lat_mu_q'][1]).abs().max() > 0
    assert (out['trans'][0] - out['trans'][1]).abs().max() > 0


def test_posterior_starts_nearly_deterministic(cfg):
    """sigma_q ~ 0.14 at init, so early codes carry the full-shape signal rather than noise."""
    from lvsf.model import full_shape_points
    m = _model(cfg)
    b = pseudo_gt_batch(B=2)
    with torch.no_grad():
        out = m(b['points'], full=full_shape_points(b, 64))
    sd = (0.5 * out['lat_logvar_q']).exp()
    assert 0.05 < sd.mean() < 0.4, sd.mean()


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


@pytest.mark.skipif(not os.path.exists(os.path.join(MHP_ROOT, 'data/output_npz/exp3/iou_tb/train_metrics.csv')),
                    reason='pseudo-GT not linked (multi-head-superflex/scripts/link_pseudo_gt.sh)')
def test_train_and_evaluate_end_to_end(cfg, tmp_path, monkeypatch):
    """Tiny caches -> train_latent (1 epoch, checkpoint + config) -> evaluate (metrics, TTO, render)."""
    import pandas as pd
    from superflex.data.cache import build_cache
    import train_latent
    import evaluate
    monkeypatch.chdir(MHP_ROOT)
    gt = os.path.join(MHP_ROOT, 'data/output_npz/exp3/iou_tb')
    df = pd.read_csv(os.path.join(gt, 'train_metrics.csv'))
    tr = list(df[(df['iou'] >= 0.8) & (df['category'].astype(str).str.zfill(8) == '03001627')]['name'][:4])
    va = list(pd.read_csv(os.path.join(gt, 'val_metrics.csv'))['name'][:3])
    root = str(tmp_path / 'ShapeNet')
    _fake_shapenet(root, 'train', tr)
    _fake_shapenet(root, 'val', va)
    c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    c.shapenet.path = root
    build_cache(c, 'train', str(tmp_path / 'tr.pt'), views=2, n_iou=512, workers=1)
    build_cache(c, 'val', str(tmp_path / 'va.pt'), views=1, n_iou=1024, variant='topcut', workers=1)
    _seed()
    train_latent.main(['--config', os.path.join(os.path.dirname(MHP_ROOT), 'ben-latent-variable', 'configs', 'latent.yaml'),
                       'checkpoints.resume_from=null', f'cache.train=[{tmp_path / "tr.pt"},{tmp_path / "tr.pt"}]',
                       f'cache.val={tmp_path / "va.pt"}', 'trainer.num_epochs=1', 'trainer.batch_size=2',
                       f'trainer.save_path={tmp_path / "ck"}', 'run_name=t', 'latent.n_full_points=64',
                       'loss.w_prior_sample=0.5', 'loss.n_samples_iou=256', 'optimizer.latent_lr_mult=10'])
    ck = tmp_path / 'ck' / 't' / 'epoch_1.pt'
    assert ck.exists() and (tmp_path / 'ck' / 't' / 'config.yaml').exists()
    r = evaluate.main(['--ckpt', str(ck), '--val', str(tmp_path / 'va.pt'), '--samples', '3', '--batch-size', '2',
                       '--n-point', '128', '--tto', '--tto-steps', '2', '--out', str(tmp_path / 'r.json'),
                       '--save-arrays', str(tmp_path / 'r.npz'), '--render', va[0][:8], '--render-out', str(tmp_path / 'png')])
    v = r['va']
    assert v['n'] == 3 and 0 <= v['iou_top1'] <= v['iou_oracle'] <= 1 and 'tto' in v
    assert set(v['latent']) == {'iou_prior_mean', 'iou_posterior', 'iou_posterior_shuffled', 'z_effect_trans', 'prior_std', 'mu_q_spread', 'kl'} and v['latent']['kl'] >= 0
    assert (tmp_path / 'r.json').exists() and (tmp_path / 'r.npz').exists()
    assert (tmp_path / 'png' / f'lv_{va[0][:8]}.png').exists()
    # fixed seed: the same prior samples on a second run
    r2 = evaluate.main(['--ckpt', str(ck), '--val', str(tmp_path / 'va.pt'), '--samples', '3', '--batch-size', '2',
                        '--n-point', '128'])
    r3 = evaluate.main(['--ckpt', str(ck), '--val', str(tmp_path / 'va.pt'), '--samples', '3', '--batch-size', '2',
                        '--n-point', '128'])
    assert r2['va']['iou_oracle'] == r3['va']['iou_oracle']
    # many samples per object, rendered with fewer
    r10 = evaluate.main(['--ckpt', str(ck), '--val', str(tmp_path / 'va.pt'), '--samples', '10', '--batch-size', '2',
                         '--n-point', '128', '--temperature', '2', '--mean-first', '--render', va[0][:8], '--render-samples', '3',
                         '--render-out', str(tmp_path / 'png10')])
    assert r10['samples'] == 10 and r10['temperature'] == 2.0 and r10['va']['iou_oracle'] >= r10['va']['iou_top1']
    assert (tmp_path / 'png10' / f'lv_{va[0][:8]}.png').exists()
    # occupancy heat map over many samples
    import occupancy_heatmap
    hm = occupancy_heatmap.main(['--ckpt', str(ck), '--val', str(tmp_path / 'va.pt'), '--ids', va[0][:8], '--samples', '12',
                                 '--chunk', '4', '--grid', '12', '--temperature', '3', '--out', str(tmp_path / 'hm')])
    o = next(iter(hm['objects'].values()))
    assert o['samples'] == 12 and 0 <= o['iou_samples_min'] <= o['iou_samples_max'] <= 1
    assert (tmp_path / 'hm' / f'heatmap_{va[0][:8]}.png').exists() and (tmp_path / 'hm' / 'heatmap_summary.json').exists()
    z = np.load(tmp_path / 'hm' / f'{va[0][:8]}.npz')
    assert z['f'].shape == (12 ** 3,) and z['f'].min() >= 0 and z['f'].max() <= 1


def test_param_posterior(cfg):
    """latent.posterior_input=params: the posterior reads the pseudo-GT parameter set; trains and
    gives different codes for different shapes behind the same partial input."""
    from lvsf.loss import LatentLoss
    from lvsf.model import gt_param_set, GT_PARAM_DIM
    _seed()
    m = _model(cfg, posterior_input='params').train()
    b = pseudo_gt_batch(B=2)
    assert gt_param_set(b).shape == (2, 16, GT_PARAM_DIM)
    batch = dict(b)
    batch['points'] = b['points'][:1].repeat(2, 1, 1)
    out = m(batch['points'], full=m.posterior_features(batch))
    assert (out['lat_mu_q'][0] - out['lat_mu_q'][1]).abs().max() > 0
    c = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    c.kl_mode = 'joint'  # at initialisation only the joint KL reaches the posterior (FiLM is zero-init)
    loss, d = LatentLoss(c)(batch, out)
    loss.backward()
    assert m.full_encoder.mlp[0].weight.grad.abs().sum() > 0 and np.isfinite(d['all'])


def test_latent_lr_multiplier(cfg):
    """The latent modules get latent_lr_mult x lr, also under the OneCycle schedule."""
    import train_latent
    from lvsf.model import LatentSuperFlex
    c = train_latent.load_config(os.path.join(os.path.dirname(MHP_ROOT), 'ben-latent-variable', 'configs', 'latent.yaml'),
                                 ['optimizer.latent_lr_mult=10', 'trainer.num_epochs=2'])
    model = LatentSuperFlex(train_latent._model_ctx(c))
    names = set(model.latent_parameter_names())
    assert names and all(n.startswith(LatentSuperFlex.LATENT_PREFIXES) for n in names)
    assert not any(n.startswith(('point_encoder.', 'layers.', 'heads.')) for n in names)
    opt, sched = train_latent.build_optimizer(c, model, steps_per_epoch=10)
    assert sum(len(g['params']) for g in opt.param_groups) == len(list(model.parameters()))
    assert len(opt.param_groups[1]['params']) == len(names)
    for _ in range(10):  # to the OneCycle peak region
        opt.step(); sched.step()
    lr0, lr1 = (g['lr'] for g in opt.param_groups)
    assert abs(lr1 / lr0 - 10) < 1e-6, (lr0, lr1)


def test_prior_fit_kl_trains_only_the_prior(cfg):
    """kl_mode=prior_fit: the KL term sends gradient to the prior only, never to the posterior."""
    from lvsf.loss import LatentLoss
    from lvsf.model import full_shape_points
    _seed()
    m = _model(cfg, cond='film').train()
    batch = pseudo_gt_batch(B=2)
    out = m(batch['points'], full=full_shape_points(batch, 128))
    c = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    c.kl_mode, c.beta, c.beta_anneal_frac = 'prior_fit', 1.0, 0.0
    L = LatentLoss(c)
    # compare the full loss gradient with the recon-only gradient on the posterior: identical
    params = dict(m.named_parameters())
    torch.manual_seed(1)  # same IoU-point subsample in both losses
    loss, d = L(batch, out)
    gq = torch.autograd.grad(loss, [params['posterior_net.2.weight'], params['prior_net.2.weight']], retain_graph=True, allow_unused=True)
    c.beta = 0.0
    torch.manual_seed(1)
    loss0, _ = LatentLoss(c)(batch, out)
    gq0 = torch.autograd.grad(loss0, [params['posterior_net.2.weight'], params['prior_net.2.weight']], allow_unused=True)
    torch.testing.assert_close(gq[0], gq0[0])           # posterior: KL adds nothing
    assert gq[1] is not None and gq[1].abs().sum() > 0  # prior: KL trains it
    assert gq0[1] is None or gq0[1].abs().sum() == 0
    assert d['kl'] >= 0


def test_prior_stopgrad_keeps_kl_out_of_the_encoder(cfg):
    """latent.prior_stopgrad: the KL trains the prior net but sends nothing to the point encoder."""
    from lvsf.loss import kl_normal
    from lvsf.model import full_shape_points
    for stop in (False, True):
        _seed()
        m = _model(cfg, cond='film', prior_stopgrad=stop).train()
        nn_init = torch.nn.init
        nn_init.normal_(m.prior_net[-1].weight, std=0.1)  # non-zero so the prior depends on c
        batch = pseudo_gt_batch(B=2)
        out = m(batch['points'], full=full_shape_points(batch, 128))
        kl = kl_normal(out['lat_mu_q'].detach(), out['lat_logvar_q'].detach(), out['lat_mu_p'], out['lat_logvar_p']).sum()
        enc = [p for n, p in m.named_parameters() if n.startswith('point_encoder.')]
        g = torch.autograd.grad(kl, enc + [m.prior_net[-1].weight], allow_unused=True)
        enc_g = sum(0 if x is None else x.abs().sum().item() for x in g[:-1])
        assert g[-1].abs().sum() > 0
        assert (enc_g == 0) == stop, (stop, enc_g)


def test_sampling_temperature(cfg):
    """--temperature scales the prior spread: T=0 gives the prior mean for every sample."""
    import evaluate
    _seed()
    m = _model(cfg, cond='film').eval()
    torch.nn.init.normal_(m.film[0][-1].weight, std=0.1)
    x = pseudo_gt_batch(B=2)['points']
    with torch.no_grad():
        t0 = evaluate.PriorSampler(m, 3, temperature=0.0)(x)['lat_z']
        mean = m(x, use_mean=True)['lat_z'].repeat_interleave(3, 0)
        t1 = evaluate.PriorSampler(m, 3, temperature=1.0)(x)['lat_z']
        t2 = evaluate.PriorSampler(m, 3, temperature=2.0)(x)['lat_z']
    torch.testing.assert_close(t0, mean)
    torch.testing.assert_close(t2 - mean, 2 * (t1 - mean))


def test_sampler_fresh_noise_and_mean_first(cfg):
    """Each batch gets new noise (reproducible per sampler); mean_first puts the prior mean at hypothesis 0."""
    import evaluate
    _seed()
    m = _model(cfg, cond='film').eval()
    x = pseudo_gt_batch(B=2)['points']
    with torch.no_grad():
        s = evaluate.PriorSampler(m, 3, seed=0)
        a, b = s(x)['lat_z'], s(x)['lat_z']
        a2 = evaluate.PriorSampler(m, 3, seed=0)(x)['lat_z']
        mf = evaluate.PriorSampler(m, 3, seed=0, mean_first=True)(x)['lat_z'].view(2, 3, -1)
        mean = m(x, use_mean=True)['lat_z']
    assert not torch.allclose(a, b)             # second batch: fresh noise
    torch.testing.assert_close(a, a2)           # same seed: same run
    torch.testing.assert_close(mf[:, 0], mean)  # hypothesis 0 = prior mean
    assert not torch.allclose(mf[:, 1], mean)


def test_occupancy_frequency_counts_samples(cfg):
    """f is the fraction of samples covering each point: 0/1 for a fixed decoder, in (0,1) only if z matters."""
    import occupancy_heatmap
    _seed()
    m = _model(cfg).eval()
    x = pseudo_gt_batch(B=1)['points']
    pts = (torch.rand(500, 3) - 0.5) * 1.1
    f, occ_mean, S = occupancy_heatmap.occupancy_frequency(m, x, pts, samples=7, chunk=3, temperature=2.0)
    assert S == 9 and f.shape == (500,) and occ_mean.shape == (500,)
    # zero-initialised conditioning: every sample decodes to the prior mean's shape
    torch.testing.assert_close(f, occ_mean.float())
    grid, axes = occupancy_heatmap.make_grid(pts, 5)
    assert grid.shape == (125, 3) and len(axes) == 3
    assert (grid.min(0).values <= pts.min(0).values).all() and (grid.max(0).values >= pts.max(0).values).all()


def test_heatmap_projections_are_y_up():
    """Both 2-D views put height (y) on the image rows, so a vertical post stays vertical."""
    import occupancy_heatmap
    F3 = np.zeros((4, 5, 6))  # (x, y, z)
    F3[1, :, 2] = 1  # a post along y at x=1, z=2
    axes = [np.arange(4), np.arange(5), np.arange(6)]
    (side, hs, _), (front, hf, _) = occupancy_heatmap.projections(F3, axes)
    assert side.shape == (5, 6) and (side[:, 2] == 1).all() and side.sum() == 5 and len(hs) == 6
    assert front.shape == (5, 4) and (front[:, 1] == 1).all() and front.sum() == 5 and len(hf) == 4
