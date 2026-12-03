"""Our models through the team evaluation (model-evaluation-standard/eval.py and
render_3d_gallery.py) via the 'multi-head' and 'latent' samplers in samplers.py.

eval.py and the gallery run as subprocesses, the way they are used, with the CPU shim installed.
eval.py imports latent-variable-superflex's `superflex`, whose C++ sampler must be built
(`python setup_sampler.py build_ext --inplace` in that folder); the tests skip otherwise."""
import json
import os
import subprocess
import sys

import pytest
import torch
from omegaconf import OmegaConf

from conftest import make_model, pseudo_gt_batch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
TEAM = os.path.join(REPO, 'model-evaluation-standard')
LATENT = os.path.join(REPO, 'ben-latent-variable')

# run a team script as __main__ with the CPU shim (pure-PyTorch PVCNN, .cuda() as a no-op)
RUNNER = ("import sys, runpy; sys.path.insert(0, {tests!r}); import cpu_shim; cpu_shim.install(); "
          "sys.path.insert(0, {team!r}); script = sys.argv[1]; sys.argv = sys.argv[1:]; "
          "runpy.run_path(script, run_name='__main__')")


def _built():
    import glob
    return bool(glob.glob(os.path.join(REPO, 'latent-variable-superflex', 'superflex', 'fast_sampler', '_sampler*')))


pytestmark = pytest.mark.skipif(not _built(), reason="latent-variable-superflex's fast_sampler is not built")


def run(script, *args, cwd):
    code = RUNNER.format(tests=os.path.join(ROOT, 'tests'), team=TEAM)
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'CUDA_VISIBLE_DEVICES': ''}
    r = subprocess.run([sys.executable, '-c', code, os.path.join(TEAM, script), *map(str, args)],
                       cwd=cwd, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    """A 3-object cache with a GT surface (as build_cache.py makes), and toy checkpoints:
    multi-head K=3, multi-head K=1 and a latent model, each with its config.yaml."""
    from superflex.data.cache import FORMAT_VERSION
    d = tmp_path_factory.mktemp('team')
    torch.manual_seed(0)
    b, full = pseudo_gt_batch(B=3), pseudo_gt_batch(B=3, occlude=False)
    torch.save({'format_version': FORMAT_VERSION, 'split': 'val', 'views': 1, 'n_iou': 1024, 'seed': 0,
                'model_id': ['a', 'b', 'c'], 'category': ['03001627'] * 3, 'variant': 'partial',
                'data': {'points': b['points'][:, None], 'points_iou': b['points_iou'][:, None],
                         'occupancies': b['occupancies'][:, None], 'surface': full['points'][:, None]}},
               d / 'val.pt')
    cfg = OmegaConf.load(os.path.join(ROOT, 'configs', 'multihypothesis', 'train.yaml'))
    for K in (3, 1):
        (d / f'k{K}').mkdir()
        torch.manual_seed(K)
        torch.save(make_model(cfg, K).state_dict(), d / f'k{K}' / 'm.pt')
        OmegaConf.save(cfg, d / f'k{K}' / 'config.yaml')
    sys.path.insert(0, LATENT)
    from train_latent import load_config, _model_ctx
    from lvsf.model import LatentSuperFlex
    lcfg = load_config(os.path.join(LATENT, 'configs', 'latent.yaml'), ['checkpoints.resume_from=null'])
    (d / 'lv').mkdir()
    torch.manual_seed(2)
    torch.save(LatentSuperFlex(_model_ctx(lcfg)).state_dict(), d / 'lv' / 'm.pt')
    OmegaConf.save(lcfg, d / 'lv' / 'config.yaml')
    return d


def evaluate(d, model, ckpt, K, out, *extra):
    run('eval.py', '--model', model, '--ckpt', d / ckpt / 'm.pt', '--config', d / ckpt / 'config.yaml',
        '--partial_cache', d / 'val.pt', '--K', K, '--out', d / out, *extra, cwd=d)
    return json.load(open(d / out))


def test_multi_head_and_k1(setup):
    d = setup
    r3 = evaluate(d, 'multi-head', 'k3', 3, 'mh.json')
    assert r3['n_objects'] == 3 and len(r3['per_object']) == 3
    assert r3['settings']['gt_surface'] == 'input cache surface points'
    m = r3['metrics']
    for k in ('A1_medoid_iou', 'A1_native_iou', 'A2_ucd_mean', 'A3_unseen_iou', 'B1_energy_score'):
        assert m[k] is not None, k
    # a K=1 checkpoint at --K 1: no spread, so the energy score is the Chamfer distance
    r1 = evaluate(d, 'multi-head', 'k1', 1, 'k1.json')
    for row in r1['per_object']:
        assert abs(row['B1_energy_score'] - row['A1_medoid_cd_l1']) < 1e-6
        assert row['A1_native_iou'] == row['A1_medoid_iou']
    # repeated K times it has identical completions (same IoU), but each copy's surface is sampled
    # separately, so B1's spread term is not 0: deterministic baselines must be run at --K 1
    r4 = evaluate(d, 'multi-head', 'k1', 4, 'k1x4.json')
    for a, b in zip(r1['per_object'], r4['per_object']):
        assert a['A1_medoid_iou'] == b['A1_medoid_iou'] and b['B1_energy_score'] < b['A1_medoid_cd_l1']


def test_multi_head_rejects_wrong_k(setup):
    with pytest.raises(AssertionError, match='K=3'):
        evaluate(setup, 'multi-head', 'k3', 5, 'bad.json')


def test_latent_is_seeded_per_object(setup):
    d = setup
    args = ('--sampler_args', json.dumps({'temperature': 3, 'mean_first': True}))
    full = evaluate(d, 'latent', 'lv', 4, 'lv.json', *args)
    assert full['settings']['sampler_args'] == {'temperature': 3, 'mean_first': True}
    # object 1 gets the same samples whether or not object 0 was sampled first (as after --resume)
    part = evaluate(d, 'latent', 'lv', 4, 'lv2.json', '--max_objects', '2', *args)
    for a, b in zip(full['per_object'][:2], part['per_object']):
        assert a['model_id'] == b['model_id'] and a['B1_energy_score'] == b['B1_energy_score']
    # mean_first: completion 0 is the prior mean, the native best guess
    assert all(r['A1_native_iou'] is not None for r in full['per_object'])


def test_gallery_uses_cache_surface(setup):
    d = setup
    out = run('render_3d_gallery.py', '--model', 'latent', '--ckpt', d / 'lv' / 'm.pt',
              '--config', d / 'lv' / 'config.yaml', '--sampler_args', '{"temperature": 3}',
              '--det_model', 'multi-head', '--det_ckpt', d / 'k1' / 'm.pt', '--det_config', d / 'k1' / 'config.yaml',
              '--partial_cache', d / 'val.pt', '--K', 4, '--indices', 0, 2, '--show', 'diverse',
              '--lim', 'auto', '--dpi', 40, '--out_prefix', d / 'gal', cwd=d)
    assert 'picked indices: 0 2' in out
    info = json.load(open(d / 'gal.json'))
    assert [r['model_id'] for r in info['rows']] == ['a', 'c'] and all(r['columns'][0] == 0 for r in info['rows'])
    assert (d / 'gal.png').exists()
