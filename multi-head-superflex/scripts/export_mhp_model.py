"""Package a trained multi-hypothesis SuperFlex run as a self-contained, re-runnable model folder.

Reads a training checkpoint (which also carries optimizer state) and the run's config.yaml,
and writes OUT/ containing:
  ckpt.pt      {'model_state_dict', 'meta'}: weights only (float32)
  config.yaml  the run config with the architecture flags made explicit
               (n_hypotheses, hyp_heads, score_params, score_hidden, dropout)
  meta.json    source checkpoint, git commit, parameter count, optional metrics
  examples/    optional: input point clouds (.ply) of some val objects, for scripts/mhp_demo.py

  python scripts/export_mhp_model.py --ckpt RUN/epoch_6.pt --config RUN/config.yaml --k 3 \\
      --out release/mhp_e11_chair --metrics unc/e11.json \\
      --examples data/cache/val_chair_topcut.pt data/cache/val_chair_partial.pt --example-ids b467cd6b b490ed3b b3fd987b

The folder loads with scripts/uncertainty_eval.load_model(OUT/ckpt.pt, K, OUT/config.yaml)
or simply: python scripts/mhp_demo.py --model OUT --input OUT/examples/<file>.ply --out demo_out
"""
import argparse
import json
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def write_ply(path, pts):
    import numpy as np
    pts = np.asarray(pts, dtype=np.float32)
    with open(path, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\n'
                f'property float z\nend_header\n')
        np.savetxt(f, pts, fmt='%.6f')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--name', default=None)
    p.add_argument('--metrics', default=None, help='optional json (e.g. uncertainty_eval --out) copied into meta.json')
    p.add_argument('--examples', nargs='*', default=[], help='cached val .pt file(s) to take example inputs from')
    p.add_argument('--example-ids', nargs='*', default=[])
    a = p.parse_args(argv)
    from omegaconf import OmegaConf
    from uncertainty_eval import load_model

    model = load_model(a.ckpt, a.k, a.config, 'cpu')  # infers + validates the architecture flags
    sd = {k: v.float() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    cfg = OmegaConf.load(a.config)
    dec = cfg.superflex.decoder
    dec.n_hypotheses = a.k
    dec.hyp_heads = hasattr(model, 'hyp_heads')
    dec.score_params = hasattr(model, 'score_param_proj')
    if 'score_head.0.weight' in sd:
        dec.score_hidden = int(sd['score_head.0.weight'].shape[0])
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        commit = None
    meta = {'name': a.name or os.path.basename(os.path.normpath(a.out)), 'k': a.k,
            'source_ckpt': a.ckpt, 'git_commit': commit,
            'n_params': int(sum(v.numel() for v in sd.values())),
            'input': '4096 xyz points in the ShapeNet (occupancy-networks) normalised frame, y up'}
    if a.metrics:
        meta['metrics'] = json.load(open(a.metrics))
    os.makedirs(a.out, exist_ok=True)
    torch.save({'model_state_dict': sd, 'meta': meta}, os.path.join(a.out, 'ckpt.pt'))
    OmegaConf.save(cfg, os.path.join(a.out, 'config.yaml'))
    if a.examples:
        from superflex.data.cache import CachedShapeNet
        os.makedirs(os.path.join(a.out, 'examples'), exist_ok=True)
        meta['examples'] = []
        for path in a.examples:
            ds = CachedShapeNet(path)
            tag = os.path.splitext(os.path.basename(path))[0]
            for mid in a.example_ids:
                hits = [i for i, m in enumerate(ds.model_ids) if str(m).startswith(mid)]
                if not hits:
                    print(f'example {mid} not in {path}', file=sys.stderr)
                    continue
                fn = f'{tag}_{mid}.ply'
                write_ply(os.path.join(a.out, 'examples', fn), ds[hits[0]]['points'].numpy())
                meta['examples'].append(fn)
    with open(os.path.join(a.out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    reload = load_model(os.path.join(a.out, 'ckpt.pt'), a.k, os.path.join(a.out, 'config.yaml'), 'cpu')
    for k, v in reload.state_dict().items():
        assert torch.equal(v.float() if v.is_floating_point() else v, sd[k]), k
    print(f'wrote {a.out}: {meta["n_params"]:,} parameters, '
          f'{os.path.getsize(os.path.join(a.out, "ckpt.pt")) / 1e6:.1f} MB, reload check OK')
    return meta


if __name__ == '__main__':
    main()
