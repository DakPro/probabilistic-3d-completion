"""Render the same objects under several MHP checkpoints: one figure per object, one row per run
(input | hypotheses sorted by probability, with p and IoU | pseudo-GT). Shows what each training
change did to the hypotheses (e.g. E4 dead hypothesis -> E10 three distinct backrests).

  python scripts/compare_runs.py --val data/cache/val_chair_topcut.pt --k 3 \\
      --runs E4=runs/e4_k3_topcut/epoch_10.pt E11=runs/e11_k3_mixed_nodrop/epoch_6.pt \\
      --ids b467cd6b b490ed3b --out /content/compare
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True,
                   help='NAME=CKPT (architecture is inferred from the weights); CKPT@tto = with test-time refinement')
    p.add_argument('--tto-steps', type=int, default=200)
    p.add_argument('--tto-prior', type=float, default=0.1)
    p.add_argument('--k', type=int, default=None, help='hypotheses per run (default: inferred per checkpoint; K=1 runs allowed)')
    p.add_argument('--val', required=True)
    p.add_argument('--ids', nargs='+', required=True)
    p.add_argument('--config', default=os.path.join(ROOT, 'configs/multihypothesis/train.yaml'))
    p.add_argument('--n-query', type=int, default=8192)
    p.add_argument('--view', default='20,-60')
    p.add_argument('--dpi', type=int, default=130)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from superflex.data.cache import CachedShapeNet
    from uncertainty_eval import load_model
    from plot_hypotheses import predict_object, _scatter, _draw_superquadrics, _style

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    view = tuple(float(v) for v in a.view.split(','))
    runs = [r.split('=', 1) for r in a.runs]
    ds = CachedShapeNet(a.val)
    idx = {}
    for mid in a.ids:
        hits = [i for i, m in enumerate(ds.model_ids) if str(m).startswith(mid)]
        if hits:
            idx[mid] = hits[0]
        else:
            print(f'{mid} not in {a.val}', file=sys.stderr)
    preds = {mid: [] for mid in idx}
    from superflex.tto import PartialRefiner
    models = {}
    for name, ck in runs:
        ck, _, opt = ck.partition('@')
        refine = PartialRefiner(steps=a.tto_steps, w_prior=a.tto_prior) if opt == 'tto' else None
        if ck not in models:
            models.clear()
            models[ck] = load_model(ck, a.k, a.config, device)
        model = models[ck]
        K = getattr(model, 'K', 1)
        for mid, i in idx.items():
            preds[mid].append((name, predict_object(model, ds[i], K, a.n_query, device, refine=refine)))
    os.makedirs(a.out, exist_ok=True)
    cmap = plt.get_cmap('tab20')
    files = []
    for mid, rows in preds.items():
        maxK = max(len(r['hyps']) for _, r in rows)
        n_col, n_row = maxK + 2, len(rows)
        label_in = 0.11 * max(len(name) for name, _ in rows) + 0.25  # room for the row labels, in inches
        fig = plt.figure(figsize=(2.6 * n_col + label_in, 2.7 * n_row))
        r0 = rows[0][1]
        allp = np.concatenate([r0['inp']] + [m.reshape(-1, 3) for _, r in rows for h in r['hyps'] for m in h]
                              + [m.reshape(-1, 3) for m in r0['gt_prims']])
        lim = float(np.percentile(np.abs(allp), 99.5)) * 1.1
        for ri, (name, r) in enumerate(rows):
            ax = fig.add_subplot(n_row, n_col, ri * n_col + 1, projection='3d')
            _scatter(ax, r['inp'], s=0.4, c='k')
            _style(ax, '', lim, view)
            ax.text2D(0.0, 0.5, name, transform=ax.transAxes, fontsize=11, weight='bold', ha='right', va='center')
            for j, k in enumerate(np.argsort(-r['probs'])):
                ax = fig.add_subplot(n_row, n_col, ri * n_col + j + 2, projection='3d')
                _draw_superquadrics(ax, r['hyps'][k], cmap)
                _style(ax, f'p={r["probs"][k]:.2f}  IoU={r["ious"][k]:.2f}', lim, view)
            ax = fig.add_subplot(n_row, n_col, ri * n_col + maxK + 2, projection='3d')
            if ri == 0:
                _draw_superquadrics(ax, r['gt_prims'], cmap)
            _style(ax, 'pseudo-GT' if ri == 0 else '', lim, view)
        fig.suptitle(f'{mid}: input | hypotheses by probability | pseudo-GT', fontsize=10, y=1 - 0.12 / fig.get_figheight())
        fig.subplots_adjust(left=label_in / fig.get_figwidth(), right=1, bottom=0, top=1 - 0.75 / fig.get_figheight(), wspace=0, hspace=0.12)
        fn = os.path.join(a.out, f'compare_{mid}.png')
        fig.savefig(fn, dpi=a.dpi)
        plt.close(fig)
        files.append(fn)
        print(fn, flush=True)
    return files


if __name__ == '__main__':
    main()
