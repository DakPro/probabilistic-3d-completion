"""Report gallery for a K>1 SuperFlex (MHP) checkpoint: where it works and where it fails.

Every object of each val set is scored once (same per-object measures as
uncertainty_eval.py), then sorted into buckets, and the top --per-bucket objects of each
bucket are rendered as superquadric surfaces (two camera views per object):

  works well
    good_confident   low disagreement, high top-1 IoU: knows it is right
    good_flagged     high disagreement, high error: the uncertainty correctly flags a bad completion
    good_modes       high disagreement in the UNOBSERVED region while every hypothesis is still
                     reasonable (min IoU over hypotheses high): several plausible completions
    good_oracle      best-of-K much better than top-1: a hypothesis captures the right shape,
                     but the score head does not pick it
  fails
    bad_overconfident low disagreement, high error: confidently wrong (uncertainty misses it)
    bad_all_fail      lowest best-of-K IoU: no hypothesis is close
    bad_collapsed     lowest unobserved disagreement among objects with high error:
                      hypotheses are clones although the hidden part is wrong
  random             uniform sample (not cherry-picked)

Also writes per val set: cases.csv (all objects), index.json, README.md (bucket tables)
and summary figures (disagreement vs error scatter with buckets, sparsification curve,
IoU histograms, per-hypothesis win rate vs mean probability).

  python scripts/case_gallery.py --ckpt RUN/epoch_6.pt --k 3 --config RUN/config.yaml \\
      --val data/cache/val_chair_topcut.pt data/cache/val_chair_partial.pt --out /content/gallery
  # reuse arrays from uncertainty_eval --save-arrays to skip the scoring pass:
  ... --arrays unc/e11.npz
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

MIN_SUPPORT = 100  # occupied query points in the unobserved region for the region-based buckets
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

BUCKETS = {
    'good_confident': 'low disagreement and high top-1 IoU: confident and right',
    'good_flagged': 'high disagreement and high top-1 error: uncertainty correctly flags a bad completion',
    'good_modes': 'high disagreement in the unobserved region (with >= MIN_SUPPORT occupied query points there) '
                  'while all hypotheses stay reasonable: several plausible completions of the hidden part',
    'good_oracle': 'best-of-K much better than top-1: one hypothesis is right but is not the top-scored one',
    'bad_overconfident': 'low disagreement and high top-1 error: confidently wrong',
    'bad_all_fail': 'lowest best-of-K IoU: no hypothesis is close',
    'bad_collapsed': 'high top-1 error in the unobserved region but near-identical hypotheses there (mode collapse)',
    'random': 'uniform random sample (not cherry-picked)',
}


def _rank(x):
    """Percentile rank in [0, 1] (ties broken by order)."""
    r = np.empty(len(x))
    r[np.argsort(x, kind='stable')] = np.arange(len(x))
    return r / max(len(x) - 1, 1)


def choose_buckets(m, n, seed=0):
    """m: dict of per-object arrays (see per_object). Returns {bucket: [object indices]}
    with no object in two buckets (first bucket wins)."""
    d, du, t, o, mn = m['disagree'], m['disagree_unobs'], m['top1'], m['oracle'], m['min_iou']
    eu, sup = m['err_unobs'], m['n_unobs_occ'] >= MIN_SUPPORT
    e = 1 - t
    rd, re = _rank(d), _rank(e)
    N = len(d)
    neg = -np.inf
    order = {
        'good_confident': np.argsort((1 - rd) + (1 - re) * 2, kind='stable')[::-1],
        'good_flagged': np.argsort(rd + re, kind='stable')[::-1],
        'good_modes': np.argsort(np.where(sup & (mn >= np.median(t)), du, neg), kind='stable')[::-1],
        'good_oracle': np.argsort(o - t, kind='stable')[::-1],
        'bad_overconfident': np.argsort((1 - rd) + re, kind='stable')[::-1],
        'bad_all_fail': np.argsort(o, kind='stable'),
        'bad_collapsed': np.argsort(np.where(sup & (eu >= np.quantile(eu[sup], 0.75) if sup.any() else False),
                                             -du, neg), kind='stable')[::-1],
    }
    valid = {
        'good_modes': sup & (mn >= np.median(t)),
        'bad_collapsed': sup & (eu >= (np.quantile(eu[sup], 0.75) if sup.any() else np.inf)),
        'good_confident': (rd <= 0.5) & (re <= 0.5),
        'good_flagged': (rd >= 0.5) & (re >= 0.5),
        'bad_overconfident': (rd <= 0.5) & (re >= 0.5),
    }
    used, out = set(), {}
    for b, idx in order.items():
        ok = valid.get(b, np.ones(N, bool))
        out[b] = [int(i) for i in idx if ok[i] and i not in used][:n]
        used.update(out[b])
    rest = np.array(sorted(set(range(N)) - used))
    rng = np.random.default_rng(seed)
    out['random'] = [int(i) for i in rng.choice(rest, size=min(n, len(rest)), replace=False)] if len(rest) else []
    return out


def per_object(obj):
    iou_k = obj['iou_k']
    top = obj['probs'].argmax(1)
    return {
        'disagree': obj['disagree'], 'disagree_unobs': obj['disagree_unobs'],
        'err_unobs': obj['err_unobs'], 'n_unobs_occ': obj['n_unobs_occ'],
        'top1': iou_k[np.arange(len(top)), top], 'oracle': iou_k.max(1), 'mean': iou_k.mean(1),
        'min_iou': iou_k.min(1), 'probs': obj['probs'], 'iou_k': iou_k,
    }


def summary_figures(m, buckets, out_dir, tag, K):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from superflex.utils.uncertainty import sparsification, spearman
    e = 1 - m['top1']
    colors = dict(zip(BUCKETS, plt.get_cmap('tab10').colors))
    # 1. disagreement vs error with buckets
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.scatter(m['disagree'], e, s=6, c='0.75', label='all objects')
    for b, idx in buckets.items():
        if idx:
            ax.scatter(m['disagree'][idx], e[idx], s=28, color=colors[b], edgecolor='k', linewidth=0.4, label=b)
    ax.set_xlabel('hypothesis disagreement (1 - mean pairwise IoU)')
    ax.set_ylabel('top-1 error (1 - IoU)')
    ax.set_title(f'{tag}: Spearman = {spearman(m["disagree"], e):.2f}')
    ax.legend(fontsize=7, loc='best')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'scatter_disagreement_vs_error.png'), dpi=150); plt.close(fig)
    # 2. sparsification
    s = sparsification(m['disagree'], e, fracs=np.linspace(0, 0.9, 19))
    fig, ax = plt.subplots(figsize=(5.4, 4))
    ax.plot(s['fracs'], s['uncertainty'], label='remove by disagreement')
    ax.plot(s['fracs'], s['oracle'], '--', label='remove by true error (oracle)')
    ax.plot(s['fracs'], s['random'], ':', label='random')
    ax.set_xlabel('fraction of most-uncertain objects removed'); ax.set_ylabel('mean top-1 error of the rest')
    ax.set_title(f'{tag}: AUSE = {s["ause_rel_random"]:.2f} x random')
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'sparsification.png'), dpi=150); plt.close(fig)
    # 3. IoU histograms
    fig, ax = plt.subplots(figsize=(5.4, 4))
    bins = np.linspace(0, 1, 41)
    for k, lab in (('top1', 'top-1 (score head)'), ('oracle', 'best of K'), ('mean', 'mean over K')):
        ax.hist(m[k], bins=bins, histtype='step', linewidth=1.5, label=f'{lab}: {m[k].mean():.3f}')
    ax.set_xlabel('IoU'); ax.set_ylabel('objects'); ax.set_title(tag); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'iou_hist.png'), dpi=150); plt.close(fig)
    # 4. win rate vs mean probability
    best = m['iou_k'].argmax(1)
    win = np.bincount(best, minlength=K) / len(best)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    x = np.arange(K)
    ax.bar(x - 0.2, win, 0.4, label='win rate (best IoU)')
    ax.bar(x + 0.2, m['probs'].mean(0), 0.4, label='mean predicted p')
    ax.set_xticks(x, [f'hyp {k}' for k in x]); ax.set_title(tag); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'win_vs_prob.png'), dpi=150); plt.close(fig)


def write_tables(m, names, buckets, files, out_dir, tag):
    with open(os.path.join(out_dir, 'cases.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        K = m['iou_k'].shape[1]
        w.writerow(['model_id', 'bucket', 'disagreement', 'disagreement_unobs', 'err_unobs', 'n_unobs_occ',
                    'iou_top1', 'iou_oracle', 'iou_mean']
                   + [f'iou_{k}' for k in range(K)] + [f'p_{k}' for k in range(K)])
        where = {i: b for b, idx in buckets.items() for i in idx}
        for i, n in enumerate(names):
            w.writerow([n, where.get(i, ''), f'{m["disagree"][i]:.4f}', f'{m["disagree_unobs"][i]:.4f}',
                        f'{m["err_unobs"][i]:.4f}', int(m['n_unobs_occ'][i]),
                        f'{m["top1"][i]:.4f}', f'{m["oracle"][i]:.4f}', f'{m["mean"][i]:.4f}']
                       + [f'{v:.4f}' for v in m['iou_k'][i]] + [f'{v:.4f}' for v in m['probs'][i]])
    lines = [f'# Case gallery: {tag}', '',
             'Each PNG: input | hypotheses sorted by probability (p, IoU) | disagreement '
             '(query points where the hypotheses differ, coloured by occupancy probability) | pseudo-GT; '
             'two camera views per object.', '',
             'Summary figures: scatter_disagreement_vs_error.png, sparsification.png, iou_hist.png, win_vs_prob.png.', '']
    for b, idx in buckets.items():
        lines += [f'## {b}', '', BUCKETS[b], '',
                  '| file | model_id | disagreement | unobs. disagreement | unobs. top-1 error | unobs. points '
                  '| top-1 | best-of-K | IoU per hyp | p per hyp |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for i in idx:
            lines.append(f'| {files.get(i, "")} | {names[i][:12]} | {m["disagree"][i]:.2f} | {m["disagree_unobs"][i]:.2f} '
                         f'| {m["err_unobs"][i]:.2f} | {int(m["n_unobs_occ"][i])} '
                         f'| {m["top1"][i]:.2f} | {m["oracle"][i]:.2f} | '
                         f'{", ".join(f"{v:.2f}" for v in m["iou_k"][i])} | {", ".join(f"{v:.2f}" for v in m["probs"][i])} |')
        lines.append('')
    with open(os.path.join(out_dir, 'README.md'), 'w') as f:
        f.write('\n'.join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--val', nargs='+', required=True)
    p.add_argument('--config', default=os.path.join(ROOT, 'configs/multihypothesis/train.yaml'))
    p.add_argument('--arrays', default=None, help='npz from uncertainty_eval --save-arrays (same commit; skips the scoring pass)')
    p.add_argument('--per-bucket', type=int, default=8)
    p.add_argument('--n-point', type=int, default=4096)
    p.add_argument('--n-query', type=int, default=0, help='query points for the rendered IoU / disagreement (0 = all)')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--views', default='20,-60;15,30', help='camera views "elev,azim;elev,azim"')
    p.add_argument('--dpi', type=int, default=130)
    p.add_argument('--no-render', action='store_true', help='only buckets, tables and summary figures')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    from superflex.data.cache import CachedShapeNet
    from uncertainty_eval import load_model, collect
    from plot_hypotheses import predict_object, render_object

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(a.ckpt, a.k, a.config, device)
    views = tuple(tuple(float(v) for v in s.split(',')) for s in a.views.split(';'))
    arrays = np.load(a.arrays, allow_pickle=False) if a.arrays else None
    result = {}
    for path in a.val:
        tag = os.path.splitext(os.path.basename(path))[0]
        ds = CachedShapeNet(path)
        keys = ('disagree', 'disagree_unobs', 'probs', 'iou_k', 'err_unobs', 'n_unobs_occ')
        if arrays is not None and all(f'{tag}/{k}' in arrays for k in keys + ('names',)):
            obj = {k: arrays[f'{tag}/{k}'] for k in keys}
            names = [str(n) for n in arrays[f'{tag}/names']]
            assert names == [str(n) for n in ds.model_ids], f'{a.arrays} does not match {path}'
        else:
            obj, _, names = collect(model, a.k, ds, device, a.batch_size, a.n_point)
            names = [str(n) for n in names]
        m = per_object(obj)
        buckets = choose_buckets(m, a.per_bucket, a.seed)
        out_dir = os.path.join(a.out, tag)
        os.makedirs(out_dir, exist_ok=True)
        summary_figures(m, buckets, out_dir, tag, a.k)
        files = {}
        if not a.no_render:
            for b, idx in buckets.items():
                os.makedirs(os.path.join(out_dir, b), exist_ok=True)
                for rank, i in enumerate(idx):
                    r = predict_object(model, ds[i], a.k, a.n_query or None, device)
                    fn = os.path.join(b, f'{rank:02d}_{names[i][:12]}.png')
                    title = (f'{b}  |  disagreement {m["disagree"][i]:.2f} (unobserved {m["disagree_unobs"][i]:.2f})  '
                             f'|  top-1 IoU {m["top1"][i]:.2f}, best-of-{a.k} {m["oracle"][i]:.2f}')
                    render_object(os.path.join(out_dir, fn), **r, views=views, dpi=a.dpi, title=title)
                    files[i] = fn
                    print(f'{tag}/{fn}  d={m["disagree"][i]:.2f}  top1={m["top1"][i]:.2f}  oracle={m["oracle"][i]:.2f}',
                          flush=True)
        write_tables(m, names, buckets, files, out_dir, tag)
        result[tag] = {b: [names[i] for i in idx] for b, idx in buckets.items()}
        with open(os.path.join(out_dir, 'index.json'), 'w') as f:
            json.dump({'ckpt': a.ckpt, 'val': path, 'buckets': result[tag],
                       'definitions': BUCKETS, 'files': {names[i]: fn for i, fn in files.items()}}, f, indent=1)
    return result


if __name__ == '__main__':
    main()
