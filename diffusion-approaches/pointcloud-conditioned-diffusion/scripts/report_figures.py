"""Approach D (point-cloud-conditioned diffusion) figures for the report's results section.

Reuses the bar/paired-difference helpers of multi-head-superflex/scripts/team_metric_plots.py so the
figures match Approaches A and B.

  fig_D_training_loss      v-loss per epoch (running train) and on the val cache
  fig_D_vs_deterministic   A1 IoU, A3 unseen IoU, Chamfer-L1, UCD vs SuperFlex (robust) and K=1
  fig_D_probabilistic      B1 energy score, B2 AUROC, B3 relative AUSE
  fig_D_paired_vs_k1       per-object paired differences vs the K=1 fine-tuned baseline
  fig_D_sampling_sweep     guidance scale w and SDEdit start t0 on the occluded set

  python diffusion-approaches/pointcloud-conditioned-diffusion/scripts/report_figures.py \
      --results results --out <report>/figures/approach-d
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'multi-head-superflex', 'scripts'))
import team_metric_plots as T  # noqa: E402

RUNS = [  # (eval-file prefix, label, colour, log file)
    ('pccd_bs16_resampler_b32_K10_e20', 'Point-cloud-conditioned diffusion', '#d6457a',
     'pccd_chair_20ep_bs16_resampler_b32.jsonl'),
]
BASE = [('superflex_robust', 'SuperFlex (robust)', '#9a9890'), ('k1_e20', 'K=1 fine-tuned', '#2a78d6')]


def read_log(path):
    """-> (train epochs, train loss, val epochs, val loss); 208 steps per epoch."""
    tr, va = [], []
    if path.endswith('.txt'):
        for line in open(path):
            m = re.search(r'epoch (\d+): step=\d+ .*?\b(val_loss|loss)=([\d.]+)', line)
            if m:
                (va if m.group(2) == 'val_loss' else tr).append((int(m.group(1)), float(m.group(3))))
    else:
        for line in open(path):
            r = json.loads(line)
            if r['type'] == 'train':
                tr.append((r['step'] / 208, r['loss']))
            elif r['type'] == 'val':
                va.append((r['step'] / 208, r['val_loss']))
    tr, va = sorted(dict(tr).items()), sorted(dict(va).items())
    return [e for e, _ in tr], [v for _, v in tr], [e for e, _ in va], [v for _, v in va]


def fig_loss(logs, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for (_, lab, col, f) in RUNS:
        p = os.path.join(logs, f)
        if not os.path.exists(p):
            continue
        te, tl, ve, vl = read_log(p)
        ax.plot(te, tl, color=col, lw=1.6, label=lab + ' - train')
        ax.plot(ve, vl, color=col, lw=1.2, ls='--', marker='o', ms=4, label=lab + ' - val')
    ax.set_xlabel('epoch', fontsize=9, color=T.INK2)
    T.style(ax, 'v-prediction loss', 'loss')
    ax.legend(frameon=False, fontsize=8, ncol=1, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    T.save(fig, out, 'fig_D_training_loss')


def fig_vs_det(res, out):
    import matplotlib.pyplot as plt
    meths = T.present(res)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    T.bars(axs[0], res, meths, 'A1_medoid_iou', title='A1 Best-guess IoU (medoid) ↑', ylim=(0, 0.6))
    T.bars(axs[1], res, meths, 'A3_unseen_iou', title='A3 IoU on unseen regions ↑', ylim=(0, 0.48))
    T.bars(axs[2], res, meths, 'A1_medoid_cd_l1', 100, title='A1 Chamfer-L1 (medoid) ×100 ↓')
    T.bars(axs[3], res, meths, 'A2_ucd_mean', 100, title='A2 UCD, mean over K ×100 ↓')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    T.save(fig, out, 'fig_D_vs_deterministic')


def fig_prob(res, out):
    import matplotlib.pyplot as plt
    prob = T.present(res, T.PROB)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    T.bars(axs[0], res, prob, 'B1_energy_score', 100, title='B1 Energy score ×100 ↓')
    T.bars(axs[1], res, prob, 'B2_auroc', title='B2 Error-detection AUROC ↑', ylim=(0.45, 0.75))
    axs[1].axhline(0.5, color=T.INK2, lw=0.8, ls='--')
    axs[1].text(-0.45, 0.503, 'chance', fontsize=7.5, color=T.INK2, ha='left', va='bottom')
    T.bars(axs[2], res, prob, 'B3_ause_rel', title='B3 Relative AUSE ↓ (1 = random)', ylim=(0, 1.1))
    axs[2].axhline(1.0, color=T.INK2, lw=0.8, ls='--')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    T.save(fig, out, 'fig_D_probabilistic')


SWEEP = [('w0', '0'), ('w1', '1'), ('w1.5', '1.5'), ('w2', '2'), ('w3', '3'),
         ('w1.5_sdedit0.3', '.3'), ('w1.5_sdedit0.5', '.5'), ('w1.5_sdedit0.7', '.7')]
SWEEP_RUNS = [('pccd_bs16_resampler_b32_e20', RUNS[0][1], RUNS[0][2])]


def fig_sweep(sweep_dir, out):
    import matplotlib.pyplot as plt
    keys = [('A1_medoid_iou', 'A1 Best-guess IoU ↑', 1), ('A2_ucd_mean', 'A2 UCD ×100 ↓', 100),
            ('B2_auroc', 'B2 Error-detection AUROC ↑', 1), ('diversity_pairwise_cd', 'Diversity: pairwise CD ×100', 100)]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    x = np.arange(len(SWEEP))
    for j, (pre, lab, col) in enumerate(SWEEP_RUNS):
        vals = {k: [] for k, _, _ in keys}
        for tag, _ in SWEEP:
            p = os.path.join(sweep_dir, f'{pre}_{tag}__occluded.json')
            d = json.load(open(p)) if os.path.exists(p) else None
            for k, _, sc in keys:
                if d is None:
                    vals[k].append(np.nan)
                else:
                    v = d['metrics'].get(k, d.get('extras', {}).get(k))
                    vals[k].append(np.nan if v is None else v * sc)
        for ax, (k, _, _) in zip(axs, keys):
            ax.plot(x[:5], vals[k][:5], color=col, marker='o', ms=5, lw=1.4, label=lab)
            ax.plot(x[5:], vals[k][5:], color=col, marker='s', ms=5, lw=1.4, ls=':')
    for ax, (_, title, _) in zip(axs, keys):
        ax.axvspan(4.5, 7.5, color='#f3f2ee', zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([s[1] for s in SWEEP], fontsize=8.5)
        ax.set_xlabel('guidance w          |  SDEdit t0 (w=1.5)', fontsize=8.5, color=T.INK2)
        T.style(ax, title)
    axs[2].axhline(0.5, color=T.INK2, lw=0.8, ls='--')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.05, 'Occluded set, K=10, 677 chairs. Shaded: SDEdit from the SuperFlex prediction, started at t0.',
             ha='center', fontsize=8.5, color=T.INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    T.save(fig, out, 'fig_D_sampling_sweep')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True, help='the repo results/ folder')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    T.METHODS = BASE + [(r[0], r[1], r[2]) for r in RUNS]
    T.K1 = ('k1_e20',)
    T.PROB = tuple(r[0] for r in RUNS)
    res, arr = T.load([os.path.join(a.results, 'final_e20')])
    keep = {m for m, _, _ in T.METHODS}
    res = {k: v for k, v in res.items() if k in keep}
    arr = {k: v for k, v in arr.items() if k in keep}
    fig_loss(os.path.join(a.results, 'logs'), a.out)
    fig_vs_det(res, a.out)
    fig_prob(res, a.out)
    rows = T.fig_paired(arr, a.out)
    os.replace(os.path.join(a.out, 'fig_paired_vs_k1.png'), os.path.join(a.out, 'fig_D_paired_vs_k1.png'))
    os.replace(os.path.join(a.out, 'fig_paired_vs_k1.pdf'), os.path.join(a.out, 'fig_D_paired_vs_k1.pdf'))
    fig_sweep(os.path.join(a.results, 'pccd_sweep_e20'), a.out)
    for r in rows:
        if r['metric'] == 'A1_medoid_iou':
            print(r)


if __name__ == '__main__':
    main()
