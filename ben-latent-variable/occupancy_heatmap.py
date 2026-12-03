"""Occupancy heat map: draw MANY codes z ~ p(z|x) for one object and show, for every point in
space, the fraction of decoded assemblies that put a superquadric there.

    f(p) = (1/S) * #{ s : p is inside sample s's union of primitives }

f = 1 everywhere every sample agrees there is material (typically the observed part), f = 0 where
no sample puts anything, and 0 < f < 1 is the model's spread over the unobserved part.

One PNG per object, two rows (two camera views). Columns:
  input | prior mean (the best guess) | f on a 3-D grid (points with f >= --min-f, coloured by f)
  | the ambiguous band only (--band, e.g. 0.1 <= f <= 0.9) | a 2-D projection of f
  (row 1: side view, row 2: front view; max over the viewing direction) | GT inside points
Plus <id>.npz (grid, f, the per-sample IoUs) and a summary JSON with, per object, the IoU of the
prior mean, of the consensus shape {f >= 0.5}, and the spread of the per-sample IoUs.

    python occupancy_heatmap.py --ckpt ../multi-head-superflex/checkpoints/lv_priorfit_sg/epoch_10.pt \\
        --val data/cache/val_chair_topcut.pt --ids c877660e b467cd6b --samples 100 --temperature 3 \\
        --out heatmaps/
Cache paths are relative to multi-head-superflex/. config.yaml is read from the checkpoint's folder.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lvsf import MHP_ROOT  # noqa: E402


def make_grid(q, res, pad=0.02):
    """(res^3, 3) regular grid over the bounding box of the query points q (M, 3), and its axes."""
    lo, hi = q.min(0).values - pad, q.max(0).values + pad
    axes = [torch.linspace(float(lo[i]), float(hi[i]), res) for i in range(3)]
    X, Y, Z = torch.meshgrid(*axes, indexing='ij')
    return torch.stack([X, Y, Z], -1).reshape(-1, 3), axes


@torch.no_grad()
def occupancy_frequency(model, x, points, samples, chunk, temperature=1.0, seed=0):
    """x: (1, N, 3) partial input; points: (M, 3). Returns
    freq (M,) in [0, 1]: fraction of the prior samples whose assembly contains each point,
    occ_mean (M,) bool: occupancy of the decoded prior mean,
    S: the number of samples actually drawn (samples rounded up to a multiple of chunk)."""
    from evaluate import PriorSampler
    from superflex.utils.uncertainty import hypothesis_occupancy
    P = points[None].to(x.device).float()
    sampler = PriorSampler(model, chunk, seed=seed, temperature=temperature)
    count = torch.zeros(points.shape[0], device=x.device)
    n = math.ceil(samples / chunk)
    for _ in range(n):
        count += hypothesis_occupancy(sampler(x), chunk, P)[0].float().sum(0)
    occ_mean = hypothesis_occupancy(model(x, use_mean=True), 1, P)[0, 0]
    return (count / (n * chunk)).cpu(), occ_mean.cpu(), n * chunk


@torch.no_grad()
def sample_ious(model, x, q, gt, samples, chunk, temperature=1.0, seed=1):
    """IoU of each of the prior samples against the GT occupancy at the query points q."""
    from evaluate import PriorSampler
    from superflex.utils.uncertainty import hypothesis_occupancy, iou
    sampler = PriorSampler(model, chunk, seed=seed, temperature=temperature)
    Q, G = q[None].to(x.device).float(), gt[None, None].to(x.device)
    return torch.cat([iou(hypothesis_occupancy(sampler(x), chunk, Q), G)[0].cpu()
                      for _ in range(math.ceil(samples / chunk))])


def projections(F3, axes):
    """2-D views of f on the (x, y, z) grid (y is up), each as (image with rows = y, horizontal axis, title):
    the side view takes the max over x (horizontal = z), the front view the max over z (horizontal = x)."""
    return [(F3.max(0), axes[2], 'side view (max over x)'),  # (y, z)
            (F3.max(2).T, axes[0], 'front view (max over z)')]  # (x, y) -> (y, x)


def draw(path, inp, mean_prims, grid, f, axes, res, gt_pts, title, min_f=0.05, band=(0.1, 0.9),
         views=((20, -60), (15, 30)), dpi=110):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_hypotheses import _draw_superquadrics, _scatter, _style
    cmap_p = plt.get_cmap('tab20')
    lim = float(np.percentile(np.abs(np.concatenate([inp, gt_pts if len(gt_pts) else inp])), 99.5)) * 1.15
    show = f >= min_f
    order = np.argsort(f[show])  # draw high f last
    gs, fs = grid[show][order], f[show][order]
    inb = (f >= band[0]) & (f <= band[1])
    proj = projections(f.reshape(res, res, res), axes)
    n_col, n_row = 6, len(views)
    fig = plt.figure(figsize=(3 * n_col + 0.8, 3.4 * n_row + 0.5))
    gsp = fig.add_gridspec(n_row, n_col, width_ratios=[1, 1, 1, 1, 1.5, 1], wspace=0.08, hspace=0.18)
    for r, view in enumerate(views):
        t = (lambda s: s) if r == 0 else (lambda s: '')
        ax = fig.add_subplot(gsp[r, 0], projection='3d')
        _scatter(ax, inp, s=0.5, c='k')
        _style(ax, t('input'), lim, view)
        ax = fig.add_subplot(gsp[r, 1], projection='3d')
        _draw_superquadrics(ax, mean_prims, cmap_p)
        _style(ax, t('prior mean (best guess)'), lim, view)
        ax = fig.add_subplot(gsp[r, 2], projection='3d')
        rgba = plt.get_cmap('inferno_r')(fs)
        rgba[:, 3] = 0.03 + 0.5 * fs ** 2  # rare points are faint, consensus points solid
        _scatter(ax, gs, s=2.0, c=rgba, linewidths=0)
        _style(ax, t(f'fraction of samples occupied\n(f >= {min_f:g})'), lim, view)
        ax = fig.add_subplot(gsp[r, 3], projection='3d')
        _scatter(ax, inp, s=0.2, c='k', alpha=0.15)
        if inb.any():
            _scatter(ax, grid[inb], s=2.0, c=f[inb], cmap='coolwarm', vmin=0, vmax=1, alpha=0.3, linewidths=0)
        _style(ax, t(f'ambiguous: {band[0]:g} <= f <= {band[1]:g}\n(blue rare .. red common)'), lim, view)
        img, hax, name = proj[r % 2]
        ax = fig.add_subplot(gsp[r, 4])
        im = ax.imshow(img, origin='lower', cmap='inferno_r', vmin=0, vmax=1, aspect='equal',
                       extent=(float(hax[0]), float(hax[-1]), float(axes[1][0]), float(axes[1][-1])))
        ax.set_title(name, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, shrink=0.8, ticks=[0, 0.5, 1])
        cb.ax.tick_params(labelsize=8)
        cb.set_label('fraction of samples', fontsize=8)
        ax = fig.add_subplot(gsp[r, 5], projection='3d')
        ax.patch.set_alpha(0)
        if len(gt_pts):
            _scatter(ax, gt_pts, s=0.5, c='tab:green', alpha=0.4)
        _style(ax, t('GT (inside points)'), lim, view)
    fig.suptitle(title, fontsize=10, x=0.01, ha='left')
    gsp.update(left=0, right=0.99, bottom=0.02, top=1 - 0.6 / fig.get_figheight())
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--config', default=None)
    p.add_argument('--val', required=True)
    p.add_argument('--ids', nargs='+', required=True, help='model_id prefixes')
    p.add_argument('--samples', type=int, default=100)
    p.add_argument('--chunk', type=int, default=10, help='samples decoded per forward pass')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--grid', type=int, default=48, help='grid resolution per axis')
    p.add_argument('--min-f', type=float, default=0.05)
    p.add_argument('--band', type=float, nargs=2, default=(0.1, 0.9))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    ckpt, out = os.path.abspath(a.ckpt), os.path.abspath(a.out)
    os.chdir(MHP_ROOT)
    sys.path.insert(0, os.path.join(MHP_ROOT, 'scripts'))
    from evaluate import load
    from plot_hypotheses import surface_meshes
    from superflex.data.cache import CachedShapeNet
    from superflex.utils.uncertainty import iou
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _ = load(ckpt, a.config, device)
    ds = CachedShapeNet(a.val)
    os.makedirs(out, exist_ok=True)
    summary = {'ckpt': ckpt, 'val': a.val, 'temperature': a.temperature, 'grid': a.grid, 'objects': {}}
    for mid in a.ids:
        hits = [i for i, m in enumerate(ds.model_ids) if str(m).startswith(mid)]
        if not hits:
            print(f'{mid} not in {a.val}', file=sys.stderr)
            continue
        b = ds[hits[0]]
        x = b['points'][None].to(device).float()
        q, gt = b['points_iou'].float(), b['occupancies'].bool()
        grid, axes = make_grid(q, a.grid)
        # one pass over grid + query points with the same samples, so f on both is consistent
        f_all, occ_mean_all, S = occupancy_frequency(model, x, torch.cat([grid, q]), a.samples, a.chunk,
                                                     a.temperature, a.seed)
        f, f_q = f_all[:len(grid)], f_all[len(grid):]
        occ_mean_q = occ_mean_all[len(grid):]
        ious = sample_ious(model, x, q, gt, a.samples, a.chunk, a.temperature, a.seed + 1)
        om = model(x, use_mean=True)
        mean_prims = surface_meshes(om['trans'][0], om['rotate'][0], om['scale'][0], om['shape'][0], om['tapering'][0],
                                    om['bending_k'][0], om['bending_a'][0], om['exist'][0, :, 0].cpu())
        r = {'samples': S,
             'iou_prior_mean': float(iou(occ_mean_q, gt)),
             'iou_consensus_f>=0.5': float(iou(f_q >= 0.5, gt)),
             'iou_samples_mean': float(ious.mean()), 'iou_samples_min': float(ious.min()),
             'iou_samples_max': float(ious.max()), 'iou_samples_std': float(ious.std()),
             'frac_grid_ambiguous': float(((f >= a.band[0]) & (f <= a.band[1])).float().mean()),
             'mean_f_on_gt_inside': float(f_q[gt].mean()) if gt.any() else None,
             'mean_f_on_gt_outside': float(f_q[~gt].mean()) if (~gt).any() else None}
        name = str(b['model_id'])
        summary['objects'][name] = r
        np.savez(os.path.join(out, f'{name[:8]}.npz'), grid=grid.numpy(), f=f.numpy(), res=a.grid,
                 sample_ious=ious.numpy(), query=q.numpy(), f_query=f_q.numpy(), gt=gt.numpy())
        draw(os.path.join(out, f'heatmap_{name[:8]}.png'), b['points'].numpy(), mean_prims, grid.numpy(), f.numpy(),
             [ax_.numpy() for ax_ in axes], a.grid, q[gt].numpy(),
             f'{name[:12]}: {S} samples from p(z|x), T={a.temperature:g}. prior mean IoU {r["iou_prior_mean"]:.2f}, '
             f'samples {r["iou_samples_min"]:.2f}-{r["iou_samples_max"]:.2f} (mean {r["iou_samples_mean"]:.2f}), '
             f'consensus f>=0.5 {r["iou_consensus_f>=0.5"]:.2f}',
             a.min_f, tuple(a.band))
        print(name[:8], json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    with open(os.path.join(out, 'heatmap_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    return summary


if __name__ == '__main__':
    main()
