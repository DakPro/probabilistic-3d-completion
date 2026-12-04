"""Uncertainty maps for GPIS resampling, for the report.

Writes, for a few objects of a cached val set (rows), to --out:
  <out>_3d.png/.pdf   team style (model-evaluation-standard/render_3d_gallery.py's meshing,
                      shading and camera): partial input | baseline
                      SuperFlex (completion 0, the native best guess) | the two completions most
                      different from it | u(x) = 1 - |2p - 1| over the K completions, painted on the
                      baseline's surface | its distance to the GT surface
  <out>_slices.png    2-D cross-sections through the object centre, side (z = const) and front
                      (x = const): u(x) of the GP field samples (inside = field < 0) and u(x) of
                      the K completions, with the scan points (blue) and the GT surface (black)
                      near the plane, and the majority-vote boundary (white line). Shows where the
                      GP is uncertain and how much of that survives SuperFlex.
  <out>.json          per object: IoU (baseline, vote), error-detection AUROC on the near-surface
                      band (as eval.py's B2), GP vs completion disagreement in unseen regions

The val cache must hold the GT surface (build_cache.py's caches do), as for eval.py.
Rows: --indices, or the objects at the 90th / 50th / 10th percentile of per-object B2 AUROC in an
eval.py results file for this cache (--pick-from), like the team gallery's high / median / low rows.

  python scripts/gpis_uncertainty_map.py --ckpt CKPT/ckpt.pt --config CKPT/config.yaml \\
      --val val_chair_occluded.pt --pick-from results/gpis_k10.json --out figs/gpis_uncertainty/occluded
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'scripts'))
import resample  # noqa: E402,F401  (puts multi-head-superflex and its scripts on sys.path)
from eval_perturb import setup_device  # noqa: E402
from resample import GpisConfig, GpisEnsemble, GpisEnsembleConfig  # noqa: E402

TEAM_DIR = os.path.join(os.path.dirname(HERE), 'model-evaluation-standard')


def team_module(name):
    """model-evaluation-standard/<name>.py as a module (eval.py: the metric code; render_3d_gallery.py:
    meshing, shading, camera). Our `superflex` is already imported, so they bind to it."""
    if TEAM_DIR not in sys.path:
        sys.path.insert(0, TEAM_DIR)
    spec = importlib.util.spec_from_file_location(f'team_{name}', os.path.join(TEAM_DIR, f'{name}.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_gpis_args(p):
    g = p.add_argument_group('gpis')
    g.add_argument('--sigma-l', type=float, default=0.02, help='long-scale amplitude (main variety knob)')
    g.add_argument('--ell-l', type=float, default=0.1, help='long-scale lengthscale')
    g.add_argument('--fit-kernel', action='store_true', help='fit sigma_l, ell_l per object (slow)')
    g.add_argument('--input-mode', default='scan+unseen', choices=['scan+unseen', 'surface'])
    g.add_argument('--no-exist', action='store_true', help='every sample uses the plain completion as mean')
    g.add_argument('--res', type=int, default=128, help='grid for marching cubes (for a +-0.55 box)')
    g.add_argument('--no-renormalise', action='store_true',
                   help="feed SuperFlex the samples in the scan's frame instead of renormalising each")


def gpis_config(a):
    return GpisEnsembleConfig(gpis=GpisConfig(sigma_l=a.sigma_l, ell_l=a.ell_l), exist=not a.no_exist,
                              res=a.res, input_mode=a.input_mode, fit_kernel=a.fit_kernel,
                              renormalise=not a.no_renormalise)


def u_of(p):
    return 1 - np.abs(2 * p - 1)


def pick(results_path, model_ids):
    """Indices (into the cache) at the 90th / 50th / 10th percentile of eval.py's per-object B2."""
    by_id = {r['model_id']: r.get('B2_auroc') for r in json.load(open(results_path))['per_object']}
    auc = np.array([np.nan if by_id.get(str(m)) is None else by_id[str(m)] for m in model_ids], float)
    ok = np.flatnonzero(~np.isnan(auc))
    order = ok[np.argsort(auc[ok])]
    sel = [order[min(len(order) - 1, int(0.9 * len(order)))], order[len(order) // 2], order[max(0, int(0.1 * len(order)))]]
    return [int(i) for i in sel], ['High AUROC', 'Median AUROC', 'Low AUROC']


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--indices', type=int, nargs='+', default=None)
    ap.add_argument('--pick-from', default=None, help='eval.py results .json for the same cache')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--err-vmax', type=float, default=0.14)
    ap.add_argument('--slice-res', type=int, default=220)
    ap.add_argument('--out', required=True, help='output prefix')
    add_gpis_args(ap)
    a = ap.parse_args(argv)

    device = setup_device()
    team = team_module('eval')
    R = team_module('render_3d_gallery')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from superflex.data.cache import CachedShapeNet
    from superflex.utils.uncertainty import hypothesis_occupancy
    from uncertainty_eval import load_model

    ds = CachedShapeNet(a.val)
    assert 'surface' in ds.data, f'{a.val} has no GT surface points: build it with build_cache.py'
    if a.indices:
        picked, labels = a.indices, [f'Idx {i}' for i in a.indices]
    elif a.pick_from:
        picked, labels = pick(a.pick_from, ds.model_ids)
    else:
        picked, labels = [0, 1, 2], ['Idx 0', 'Idx 1', 'Idx 2']
    K = a.k
    ens = GpisEnsemble(load_model(a.ckpt, 1, a.config, device), K, gpis_config(a), seed=a.seed).eval()

    cols3 = ['Partial input', 'Baseline SuperFlex\n(completion 0)', 'Most different\ncompletion',
             '2nd most different', f'Uncertainty u(x), K={K}', 'Error d(x, GT)']
    n_rows = len(picked)
    fig3 = plt.figure(figsize=(2.9 * len(cols3), 3.1 * n_rows), dpi=200)
    figs, axs = plt.subplots(n_rows, 4, figsize=(4 * 3.2, 3.3 * n_rows), squeeze=False)
    prim, unc_cmap, err_cmap = plt.get_cmap('tab20'), plt.get_cmap('plasma'), plt.get_cmap('YlOrRd')
    rows = []
    for r, (idx, lab) in enumerate(zip(picked, labels)):
        sample = ds[idx]
        x = sample['points'].to(device).float()
        q = sample['points_iou'].to(device).float()
        gt = sample['occupancies'].to(device).bool()
        y_gt = sample['surface'].to(device).float()
        out = ens(x[None])
        info = ens.last_info[0]
        out_k = {k: v for k, v in out.items() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == K}
        occ = hypothesis_occupancy(out, K, q[None])[0]                     # (K, M)
        p = occ.float().mean(0)
        wrong = ((p > 0.5) != gt)
        pred_surf, _ = team.superquadrics_to_surf_and_occ(out_k, q, team.EqualDistanceSamplerSQ(
            n_samples=256, D_eta=0.05, D_omega=0.05))
        band = (team.nearest_dist(q, y_gt) < team.B2_BAND) | (team.nearest_dist(q, pred_surf.reshape(-1, 3)) < team.B2_BAND)
        unseen = team.nearest_dist(q, x) > team.UNSEEN_DIST
        auc = team.error_auroc(wrong[band], torch.from_numpy(u_of(p.cpu().numpy())).to(device)[band])
        iou = lambda o: float((o & gt).sum() / (o | gt).sum().clamp_min(1))
        # GP field samples at the query points: variety before SuperFlex (samples 1..K-1)
        mix = getattr(ens, '_last_mix', None)
        gp_occ = (mix(q)[:, 1:] < 0).T if mix is not None else None       # (K-1, M)
        dis = lambda o, m: float(u_of(o[:, m].float().mean(0).cpu().numpy()).mean()) if m.any() else float('nan')
        rows.append({'index': idx, 'model_id': ds.model_ids[idx], 'row': lab, 'labels': info['labels'],
                     'iou_baseline': iou(occ[0]), 'iou_vote': iou(p > 0.5), 'b2_auroc_band': auc,
                     'mean_u_unseen_gp_samples': dis(gp_occ, unseen) if gp_occ is not None else None,
                     'mean_u_unseen_completions_1_to_K-1': dis(occ[1:], unseen),
                     'unseen_fraction': info['unseen_fraction'], 'box': info['box']})

        # ---- 3-D row
        lim = float(np.abs(y_gt.cpu().numpy()).max() * 1.08)
        c = 0

        def ax_next():
            nonlocal c
            ax = fig3.add_subplot(n_rows, len(cols3), r * len(cols3) + c + 1, projection='3d')
            R.setup_3d_ax(ax, cols3[c] if r == 0 else None, lim=lim)
            c += 1
            return ax

        xn = x.cpu().numpy()
        ax = ax_next()
        ax.scatter(xn[:, 0], xn[:, 1], xn[:, 2], c='#235789', s=3.0, alpha=0.9, edgecolors='none')
        ax.text2D(-0.06, 0.5, f'{lab}\n{ds.model_ids[idx][:8]}\nAUROC={auc:.2f}\nIoU base={iou(occ[0]):.2f}',
                  transform=ax.transAxes, va='center', ha='right', fontsize=9, fontweight='bold')
        inter = (occ & occ[0]).sum(1).float()
        sim = (inter / (occ | occ[0]).sum(1).float().clamp_min(1)).tolist()
        order = [0] + sorted(range(1, K), key=lambda k: sim[k])[:2]
        for k in order:
            qk, nk, _, ik = R.build_superquadric_mesh(out_k, k)
            ax = ax_next()
            R.render_shaded_mesh(ax, qk, nk, prim(ik % 20)[:, :3])
            if k:
                ax.text2D(0.5, 0.92, f'mean shape: {info["labels"][k]}', transform=ax.transAxes, ha='center', fontsize=7)
        qn, nn, cn, _ = R.build_superquadric_mesh(out_k, 0)
        probe = torch.from_numpy(cn - 0.004 * nn).to(device).float()
        p_s = hypothesis_occupancy(out, K, probe[None])[0].float().mean(0).cpu().numpy()
        R.render_shaded_mesh(ax_next(), qn, nn, unc_cmap(np.clip(u_of(p_s), 0, 1))[:, :3])
        dist = torch.cdist(torch.from_numpy(cn).to(device).float(), y_gt).min(1).values.cpu().numpy()
        R.render_shaded_mesh(ax_next(), qn, nn, err_cmap(np.clip(dist / a.err_vmax, 0, 1))[:, :3])

        # ---- 2-D slices: side (z = centre) and front (x = centre)
        ctr = y_gt.mean(0).cpu().numpy()
        n = a.slice_res
        t = np.linspace(-lim, lim, n, dtype=np.float32)
        A, B = np.meshgrid(t, t, indexing='xy')
        ygn = y_gt.cpu().numpy()
        for j, (axis, (ia, ib), name) in enumerate(((2, (0, 1), 'side, z = centre'), (0, (2, 1), 'front, x = centre'))):
            P = np.zeros((n * n, 3), np.float32)
            P[:, ia], P[:, ib], P[:, axis] = A.ravel(), B.ravel(), ctr[axis]
            Pt = torch.from_numpy(P).to(device)
            pc = hypothesis_occupancy(out, K, Pt[None])[0].float().mean(0).cpu().numpy().reshape(n, n)
            pg = (mix(Pt)[:, 1:] < 0).float().mean(1).cpu().numpy().reshape(n, n) if mix is not None else None
            near_s = np.abs(xn[:, axis] - ctr[axis]) < 0.015
            near_g = np.abs(ygn[:, axis] - ctr[axis]) < 0.006
            for h, (pp, what) in enumerate(((pg, 'GP field samples'), (pc, f'completions (K={K})'))):
                ax = axs[r, 2 * j + h]
                ax.set_xticks([]), ax.set_yticks([])
                if pp is None:
                    continue
                im = ax.imshow(u_of(pp), origin='lower', extent=(-lim, lim, -lim, lim), cmap='plasma', vmin=0, vmax=1)
                ax.contour(A, B, pc, levels=[0.5], colors='white', linewidths=0.8)
                ax.scatter(ygn[near_g, ia], ygn[near_g, ib], s=0.6, c='black', linewidths=0)
                ax.scatter(xn[near_s, ia], xn[near_s, ib], s=1.2, c='#3fa7ff', linewidths=0)
                if r == 0:
                    ax.set_title(f'u(x), {what}\n{name}', fontsize=9)
            if j == 0:
                axs[r, 0].set_ylabel(f'{lab}\n{ds.model_ids[idx][:8]}', fontsize=9)
        print(json.dumps(rows[-1]), flush=True)

    for pos, cmap, vmax, lab in ((0.67, unc_cmap, 1.0, 'Uncertainty u(x)'), (0.83, err_cmap, a.err_vmax, 'Surface error d(x, GT)')):
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.0, vmax))
        cb = fig3.colorbar(sm, cax=fig3.add_axes([pos, 0.035, 0.13, 0.018]), orientation='horizontal')
        cb.set_label(lab, fontsize=9.5)
        cb.ax.tick_params(labelsize=8.5)
    fig3.subplots_adjust(left=0.14, right=0.99, top=0.92, bottom=0.09, wspace=-0.04, hspace=0.06)
    figs.colorbar(im, ax=axs, orientation='horizontal', fraction=0.03, pad=0.03, label='u(x) = 1 - |2p - 1|')
    figs.suptitle('Uncertainty before (GP field samples) and after SuperFlex (completions). '
                  'Blue: scan points near the plane; black: GT surface; white: majority-vote boundary.', fontsize=9)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig3.savefig(f'{a.out}_3d.png', dpi=200, bbox_inches='tight')
    fig3.savefig(f'{a.out}_3d.pdf', bbox_inches='tight')
    figs.savefig(f'{a.out}_slices.png', dpi=200, bbox_inches='tight')
    with open(f'{a.out}.json', 'w') as f:
        json.dump({'val': a.val, 'k': K, 'settings': vars(a), 'gt_surface': 'cache surface', 'rows': rows}, f, indent=1)
    print(f'saved {a.out}_3d.png / _3d.pdf / _slices.png / .json')


if __name__ == '__main__':
    main()
