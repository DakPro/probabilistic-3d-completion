"""Render the K completions of a multi-hypothesis SuperFlex model, with probabilities.

One PNG per object. Panels, left to right:
  input (partial point cloud) | hypothesis 1..K, sorted by probability, titled with
  pi_k and its IoU | where the hypotheses disagree (query points with 0 < p(x) < 1,
  coloured by p(x)) | pseudo-GT primitives.
Primitives are drawn as shaded superquadric surfaces (tapering/bending included),
one colour per primitive.

Objects are chosen as the --top N with the largest disagreement plus --random N
others (fixed seed), so the figures aren't cherry-picked only.

  python scripts/plot_hypotheses.py --ckpt RUN/epoch_10.pt --k 3 \
      --val data/cache/val_chair_topcut.pt --top 8 --random 8 --out /content/plots/e4
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def surface_meshes(trans, rotate, scale, shape, tapering, bending_k, bending_a, exist, n_eta=20, n_omega=32):
    """Superquadric surfaces (with tapering/bending) of the existing primitives of ONE
    object, each as a regular (n_eta, n_omega, 3) grid over the parametric domain."""
    from superflex.loss.utils import parametric_to_points_extended
    P = scale.shape[0]
    eta = torch.linspace(-np.pi / 2, np.pi / 2, n_eta)
    omega = torch.linspace(-np.pi, np.pi, n_omega)
    E, O = torch.meshgrid(eta, omega, indexing='ij')
    etas = E.reshape(1, 1, -1).expand(1, P, -1).contiguous()
    omegas = O.reshape(1, 1, -1).expand(1, P, -1).contiguous()
    f = lambda t: t[None].float().cpu()
    surf = parametric_to_points_extended(f(trans), f(rotate), f(scale), f(shape), f(tapering),
                                         f(bending_k), f(bending_a), etas, omegas)[0]  # (P, n_eta*n_omega, 3)
    keep = torch.as_tensor(exist).cpu() > 0.5
    keep[int(torch.as_tensor(exist).argmax())] = True  # always show at least the most likely primitive
    return [surf[i].reshape(n_eta, n_omega, 3).numpy() for i in range(P) if keep[i]]


def _yup(pts):
    # data is y-up; matplotlib 3D is z-up: plot (x, z, y)
    return pts[..., [0, 2, 1]]


def _scatter(ax, pts, **kw):
    q = _yup(pts)
    ax.scatter(q[:, 0], q[:, 1], q[:, 2], **kw)


def _draw_superquadrics(ax, meshes, cmap, alpha=0.9):
    """All primitives' quads in ONE Poly3DCollection (correct depth sorting across
    primitives), one colour per primitive, Lambert-shaded."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    faces, colors = [], []
    for i, m in enumerate(meshes):
        g = _yup(m)
        quads = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], axis=2).reshape(-1, 4, 3)
        nrm = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        shade = 0.45 + 0.55 * np.abs(nrm @ light)
        base = np.array(cmap(i % 20)[:3])
        faces.append(quads)
        colors.append(np.concatenate([shade[:, None] * base, np.full((len(quads), 1), alpha)], axis=1))
    if faces:
        ax.add_collection3d(Poly3DCollection(np.concatenate(faces), facecolors=np.concatenate(colors),
                                             edgecolors='none', linewidths=0))


def _style(ax, title, lim, view=(20, -60)):
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()


def render_object(path, inp, hyps, probs, ious, unc_pts, unc_p, gt_prims, name, views=((20, -60),), dpi=110,
                  title=None):
    """One row per camera view: input | hypotheses sorted by probability | disagreement | pseudo-GT."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('tab20')
    K = len(hyps)
    n_col, n_row = K + 3, len(views)
    fig = plt.figure(figsize=(3 * n_col, 3.4 * n_row + (0.5 if title else 0.4)))
    allp = np.concatenate([inp] + [m.reshape(-1, 3) for h in hyps for m in h] + [m.reshape(-1, 3) for m in gt_prims])
    lim = float(np.percentile(np.abs(allp), 99.5)) * 1.1
    for r, view in enumerate(views):
        t = (lambda s: s) if r == 0 else (lambda s: '')
        ax = fig.add_subplot(n_row, n_col, r * n_col + 1, projection='3d')
        _scatter(ax, inp, s=0.5, c='k')
        _style(ax, t(f'input\n{name[:12]}'), lim, view)
        for j, k in enumerate(np.argsort(-probs)):
            ax = fig.add_subplot(n_row, n_col, r * n_col + j + 2, projection='3d')
            _draw_superquadrics(ax, hyps[k], cmap)
            _style(ax, t(f'hypothesis {k}: p={probs[k]:.2f}' + ('' if ious is None else f'\nIoU={ious[k]:.2f}')), lim, view)
        ax = fig.add_subplot(n_row, n_col, r * n_col + K + 2, projection='3d')
        if len(unc_pts):
            _scatter(ax, unc_pts, s=1.0, c=unc_p, cmap='coolwarm', vmin=0, vmax=1)
        _scatter(ax, inp, s=0.2, c='k', alpha=0.2)
        _style(ax, t('disagreement\n(blue p~0 .. red p~1)'), lim, view)
        ax = fig.add_subplot(n_row, n_col, r * n_col + K + 3, projection='3d')
        _draw_superquadrics(ax, gt_prims, cmap)
        _style(ax, t('pseudo-GT' if len(gt_prims) else ''), lim, view)
    if title:
        fig.suptitle(title, fontsize=10, x=0.01, ha='left')
    top = 1 - (0.55 if title else 0.45) / fig.get_figheight()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=top, wspace=0, hspace=0.05)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


@torch.no_grad()
def predict_object(model, b, K, n_query, device, refine=None):
    """Run the model on ONE cached sample; return everything render_object needs.
    refine: optional superflex.tto.PartialRefiner applied to the hypotheses first."""
    from superflex.utils.uncertainty import hypothesis_occupancy, iou
    x = b['points'][None].to(device).float()
    out = model(x)
    if 'score_logits' not in out:  # K=1 (original SuperFlex): a single hypothesis with p=1
        out['score_logits'] = torch.zeros(1, 1, device=x.device)
    if refine is not None:
        out, _ = refine(out, x, K)
    probs = torch.softmax(out['score_logits'][0].float(), 0).cpu().numpy()
    q = b['points_iou'][None].to(device).float()[:, :n_query]
    gt = b['occupancies'][None].to(device).bool()[:, :n_query]
    occ = hypothesis_occupancy(out, K, q)
    ious = iou(occ, gt[:, None])[0].cpu().numpy()
    pocc = (torch.from_numpy(probs).to(device)[:, None] * occ[0].float()).sum(0)
    um = (pocc > 0) & (pocc < 1)
    hyps = [surface_meshes(out['trans'][k], out['rotate'][k], out['scale'][k], out['shape'][k],
                           out['tapering'][k], out['bending_k'][k], out['bending_a'][k],
                           out['exist'][k, :, 0].cpu()) for k in range(K)]
    gb = b['gt_bending']
    gt_prims = surface_meshes(b['gt_trans'], b['gt_rotate'], b['gt_scale'], b['gt_shape'], b['gt_tapering'],
                              gb[..., 0::2], gb[..., 1::2], b['gt_exist'][:, 0])
    return dict(inp=b['points'].numpy(), hyps=hyps, probs=probs, ious=ious, unc_pts=q[0][um].cpu().numpy(),
                unc_p=pocc[um].cpu().numpy(), gt_prims=gt_prims, name=str(b['model_id']))


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--val', required=True)
    p.add_argument('--config', default=os.path.join(ROOT, 'configs/multihypothesis/train.yaml'))
    p.add_argument('--top', type=int, default=8)
    p.add_argument('--random', type=int, default=8)
    p.add_argument('--ids', nargs='*', default=None, help='also render these model_ids (e.g. to compare runs on the same objects)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n-query', type=int, default=8192)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    from torch.utils.data import DataLoader, Subset
    from superflex.data.cache import CachedShapeNet
    from superflex.utils.uncertainty import hypothesis_occupancy, pairwise_disagreement
    from uncertainty_eval import load_model

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(a.ckpt, a.k, a.config, device)
    ds = CachedShapeNet(a.val)
    K = a.k

    # Pass 1: disagreement for every object, to choose what to render.
    dis = []
    for batch in DataLoader(ds, batch_size=16, shuffle=False, num_workers=0):
        out = model(batch['points'].to(device).float())
        q = batch['points_iou'].to(device).float()[:, :a.n_query]
        dis.append(pairwise_disagreement(hypothesis_occupancy(out, K, q)).cpu())
    dis = torch.cat(dis).numpy()
    order = np.argsort(-dis)
    chosen = list(order[:a.top])
    rest = np.setdiff1d(np.arange(len(ds)), chosen)
    rng = np.random.default_rng(a.seed)
    chosen += list(rng.choice(rest, size=min(a.random, len(rest)), replace=False))
    tags = ['top'] * min(a.top, len(order)) + ['random'] * (len(chosen) - min(a.top, len(order)))
    for mid in a.ids or []:
        hits = [i for i, m in enumerate(ds.model_ids) if m.startswith(mid)]
        if hits and hits[0] not in chosen:
            chosen.append(hits[0]); tags.append('id')

    os.makedirs(a.out, exist_ok=True)
    index = []
    for rank, (i, tag) in enumerate(zip(chosen, tags)):
        r = predict_object(model, ds[int(i)], K, a.n_query, device)
        probs, ious, name = r['probs'], r['ious'], r['name']
        fn = os.path.join(a.out, f'{rank:02d}_{tag}_{name}.png')
        render_object(fn, **r)
        index.append({'file': os.path.basename(fn), 'model_id': name, 'tag': tag,
                      'disagreement': float(dis[i]), 'probs': probs.tolist(), 'ious': ious.tolist()})
        print(f'{fn}  disagreement={dis[i]:.3f}  p={np.round(probs, 2).tolist()}  iou={np.round(ious, 2).tolist()}', flush=True)
    with open(os.path.join(a.out, 'index.json'), 'w') as f:
        json.dump({'ckpt': a.ckpt, 'val': a.val, 'mean_disagreement': float(dis.mean()), 'objects': index}, f, indent=1)


if __name__ == '__main__':
    main()
