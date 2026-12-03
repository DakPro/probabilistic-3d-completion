import os
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, os.path.join(ROOT, 'train'))  # trainer.py does `from utils import ...`

import cpu_shim  # noqa: E402

# Always: the tests build CPU tensors, which the real PVCNN CUDA kernels reject.
cpu_shim.install()

PSEUDO_GT_VAL = os.path.join(ROOT, '..', 'superflex_pseudo_gt', 'results', 'val.npz')


@pytest.fixture
def mh_cfg():
    return OmegaConf.load(os.path.join(ROOT, 'configs', 'multihypothesis', 'train.yaml'))


def make_model(cfg, K):
    from superflex.superflex import SuperFlex
    c = OmegaConf.create(OmegaConf.to_container(cfg.superflex, resolve=True))
    c.decoder.n_hypotheses = K
    return SuperFlex(c)


def pseudo_gt_batch(B=2, n_points=1024, n_iou=1024, seed=0, occlude=True):
    """A batch built from real pseudo-GT fits (Alex's val.npz), no ShapeNet needed.

    The input cloud is sampled on the GT primitive surfaces; with `occlude`, the
    half with x > 0 is dropped (and the rest resampled to n_points) to mimic a
    partial view. Occupancy is the union of GT primitive interiors (sdf < 0).
    """
    from superflex.loss.utils import parametric_to_points_extended, sdf_batch
    g = torch.Generator().manual_seed(seed)
    d = np.load(PSEUDO_GT_VAL, allow_pickle=True)
    rows = np.arange(B) * 37  # spread over objects; deterministic
    t = lambda k: torch.from_numpy(np.asarray(d[k][rows])).float()
    gt = {
        'gt_scale': t('scale'), 'gt_shape': t('exponents'), 'gt_trans': t('translation'),
        'gt_rotate': t('rotation'), 'gt_exist': t('exist'),
        'gt_tapering': t('tapering'), 'gt_bending': t('bending'),
    }
    P = gt['gt_scale'].shape[1]
    S = 256
    etas = (torch.rand(B, P, S, generator=g) - 0.5) * np.pi
    omegas = (torch.rand(B, P, S, generator=g) * 2 - 1) * np.pi
    surf = parametric_to_points_extended(
        gt['gt_trans'], gt['gt_rotate'], gt['gt_scale'], gt['gt_shape'], gt['gt_tapering'],
        gt['gt_bending'][..., 0::2], gt['gt_bending'][..., 1::2], etas, omegas)  # (B,P,S,3)
    points = []
    for b in range(B):
        pts = surf[b][gt['gt_exist'][b, :, 0] > 0.5].reshape(-1, 3)
        if occlude:
            pts = pts[pts[:, 0] <= 0]
        idx = torch.randint(0, pts.shape[0], (n_points,), generator=g)
        points.append(pts[idx])
    points = torch.stack(points)

    points_iou = (torch.rand(B, n_iou, 3, generator=g) - 0.5) * 1.1
    gt_out = {'scale': gt['gt_scale'], 'shape': gt['gt_shape'], 'rotate': gt['gt_rotate'],
              'trans': gt['gt_trans'], 'tapering': gt['gt_tapering'],
              'bending_k': gt['gt_bending'][..., 0::2], 'bending_a': gt['gt_bending'][..., 1::2]}
    sdf = sdf_batch(points_iou, gt_out)  # (B,P,M)
    sdf = sdf + (gt['gt_exist'] < 0.5).float() * 1e3
    occ = sdf.min(dim=1).values < 0

    from superflex.utils.transforms import mat2quat
    gt['gt_rotate_q'] = torch.stack([mat2quat(r) for r in gt['gt_rotate']])

    return {**gt, 'points': points, 'points_iou': points_iou, 'occupancies': occ}
