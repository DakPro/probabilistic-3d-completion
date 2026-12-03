"""Precomputed ShapeNet training/validation caches.

All per-sample CPU work in ShapeNet.__getitem__ (reading the npz files, augmentation,
occlusion, normalisation, point sampling, GT transformation) is independent of the
model, so it can be done once, offline, on a CPU-only runtime. This module

  * builds a cache by running the *unchanged* dataset code V times per object with
    seeded randomness (so the augmentation distribution is exactly upstream's, just
    pre-drawn), keeping only what training/evaluation reads, and
  * serves it from RAM via `CachedShapeNet`, which returns view `epoch % V`.

Usage (from multi-head-superflex/):
  python -m superflex.data.cache --split train --views 5 --out /content/cache/train_chair.pt
  python -m superflex.data.cache --split val --variant partial --out /content/cache/val_chair_partial.pt
  python -m superflex.data.cache --split val --variant clean   --out /content/cache/val_chair_clean.pt
"""
import argparse
import os
import random
import time
from multiprocessing import Pool

import numpy as np
import torch
from torch.utils.data import Dataset

GT_KEYS = ('gt_scale', 'gt_shape', 'gt_trans', 'gt_rotate', 'gt_rotate_q',
           'gt_exist', 'gt_tapering', 'gt_bending')
FORMAT_VERSION = 1

_DS = None  # per-worker dataset (set by _init_worker)
_ARGS = None


def _make_dataset(cfg, split, variant):
    from superflex.data.dataloader import ShapeNet
    ds = ShapeNet(split, cfg)
    if variant == 'partial':
        # Every object seen from one random camera (hidden point removal), the
        # single-view setting the project is about. Same phi band as training.
        from superflex.data.transform import Compose
        from superflex.data.transform_occlusions import HRPOcclusion
        ds.transform_occlusions = Compose([HRPOcclusion(p=1.0, phi_range=(np.pi / 4, 3 * np.pi / 4))])
    elif variant == 'topcut':
        # Everything above a random 45-60% of the object's height removed (chair
        # back, armrests): a deliberately ambiguous completion for multi-hypothesis
        # experiments. Cut before normalisation, so the frame doesn't leak the height.
        from superflex.data.transform import Compose
        from superflex.data.transform_occlusions import TopCut
        ds.transform_occlusions = Compose([TopCut(p=1.0, axis=1, frac_range=(0.45, 0.6))])
    elif variant == 'clean':
        ds.transform_occlusions = None
    return ds


def _init_worker(cfg, split, variant, args):
    global _DS, _ARGS
    _DS = _make_dataset(cfg, split, variant)
    _ARGS = args


def _seed(*parts):
    s = hash(tuple(parts)) % (2 ** 32)
    random.seed(s)
    np.random.seed(s)
    return s


def _build_object(idx):
    """Return {key: np.ndarray with leading view dim} for one object, or None."""
    views = []
    for v in range(_ARGS['views']):
        s = _seed(_ARGS['seed'], idx, v)
        item = _DS[idx]
        if 'points_iou' not in item or 'gt_scale' not in item:
            return idx, None
        rng = np.random.default_rng(s)
        M = item['points_iou'].shape[0]
        n = min(_ARGS['n_iou'], M)
        sel = np.sort(rng.choice(M, n, replace=False)) if n < M else np.arange(M)
        rec = {
            'points': item['points'].numpy().astype(np.float16),
            'points_iou': item['points_iou'].numpy()[sel].astype(np.float16),
            'occupancies': item['occupancies'].numpy()[sel].astype(bool),
        }
        if _ARGS.get('surface'):
            # 4096 points on the complete GT surface, in the same (normalised) frame as the input.
            # The team evaluation (model-evaluation-standard/eval.py) uses them for Chamfer distances.
            rec['surface'] = item['unoccluded_points'].numpy().astype(np.float16)
        for k in GT_KEYS:
            rec[k] = item[k].numpy().astype(np.float32)
        views.append(rec)
    out = {k: np.stack([r[k] for r in views]) for k in views[0]}
    out['model_id'] = str(_DS.models[idx]['model_id'])
    out['category'] = str(_DS.models[idx]['category'])
    return idx, out


def build_cache(cfg, split, out_path, views=1, n_iou=4096, variant='default', seed=0,
                workers=None, limit=None, log_every=200, surface=False):
    """Build and save a cache. variant: 'default' (upstream transforms for the split),
    'partial' (HPR single view, p=1), 'topcut' (top 40-55% removed), or 'clean' (no occlusion).
    surface: also store 4096 GT surface points per view (key 'surface'). The other keys are
    unchanged, so a cache rebuilt with surface=True holds the same inputs and query points."""
    ds = _make_dataset(cfg, split, variant)
    idxs = list(range(len(ds)))[:limit]
    args = {'views': views, 'n_iou': n_iou, 'seed': seed, 'surface': surface}
    workers = workers or os.cpu_count() or 1
    print(f"building {split}/{variant}: {len(idxs)} objects x {views} views, n_iou={n_iou}, workers={workers}")
    t0 = time.time()
    recs, skipped = {}, []
    if workers == 1:
        _init_worker(cfg, split, variant, args)
        it = map(_build_object, idxs)
    else:
        pool = Pool(workers, initializer=_init_worker, initargs=(cfg, split, variant, args))
        it = pool.imap_unordered(_build_object, idxs, chunksize=4)
    for n_done, (idx, rec) in enumerate(it, 1):
        if rec is None:
            skipped.append(idx)
        else:
            recs[idx] = rec
        if n_done % log_every == 0:
            el = time.time() - t0
            print(f"  {n_done}/{len(idxs)}  {el / 60:.1f} min  (eta {el / n_done * (len(idxs) - n_done) / 60:.1f} min)", flush=True)
    if workers != 1:
        pool.close(); pool.join()
    order = sorted(recs)
    data = {k: torch.from_numpy(np.stack([recs[i][k] for i in order]))
            for k in recs[order[0]] if k not in ('model_id', 'category')}
    cache = {
        'format_version': FORMAT_VERSION, 'split': split, 'variant': variant,
        'views': views, 'n_iou': n_iou, 'seed': seed,
        'model_id': [recs[i]['model_id'] for i in order],
        'category': [recs[i]['category'] for i in order],
        'data': data,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(cache, out_path)
    mb = os.path.getsize(out_path) / 2 ** 20
    print(f"saved {out_path}: {len(order)} objects ({len(skipped)} skipped: no GT/occupancy), "
          f"{mb:.0f} MB, {(time.time() - t0) / 60:.1f} min")
    return cache


class CachedShapeNet(Dataset):
    """Serves a cache built by `build_cache`. Call set_epoch(e) to move to view e % V."""

    def __init__(self, path, categories=None):
        c = torch.load(path, map_location='cpu', weights_only=False)
        assert c.get('format_version') == FORMAT_VERSION, f"{path}: unknown cache format"
        keep = [i for i, cat in enumerate(c['category']) if categories is None or cat in categories]
        self.data = {k: v[keep] for k, v in c['data'].items()}
        self.model_ids = [c['model_id'][i] for i in keep]
        self.categories = [c['category'][i] for i in keep]
        self.views = c['views']
        self.meta = {k: c[k] for k in ('split', 'variant', 'views', 'n_iou', 'seed')}
        self.epoch = 0
        print(f"CachedShapeNet {path}: {len(self)} objects, {self.views} views, variant={self.meta['variant']}")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.model_ids)

    def __getitem__(self, i):
        v = self.epoch % self.views
        out = {k: t[i, v] for k, t in self.data.items()}
        out['points'] = out['points'].float()
        out['points_iou'] = out['points_iou'].float()
        if 'surface' in out:
            out['surface'] = out['surface'].float()
        out['model_id'] = self.model_ids[i]
        return out


class MixedCachedShapeNet(Dataset):
    """Concatenation of several caches (e.g. HPR-partial + top-cut views), one epoch =
    every object of every cache. set_epoch is forwarded to each part."""

    def __init__(self, paths, categories=None):
        self.parts = [CachedShapeNet(p, categories) for p in paths]
        self.offsets = np.cumsum([0] + [len(p) for p in self.parts])

    def set_epoch(self, epoch):
        for p in self.parts:
            p.set_epoch(epoch)

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        j = int(np.searchsorted(self.offsets, i, side='right') - 1)
        return self.parts[j][i - int(self.offsets[j])]


def main():
    from omegaconf import OmegaConf
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default='configs/multihypothesis/train.yaml')
    p.add_argument('--split', required=True, choices=['train', 'val'])
    p.add_argument('--variant', default='default', choices=['default', 'partial', 'topcut', 'clean'])
    p.add_argument('--categories', nargs='+', default=['03001627'])
    p.add_argument('--shapenet-path', default=None, help='override shapenet.path (e.g. the Drive copy)')
    p.add_argument('--views', type=int, default=None, help='default: 5 for train, 1 for val')
    p.add_argument('--n-iou', type=int, default=None, help='default: 4096 train, 32768 val')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--limit', type=int, default=None, help='only the first N objects (smoke test)')
    p.add_argument('--surface', action='store_true', help='also store 4096 GT surface points (for model-evaluation-standard/eval.py)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    cfg = OmegaConf.load(a.config)
    cfg.shapenet.categories = a.categories
    if a.shapenet_path:
        cfg.shapenet.path = a.shapenet_path
    views = a.views or (5 if a.split == 'train' else 1)
    n_iou = a.n_iou or (4096 if a.split == 'train' else 32768)
    build_cache(cfg, a.split, a.out, views=views, n_iou=n_iou, variant=a.variant,
                seed=a.seed, workers=a.workers, limit=a.limit, surface=a.surface)


if __name__ == '__main__':
    main()
