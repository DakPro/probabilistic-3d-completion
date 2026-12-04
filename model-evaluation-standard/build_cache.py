"""Build the standard evaluation cache: one command, the same settings for everyone.

    python model-evaluation-standard/build_cache.py --shapenet /path/to/ShapeNet
        (default: --condition occluded --category chair -> data/cache/val_chair_occluded.pt)
    python model-evaluation-standard/build_cache.py --shapenet ... --condition partial --category table

Fixed settings (do not change them for results you report; they are recorded in the cache's
.json fingerprint file):
  split val (ONet split, ShapeNet/<synset>/val.lst), 1 view per object, 4096 input points,
  32,768 occupancy query points, seed 0, GT surface stored (4096 points of the complete object in
  the same frame as the input, key 'surface'; eval.py uses it for every Chamfer-based metric).

Conditions:
  occluded  published Occluded_ShapeNet (Hugging Face BlueMan6/Occluded_ShapeNet): the points that
            stay visible after 5-10 camera views with hidden-point removal and sphere/box
            occluders (25-40% visible). The files of the val objects are downloaded on first use
            (~0.4 MB each) into --occluded-root.
  partial   one random camera view with hidden-point removal (as the multi-head caches).
  topcut    the top 45-60% of the object removed.
  clean     the complete point cloud (sanity check only).

Frame: as SuperFlex's data loader (normalize: True), every object is centred on the mean of its
input points and scaled so the largest input coordinate is 0.5. Query points, occupancy,
pseudo-GT primitives and the GT surface get the same transform, so everything in one cache is in
one frame. Never take ground truth from a different cache: each cache has its own frame.

The cache is built by the team cache builder (multi-head-superflex/superflex/data/cache.py),
unchanged; only the source of the input points is swapped for 'occluded'. Requirements: the ONet
ShapeNet folders (pointcloud.npz, points.npz per object) and the pseudo-GT in
superflex_pseudo_gt/results/ (in the repo).

Check that two people built the same cache by comparing the 'fingerprint' printed at the end
(also in <out>.json): a hash of the object ids, input points, query points and occupancies.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MH = os.path.join(REPO, 'multi-head-superflex')

CATEGORIES = {'chair': '03001627', 'table': '04379243', 'car': '02958343'}  # the ones with pseudo-GT
HF_NAME = {'03001627': 'Chair', '04379243': 'Table', '02958343': 'Car'}       # Occluded_ShapeNet folders
HF_URL = 'https://huggingface.co/datasets/BlueMan6/Occluded_ShapeNet/resolve/main/{cat}/{mid}/pointcloud.npz'
STANDARD = {'split': 'val', 'views': 1, 'n_points': 4096, 'n_iou': 32768, 'seed': 0, 'surface': True}


# ----------------------------------------------------------------------------- Occluded_ShapeNet

def val_ids(shapenet, synset):
    with open(os.path.join(shapenet, synset, 'val.lst')) as f:
        return [line.strip() for line in f if line.strip()]


def occluded_file(root, synset, mid):
    return os.path.join(root, HF_NAME[synset], mid, 'pointcloud.npz')


def download_occluded(root, synset, ids, workers=16):
    """Fetch the Occluded_ShapeNet files of `ids` that are not on disk yet. Returns ids missing on HF."""
    todo = [m for m in ids if not os.path.exists(occluded_file(root, synset, m))]

    def get(mid):
        dst = occluded_file(root, synset, mid)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            urllib.request.urlretrieve(HF_URL.format(cat=HF_NAME[synset], mid=mid), dst + '.part')
            os.replace(dst + '.part', dst)
            return None
        except Exception:  # noqa: BLE001  (404: not in the upload)
            if os.path.exists(dst + '.part'):
                os.remove(dst + '.part')
            return mid

    if todo:
        print(f'downloading {len(todo)} Occluded_ShapeNet files into {root} ...', flush=True)
        with ThreadPoolExecutor(workers) as ex:
            missing = [m for m in ex.map(get, todo) if m]
    else:
        missing = []
    return missing


def use_occluded_inputs(cache_mod, root, n_points):
    """Make the team cache builder read the input points from Occluded_ShapeNet (in the raw ShapeNet
    frame, like pointcloud.npz) instead of occluding on the fly. Everything else is unchanged."""
    orig_make = cache_mod._make_dataset

    def make(cfg, split, variant):
        ds = orig_make(cfg, split, 'clean')                  # no on-the-fly occlusion
        orig_load = ds._load_pointcloud

        def load(model_path):
            _, _, unocc_p, unocc_n, pc_data = orig_load(model_path)   # complete cloud: GT surface
            cat, mid = os.path.normpath(model_path).split(os.sep)[-2:]
            d = np.load(occluded_file(root, cat, mid))
            pts, nrm = d['points'], d['normals']
            idx = np.random.choice(len(pts), n_points, replace=len(pts) < n_points)   # seeded per object
            return pts[idx], nrm[idx], unocc_p, unocc_n, pc_data

        ds._load_pointcloud = load
        ds.models = [m for m in ds.models if os.path.exists(occluded_file(root, m['category'], m['model_id']))]
        return ds

    cache_mod._make_dataset = make                          # also picked up by forked workers


# ----------------------------------------------------------------------------- fingerprint

def fingerprint(cache):
    h = hashlib.sha256()
    h.update('\n'.join(cache['model_id']).encode())
    for k in ('points', 'points_iou', 'occupancies', 'surface'):
        if k in cache['data']:
            h.update(cache['data'][k].numpy().tobytes())
    return h.hexdigest()[:16]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--shapenet', required=True, help='ONet ShapeNet root (contains 03001627/, ...)')
    p.add_argument('--condition', default='occluded', choices=['occluded', 'partial', 'topcut', 'clean'])
    p.add_argument('--category', default='chair', choices=sorted(CATEGORIES))
    p.add_argument('--occluded-root', default=os.path.join(REPO, 'data', 'Occluded_ShapeNet'),
                   help='where Occluded_ShapeNet files are (or get downloaded to)')
    p.add_argument('--no-download', action='store_true', help='only use Occluded_ShapeNet files already on disk')
    p.add_argument('--pseudo-gt', default=os.path.join(REPO, 'superflex_pseudo_gt', 'results'),
                   help='folder with the pseudo-GT train.npz / val.npz')
    p.add_argument('--out-dir', default=os.path.join(REPO, 'data', 'cache'))
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--limit', type=int, default=None, help='first N objects only (smoke test; not for results)')
    a = p.parse_args(argv)

    sys.path.insert(0, MH)
    from omegaconf import OmegaConf
    from superflex.data import cache as cache_mod

    synset = CATEGORIES[a.category]
    cfg = OmegaConf.load(os.path.join(MH, 'configs', 'multihypothesis', 'train.yaml'))
    cfg.shapenet.categories = [synset]
    cfg.shapenet.path = os.path.abspath(a.shapenet)
    cfg.shapenet.gt_val_path = os.path.join(os.path.abspath(a.pseudo_gt), 'val.npz')
    cfg.shapenet.gt_train_path = os.path.join(os.path.abspath(a.pseudo_gt), 'train.npz')

    ids = val_ids(a.shapenet, synset)
    missing_hf = []
    if a.condition == 'occluded':
        root = os.path.abspath(a.occluded_root)
        if not a.no_download:
            missing_hf = download_occluded(root, synset, ids[:a.limit] if a.limit else ids)
        use_occluded_inputs(cache_mod, root, STANDARD['n_points'])
        if missing_hf:
            print(f'WARNING: {len(missing_hf)} val objects are not in Occluded_ShapeNet on HF; they are left out')

    suffix = f'_first{a.limit}' if a.limit else ''
    out = os.path.join(a.out_dir, f"val_{a.category}_{a.condition}{suffix}.pt")
    t0 = time.time()
    c = cache_mod.build_cache(cfg, STANDARD['split'], out, views=STANDARD['views'], n_iou=STANDARD['n_iou'],
                              variant=a.condition, seed=STANDARD['seed'], workers=a.workers,
                              limit=a.limit, surface=STANDARD['surface'])
    info = {'cache': os.path.basename(out), 'condition': a.condition, 'category': a.category, 'synset': synset,
            'objects': len(c['model_id']), 'val_list_objects': len(ids), 'missing_on_hf': missing_hf,
            'settings': STANDARD, 'limit': a.limit, 'fingerprint': fingerprint(c),
            'minutes': round((time.time() - t0) / 60, 1)}
    with open(out[:-3] + '.json', 'w') as f:
        json.dump(info, f, indent=1)
    print(f"{info['cache']}: {info['objects']} objects (val list: {len(ids)}), fingerprint {info['fingerprint']}")


if __name__ == '__main__':
    main()
