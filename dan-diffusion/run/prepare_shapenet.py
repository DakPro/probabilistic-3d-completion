"""Prepare a ShapeNet subset for the real-data pipeline (no SuperFlex needed for this step).

    python -m run.prepare_shapenet --root /path/to/data/ShapeNet --category chair \
        --n-train 300 --n-val 30 --n-test 40 --out run/data/shapenet_chair

Writes into --out:
    shapenet/<category_id>/    symlinked model dirs + subset train/val/test.lst: point SuperFlex's `shapenet.path` here
    subset.json                the chosen model ids per split
    test_partials.npz          single-view partial clouds (hidden point removal) of the test split, the complete
                               2048-point ground truth, names and camera positions: the input of `run.complete`
    val_partials.npz           same for the val split (only with --n-val-partials > 0)
Run SuperFlex on the mirror (train split -> training tokens) and on the partials (-> initial guesses), see README.
"""
import argparse
import json
import os

import numpy as np

from model.data.partial import random_partial_view
from model.data.shapenet import category_id, load_cloud, select_subset, write_mirror

HPR_POINTS = 20000  # hidden point removal runs on a subsample of the 100k cloud (convex hull cost)


def make_partials(root: str, category: str, ids, seed: int, n_partial: int, n_gt: int, min_visible: int,
                  up_axis: int = 1):
    rng = np.random.default_rng(seed)
    partials, gt, cams, frac = [], [], [], []
    for m in ids:
        full = load_cloud(root, category, m)
        dense = full[rng.choice(len(full), min(HPR_POINTS, len(full)), replace=False)]
        vis, cam = random_partial_view(dense, rng, up_axis=up_axis, min_points=min_visible)
        frac.append(len(vis) / len(dense))
        vis = vis[rng.choice(len(vis), n_partial, replace=len(vis) < n_partial)]
        partials.append(vis.astype(np.float32))
        gt.append(full[rng.choice(len(full), n_gt, replace=False)])
        cams.append(cam)
    po = np.empty(len(ids), dtype=object)
    for i, p in enumerate(partials):
        po[i] = p
    return {"partials": po, "gt": np.stack(gt).astype(np.float32), "names": np.array(ids),
            "cameras": np.array(cams, dtype=np.float32)}, float(np.mean(frac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="ShapeNet root holding <category_id>/<model_id>/pointcloud.npz")
    ap.add_argument("--category", default="chair", help="name or synset id")
    ap.add_argument("--n-train", type=int, default=300, help="-1 = whole official split")
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--n-val-partials", type=int, default=0, help="also write partial views for this many val objects")
    ap.add_argument("--out", default="run/data/shapenet_chair")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partial-points", type=int, default=2048)
    ap.add_argument("--gt-points", type=int, default=2048)
    ap.add_argument("--min-visible", type=int, default=500, help="HPR views with fewer points are re-drawn")
    a = ap.parse_args()

    cid = category_id(a.category)
    lim = lambda n: None if n < 0 else n
    subset = select_subset(a.root, cid, {"train": lim(a.n_train), "val": lim(a.n_val), "test": lim(a.n_test)}, a.seed)
    os.makedirs(a.out, exist_ok=True)
    mirror = os.path.join(a.out, "shapenet")
    write_mirror(a.root, mirror, cid, subset)
    json.dump({"root": os.path.abspath(a.root), "category": cid, "seed": a.seed, **subset},
              open(os.path.join(a.out, "subset.json"), "w"), indent=1)
    print(f"subset {cid}: " + ", ".join(f"{s}={len(v)}" for s, v in subset.items()) + f"  mirror: {mirror}")

    jobs = [("test", subset["test"])]
    if a.n_val_partials > 0:
        jobs.append(("val", subset["val"][:a.n_val_partials]))
    for split, ids in jobs:
        data, frac = make_partials(a.root, cid, ids, a.seed + 7, a.partial_points, a.gt_points, a.min_visible)
        np.savez_compressed(os.path.join(a.out, f"{split}_partials.npz"), **data)
        ext = np.abs(data["gt"]).max(axis=(1, 2))
        print(f"{split}_partials.npz: {len(ids)} objects, mean visible fraction {frac:.2f}, "
              f"max |coord| of GT {ext.min():.2f}..{ext.max():.2f}")


if __name__ == "__main__":
    main()
