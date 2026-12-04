"""Create <object>/pointcloud_4096.npz (4096 farthest-point samples of pointcloud.npz) for ShapeNet.

Drop-in replacement for upstream superflex/data/prepare_shapenet.py, which needs torch_cluster
(no ROCm build). Uses the `fpsample` package on the CPU instead. Output format matches upstream:
np.savez(points=..., normals=...) with the dtype of the source file.

Idempotent: existing outputs are skipped; outputs are written to a temp file and renamed, so a
crash never leaves a half-written pointcloud_4096.npz.

  python prepare_fps.py --data-root data/ShapeNet
"""
import argparse
import multiprocessing as mp
import os

import fpsample
import numpy as np
from tqdm import tqdm

N_POINTS = 4096


def process(model_path):
    out_path = os.path.join(model_path, "pointcloud_4096.npz")
    if os.path.exists(out_path):
        return "skipped", model_path, ""
    src = os.path.join(model_path, "pointcloud.npz")
    if not os.path.exists(src):
        return "missing", model_path, "no pointcloud.npz"
    try:
        d = np.load(src)
        points, normals = d["points"], d["normals"]
        # bucket_fps_kdline_sampling gives the same result as exact FPS, just faster.
        idx = fpsample.bucket_fps_kdline_sampling(points.astype(np.float32), N_POINTS, h=7)
        idx = np.asarray(idx, dtype=np.int64)[:N_POINTS]
        assert idx.shape[0] == N_POINTS and len(np.unique(idx)) == N_POINTS
        tmp = out_path + ".tmp.npz"
        np.savez(tmp, points=points[idx], normals=normals[idx])
        os.replace(tmp, out_path)
        return "ok", model_path, ""
    except Exception as e:  # noqa: BLE001
        return "error", model_path, repr(e)


def gather(data_root, categories):
    cats = categories or sorted(d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)))
    paths = []
    for c in cats:
        cdir = os.path.join(data_root, c)
        paths += [os.path.join(cdir, m) for m in sorted(os.listdir(cdir)) if os.path.isdir(os.path.join(cdir, m))]
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data/ShapeNet")
    ap.add_argument("--categories", nargs="+", default=None, help="default: every category folder found")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()

    paths = gather(args.data_root, args.categories)
    print(f"{len(paths):,} objects under {os.path.abspath(args.data_root)}")
    counts = {"ok": 0, "skipped": 0, "missing": 0, "error": 0}
    errors = []
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for status, path, msg in tqdm(pool.imap_unordered(process, paths, chunksize=16), total=len(paths)):
            counts[status] += 1
            if status in ("error", "missing"):
                errors.append(f"{status}: {path} {msg}")
    print("Done. " + " ".join(f"{k}={v}" for k, v in counts.items()))
    for e in errors[:20]:
        print(e)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
