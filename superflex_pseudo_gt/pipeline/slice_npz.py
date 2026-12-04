"""Slice a to_npz output (one category+split) into per-shard npz files matching the shard .lst files.

  python slice_npz.py <full_npz> <split> <shard_root_prefix> <out_prefix> <n_shards> <cat>

writes <out_prefix>_s<k>/shapenet_<split>.npz for k in range(n_shards), each holding the rows whose names are
listed in <shard_root_prefix>_s<k>/<cat>/<split>.lst, in that order (optimize.py asserts the order).
"""
import os
import sys

import numpy as np

full_npz, split, shard_prefix, out_prefix, n, cat = sys.argv[1:7]
d = np.load(full_npz, allow_pickle=True)
names = np.asarray(d["names"]).astype(str)
pos = {nm: i for i, nm in enumerate(names)}
n_obj = len(names)
for k in range(int(n)):
    with open(f"{shard_prefix}_s{k}/{cat}/{split}.lst") as f:
        ids = [l.strip() for l in f if l.strip()]
    idx = np.array([pos[i] for i in ids])
    out_dir = f"{out_prefix}_s{k}"
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"shapenet_{split}.npz")
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, **{key: (d[key][idx] if d[key].shape[:1] == (n_obj,) else d[key]) for key in d.files})
    os.replace(tmp, out)
print(f"sliced {n_obj} objects into {n} shards")
