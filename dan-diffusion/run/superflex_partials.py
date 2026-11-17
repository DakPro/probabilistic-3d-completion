"""Run a SuperFlex checkpoint on partial clouds and save the predictions as an initial-guess npz (GPU machine).

    python -m run.superflex_partials --partials run/data/shapenet_chair/test_partials.npz \
        --ckpt-dir /path/to/checkpoints_folder --ckpt-file best.pt --out run/data/shapenet_chair/test_init.npz

`--ckpt-dir` holds SuperFlex's `config.yaml` and the checkpoint. The output is a `PredictionHandler` npz aligned with the
partials; feed it to `python -m run.complete --init-npz ...`. SuperFlex normalises each (partial) cloud by its own mean and
extent and the result is mapped back, so predictions land in the dataset frame (see model/data/superflex_bridge.py).
NOT TESTED: needs SuperFlex's compiled CUDA ops and a checkpoint, neither of which the build machine had.
"""
import argparse
import os
import sys

import numpy as np
import torch

from model.data.io import params_to_handler_arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partials", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--ckpt-file", default="best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--superflex-path", default="..", help="directory that contains the `superflex/` package")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-points", type=int, default=4096, help="points fed to SuperFlex (resampled with replacement if fewer)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.superflex_path))
    from model.data.superflex_bridge import SuperFlexInit
    init = SuperFlexInit(a.ckpt_dir, a.ckpt_file, a.device, n_points=a.n_points, seed=a.seed)

    data = np.load(a.partials, allow_pickle=True)
    partials, names = data["partials"], data["names"]
    n = len(partials) if a.limit is None else min(a.limit, len(partials))
    outs = []
    for i in range(n):
        outs.append(init(np.asarray(partials[i], dtype=np.float32)))
        print(f"{i + 1}/{n} {names[i]}: {int(outs[-1]['exist'].sum())} primitives", flush=True)
    params = {k: torch.cat([o[k] for o in outs], 0) for k in outs[0]}
    pc = np.stack([np.asarray(p, dtype=np.float32)[np.random.default_rng(i).choice(len(p), 1024, replace=len(p) < 1024)]
                   for i, p in enumerate(partials[:n])])
    np.savez_compressed(a.out, **params_to_handler_arrays(params, names[:n], pc))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
