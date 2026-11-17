"""Create a synthetic stand-in for the ShapeNet -> SuperFlex data, in SuperFlex's npz format.

Writes into --out:
    chairs_train.npz    ground-truth primitives for n training objects (feed to data.build_tokens)
    test_partials.npz   partial single-view clouds + complete GT clouds for the test objects
    test_init.npz       simulated "SuperFlex on the partial view" predictions (stand-in initial guess)
"""
import argparse
import os

import numpy as np
import torch

from model.data.io import params_to_handler_arrays
from model.data.partial import random_partial_view
from model.data.synthetic import generate_params, simulate_partial_init
from model.sq.geometry import decode_points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="run/data/synthetic")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-train", action="store_true", help="only (re)write the test files")
    ap.add_argument("--init-trans-noise", type=float, default=0.01, help="position error of the simulated initial guess")
    ap.add_argument("--init-scale-noise", type=float, default=0.05, help="log-size error of the simulated initial guess")
    ap.add_argument("--init-min-points", type=int, default=20, help="observed points needed for a primitive to be found")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if not a.skip_train:
        tr = generate_params(a.n, a.P, seed=a.seed)
        names = [f"train_{i:05d}" for i in range(a.n)]
        arr = params_to_handler_arrays(tr, names, np.zeros((a.n, 1, 3), np.float32))
        np.savez_compressed(os.path.join(a.out, "chairs_train.npz"), **arr)
        print(f"train: {a.n} objects, mean primitives {tr['exist'].sum(1).float().mean():.2f}")

    te = generate_params(a.n_test, a.P, seed=a.seed + 1000)
    rng = np.random.default_rng(a.seed + 7)
    gt = decode_points(te, n_points=2048).numpy()
    partials, inits, cams = [], [], []
    for i in range(a.n_test):
        part, cam = random_partial_view(gt[i], rng)
        partials.append(part.astype(np.float32)); cams.append(cam)
        p_i = {k: v[i:i + 1] for k, v in te.items()}
        inits.append(simulate_partial_init(p_i, part, rng, a.init_min_points, a.init_trans_noise, a.init_scale_noise))
    tnames = [f"test_{i:04d}" for i in range(a.n_test)]
    po = np.empty(a.n_test, dtype=object)
    for i, p in enumerate(partials):
        po[i] = p
    np.savez_compressed(os.path.join(a.out, "test_partials.npz"), partials=po, gt=gt, names=np.array(tnames),
                        cameras=np.array(cams))
    init = {k: torch.cat([p[k] for p in inits], 0) for k in inits[0]}
    pc = np.stack([p[rng.choice(len(p), 1024)] for p in partials])
    np.savez_compressed(os.path.join(a.out, "test_init.npz"), **params_to_handler_arrays(init, tnames, pc))
    frac = np.mean([len(p) / 2048 for p in partials])
    print(f"test: {a.n_test} objects, mean visible fraction {frac:.2f}, "
          f"primitives GT {te['exist'].sum(1).float().mean():.1f} -> init {init['exist'].sum(1).float().mean():.1f}")


if __name__ == "__main__":
    main()
