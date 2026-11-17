# dan-diffusion: deformable superquadrics for completing partial views

The diffusion model is being redesigned from scratch. The denoisers, the DDPM/DDIM code, the partial-view completion
sampler, the training and completion scripts and their configs were removed on 17 Nov 2026. What remains is the
model-independent part: geometry, the token codec, ShapeNet preparation, the SuperFlex bridge and metrics.

## Status — read this first

| Piece | State |
|---|---|
| Geometry (`sq/`): deformed implicit function, surface sampling, volume, 6D rotation | done; **implicit function agrees with SuperFlex's own `sdf_batch`** near the surface (`tests/test_vs_superflex.py`) |
| Token codec (SuperFlex params ↔ K×23 matrix, ordering, normalisation) | done, round-trip tested (parameters and surface) |
| SuperFlex bridge (`model/data/superflex_bridge.py`) | `PredictionNpzInit` (reads SuperFlex npz files) tested. **`SuperFlexInit` (runs a checkpoint) is untested**: this clone has no weights/configs and needs CUDA |
| ShapeNet data prep (`model/data/shapenet.py`, `run/prepare_shapenet.py`) | done; subset, mirror and HPR partial views verified on the real chairs; official-split token build tested |
| ShapeNet experiments | **not run**: SuperFlex outputs for ShapeNet do not exist yet (no checkpoint/GPU on the build machine) |

## Quick start on real data (ShapeNet, Occupancy-Networks layout)

`data/ShapeNet/<category_id>/<model_id>/pointcloud.npz` (100k points, y-up, already scaled so all objects share one frame) plus the
official `train/val/test.lst` per category. Everything below is run from this repo root; paths are examples.

1. **Subset and partial views** (CPU, seconds). Picks a deterministic subset of the official splits, writes a symlink mirror
   that SuperFlex can read, and makes single-view partial clouds (hidden point removal) of the test objects:
   `python -m run.prepare_shapenet --root ../data/ShapeNet --category chair --n-train 300 --n-val 30 --n-test 40 --out run/data/shapenet_chair`
   (`--n-train -1` = the whole official split, 4745 chairs). Outputs: `run/data/shapenet_chair/shapenet/` (mirror), `subset.json`,
   `test_partials.npz` (`partials`, `gt` (B,2048,3), `names`, `cameras`).
2. **SuperFlex on the training objects** (needs a checkpoint + CUDA, not available on the build machine). Copy
   `run/configs/superflex_save_npz.yaml` to SuperFlex's `configs/evaluate/save_npz.yaml`, point `shapenet.path` at the mirror, then for each
   split run `python -m superflex.evaluate.to_npz dataloader.split=train` (and `val`, `test`). Optionally refine with `superflex/evaluate/optimize.py`
   (1000-iteration test-time optimisation; it needs `normalize: false` and `load_occupancy: true`, and reads/writes `data/output_npz/...`).
   Each run gives a `PredictionHandler` npz in the dataset frame.
3. **Token dataset** with the official splits (fits normalisation on train only, prints a deformation report):
   `python -m model.data.build_tokens --pred chair=<...>/shapenet_train.npz --val-pred chair=<...>/shapenet_val.npz --test-pred chair=<...>/shapenet_test.npz --out run/data/tokens_chair.npz`
   Check `share_any_deform` in the report: if almost no primitive is tapered/bent, the 8 extra channels have nothing to learn.
Status of this path: steps 1 and 3 are tested (on a fake tree in `model/tests`, and step 1 on the real chairs). Step 2 is **untested**: no SuperFlex
checkpoint, no configs and no CUDA were available, and `superflex_save_npz.yaml` is a template reconstructed from the SuperFlex source.
`run/superflex_partials.py` (SuperFlex on `test_partials.npz`, GPU) is also untested.
SuperFlex was trained on the ShapeNet train split, so its fits on training objects are in-distribution; only the test split is fair for evaluation.

## The object matrix (23 channels per slot, K = 16 slots)

`[t(3) | r6(6) | log a(3) | eps(2) | tau(2) | b_z(2) b_x(2) b_y(2) | e(1)]`

* Rotation as the continuous 6D representation; sizes in log space; empty slots are zero rows with `e = -1`; slots ordered by
  decreasing closed-form volume (best ordering in DoS). All channels but `e` are standardised on existing training slots.
* **Bending as a 2-vector per axis**, `b = k·s_axis·(cos α, sin α)` instead of raw `(k, α)` (our choice, not from either paper):
  α is periodic and undefined at k≈0, and k·s_axis is size-independent. Decoding clamps k below SuperFlex's `1/min_radius`
  bound and snaps tiny taper/bend to exactly zero (the rigid sub-case).
* Tokens live in the **dataset frame**, not an object-normalised frame, so a partial cloud can be used as is at inference.
  Therefore all training objects must share one normalisation (ShapeNet's is fine).

## Not done

* No denoiser, diffusion process, training script or completion sampler (removed; to be redesigned).
* No canonicalisation of the remaining superquadric symmetries (axis relabelling, 90° rotations, sign flips) beyond volume
  ordering and the 6D rotation.
* `model/eval/` has Chamfer, F-score, one-sided distances and TMD only (no 1-NNA/COV).

## Layout and tests

```
dan-diffusion/
  model/                 library code, imported as `model.<pkg>`
    sq/                  geometry and 23-D token codec
    data/                IO, random test primitives, partial views, token builder, SuperFlex bridge and wrapper
    eval/                metrics (Chamfer, F-score, one-sided, TMD)
    tests/               pytest suite
  run/                   scripts, run from the repo root as `python -m run.<name>`
    prepare_shapenet.py  superflex_partials.py
    configs/             superflex_save_npz.yaml (template)
    data/                generated datasets and token files (gitignored)
  (superflex/ is the SuperFlex clone, next to this repo: ../superflex)
```

`python -m pytest model/tests` (about 3 s on CPU). The SuperFlex cross-check extracts `sdf_batch` from `superflex/loss/utils.py`, because
that module as a whole needs SuperFlex's compiled Cython sampler.
