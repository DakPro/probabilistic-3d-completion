# model-evaluation-standard

The shared evaluation script: every approach is scored by `eval.py` on the same objects, inputs
and settings. Each approach adds a sampler class to `samplers.py` that loads its checkpoint and
returns K completions as superquadric parameters.

```
python model-evaluation-standard/build_cache.py --shapenet /path/to/ShapeNet    # once
python model-evaluation-standard/eval.py --model head-latent --ckpt CKPT --config CFG \
    --partial_cache data/cache/val_chair_occluded.pt --K 10 --out results_k10.json
python model-evaluation-standard/compare_results.py results_a.json results_b.json
```

`--sampler_args` passes extra keyword arguments to the sampler as a JSON dict, for ablations
without editing code, e.g. `--sampler_args '{"sigma_l": 0.002, "exist": false}'` for
`resampling-gpis` or `'{"mean_first": false}'` for `head-latent`. The values are saved in the
output's `settings`.

| `--model` | Approach | Notes |
|---|---|---|
| `multi-head` | Multi-hypothesis SuperFlex (`multi-head-superflex/`) | `--K` must equal the checkpoint's K (3); the best guess is the top-scoring hypothesis. Also loads K=1 checkpoints trained there (robust, K=1 fine-tuned) |
| `latent` | Latent variable with a learned prior (`ben-latent-variable/`) | `--sampler_args '{"temperature": 3, "mean_first": true}'`: completion 0 is the prior mean (the best guess) |
| `head-latent` | CVAE with z at the heads (`latent-variable-superflex/`) | completion 0 is the prior mean unless `mean_first` is false |
| `resampling-gpis` | GPIS resampling around robust SuperFlex (`resampling-superflex/`) | training-free |
| `diffusion` | Point-cloud-conditioned diffusion, R2 resampler U-Net (`diffusion-approaches/pointcloud-conditioned-diffusion/`) | checkpoint on Drive: `mvp-cache/pccd/runs/chair_20ep_bs16_resampler_b32/ema_4160.pt` + its `config.yaml`. Defaults to guidance 1.5 with SDEdit t0 0.3 (best e20 setting); `--sampler_args '{"t0": null}'` samples from noise. Best guess: lowest scan-to-prediction UCD |
| `deterministic` | SuperFlex, K=1 | |

Run deterministic models at `--K 1`. With K > 1 they are scored as K identical completions, but
each copy's surface is sampled separately, so B1 counts the sampling noise as diversity and
gives a slightly lower (better) energy score than the model deserves.

`render_3d_gallery.py` draws the 3-D gallery (input, optional baseline, three completions, u(x)
and the error to the GT surface) for any sampler, with the GT surface taken from the cache as in
`eval.py`. `--show diverse` shows the best guess and the two completions that differ most from it;
`--indices` reuses the rows of another run (they are saved in `<out_prefix>.json`) so two models
show the same objects; `--lim auto` fits the axes to each object.

## Standard dataset

Everyone evaluates on the same cache, built by `build_cache.py` with fixed settings:

| Setting | Value |
|---|---|
| Objects | ONet ShapeNet **val** split (`ShapeNet/<synset>/val.lst`); no team model trains on it |
| Headline condition | `occluded`: published Occluded_ShapeNet (HF `BlueMan6/Occluded_ShapeNet`; 5-10 camera views with hidden-point removal plus sphere/box occluders, 25-40% visible). No team model trains on Occluded_ShapeNet, so this tests generalisation to a new occlusion style |
| Category | `chair` (03001627); `--category table` / `car` give the same setup for the other categories with pseudo-GT |
| Input | 4096 points, 1 view per object, seed 0 |
| Ground truth | occupancy at 32,768 query points; GT surface (4096 points of the complete object) stored in the same cache |
| Frame | as SuperFlex's data loader: centred on the input points' mean, largest input coordinate 0.5. Query points, occupancy and GT surface share that frame |
| Output | `data/cache/val_<category>_<condition>.pt` plus a `.json` with the settings and a **fingerprint** |

```
python model-evaluation-standard/build_cache.py --shapenet /path/to/ShapeNet          # occluded chairs
python model-evaluation-standard/build_cache.py --shapenet ... --category table        # occluded tables
python model-evaluation-standard/build_cache.py --shapenet ... --condition partial     # one camera view
```

Other conditions (`partial`: one camera view; `topcut`: top 45-60% removed; `clean`: complete
input, sanity check) use the same settings. The Occluded_ShapeNet files of the val objects are
downloaded on first use (~0.4 MB each) into `data/Occluded_ShapeNet/`. Needs the ONet ShapeNet
folders and the pseudo-GT in `superflex_pseudo_gt/results/` (in the repo).

`build_cache.py` has no data pipeline of its own: it calls the team cache builder
(`multi-head-superflex/superflex/data/cache.py`, unchanged) with the settings above. For
`occluded` it only swaps the input points for the Occluded_ShapeNet ones. Loading, normalisation,
query points, occupancy, pseudo-GT and GT surface all come from that builder, the same code the
multi-head training and val caches use. Change data handling there, not here.

**Check you have the same data:** compare the fingerprint printed at the end of the build (also in
the `.json`) with the table below. The build is deterministic, so equal fingerprints mean equal
inputs, query points, occupancies and GT surfaces.

| Cache | Objects | Fingerprint |
|---|---|---|
| `val_chair_occluded.pt` | 677 (all of `val.lst`) | `9ba1cb0f327c80c1` |

**Do not take ground truth from another cache.** Every cache is normalised by its own input
points, so the clean cache puts the same chair in a different frame from the occluded or partial
one. `eval.py` uses the input cache's own `surface` points; `--clean_cache` is only a fallback for
old caches built without them, and gives shifted / scaled Chamfer distances.

## Metrics

| Key | What it measures | Better |
|---|---|---|
| `A1_medoid_iou`, `A1_medoid_cd_l1` | IoU and Chamfer of the medoid (the completion with the lowest mean Chamfer to the other K-1) against the ground truth | IoU higher, Chamfer lower |
| `A1_native_*` | The same for the method's own best guess, if it has one. Still recorded, but left out of the report tables: for every approach so far it is within about 0.01 IoU of the medoid | as above |
| `A2_ucd_mean`, `A2_ucd_worst` | One-way Chamfer from the input points to each completion (does it keep what was observed) | lower |
| `A3_unseen_iou` | Medoid IoU on query points more than 0.05 from every input point | higher |
| `B1_energy_score` | Mean Chamfer of the K completions to the ground truth minus half their mean pairwise Chamfer | lower |
| `B1_energy_score_occ` | Energy score with each completion as its occupancy vector at the query points and Euclidean distance, divided by sqrt(number of query points). Strictly proper, unlike Chamfer | lower |
| `B2_auroc` | Does the disagreement u = 1 - abs(2p - 1) rank the points the majority vote gets wrong above the ones it gets right | higher (0.5 = random) |
| `B3_ause`, `B3_ause_rel` | Sparsification: error left after removing the most uncertain points, against the best possible order | lower (`_rel`: 0 = perfect, 1 = random) |
| `B4_far_mean_err` | Hallucination check on query points more than 0.05 from the true surface: mean abs(p - y), i.e. for empty points the mean fraction of completions that fill them. Not a majority-vote error rate, which completions that put extra parts in different places would escape | lower |
| `time_infer_s` | Seconds to produce the K completions of one object (metrics not included; GPU synchronised). Only compare runs on the same GPU | lower |

B2 and B3 are scored on the **near-surface band**: query points within 0.05 of the true surface.
`_unseen` is the part of the band more than 0.05 from every input point; `_all` is every query
point in the box. B4 scores the query points outside the band. Distances to the true surface are
measured to its 4096 stored points, so they are slightly overestimated (by up to about half the
point spacing).

## Output file

- `metrics`: mean of each metric over the objects where it is defined.
- `objects_scored`: how many objects each mean is over.
- `per_object`: one row per object (by `model_id`); `compare_results.py` uses these to report how
  many objects one approach beats another on.
- `settings`: input cache, ground-truth surface (the clean cache's points), distances, seed.

## Changes, 2026-11-30

**Why:** a method with low accuracy (mostly random completions in the hidden region) scored the
best B2 AUROC and B3 AUSE of all approaches, even on the unseen region. Part of the cause was the
B2/B3 band, which depended on each method's own predictions (below). These changes score every
method on the same points, and add metrics that a method cannot improve just by spreading its
completions out.

Re-run every approach: B2 and B3 change, and the new metrics need the per-point occupancy, which
results files do not store. The cache is unchanged (same fingerprint). A1-A3 and B1 are unchanged.

- **B2/B3 band depends only on the ground truth.** It used to include the points near each
  method's own predicted surfaces, so every method was scored on a different set of points. A
  method that scatters parts around the box pulled many easy, correctly empty points into its own
  set, which raised its AUROC and lowered its AUSE.
- **New B4 (hallucination check)** on the query points outside the band, which the band used to
  cover through the predicted surfaces: `B4_far_mean_err`.
- **`A1_native_*` left out of the report tables.** It is still recorded, but it is within about
  0.01 IoU of the medoid for every approach so far.
- **New `B1_energy_score_occ`.** B1 uses Chamfer distance, for which the energy score is not known
  to be proper (Chamfer is not even a metric). With occupancy vectors and Euclidean distance it is
  strictly proper. It is volume-based like IoU, so keep B1 for thin parts. Points where every
  completion and the truth agree add nothing to any distance, so the box size does not affect it.

## Changes, 2026-11-26

Results made before this change are not comparable with new ones; re-run them.

**Bugs fixed**
- **Surface points only covered part of each primitive.** The sampled angles (latitude -90 to 90
  degrees, longitude -180 to 180) were clamped to at least 1e-6, which squashed every negative
  angle to about 0. On a sphere, no points fell below the equator or on the -y side; they piled
  up on the equator and on one line. Now only exact zeros are nudged, as SuperFlex's own loss
  does. This changes every Chamfer-based number (A1 Chamfer, A2, B1) and the medoid choice, so
  A1 and A3 IoU move too.
- **Small primitives were over-weighted.** Each primitive got an equal share of the 2048 surface
  points regardless of size. Points are now shared out in proportion to each primitive's surface
  area (new `primitive_areas`, which includes tapering and bending).
- **B2 gave 0.5 when undefined.** An object with no wrong (or no right) points scored 0.5, pulling
  averages towards 0.5. It is now NaN, left out of the mean, and counted in `objects_scored`.
  A3 is NaN when there are no unseen points (it used to drop the key).
- **Baseline checkpoint loaded with `strict=False`.** Layers whose names did not match the file
  would silently keep random weights. It now loads strictly (the robust checkpoint matches).
- **Duplicated occupancy code.** A leftover copy of the occupancy lines in
  `superquadrics_to_surf_and_occ` is removed; `sdf_batch` always returns one SDF per primitive,
  so results are unchanged.

**Metric changes**
- **B2 uses the near-surface band.** Query points are uniform in the box, and empty space that
  every method gets right inflated AUROC. Including the predicted surfaces in the band keeps
  confidently predicted parts that do not exist in the score. The old value is `B2_auroc_all`.
- **New B3 (sparsification / AUSE).** Unlike AUROC, it is accuracy-aware: a more accurate model
  has a lower curve. `B3_ause_rel` divides by a random ordering's AUSE so that objects with
  different error rates count equally. Points with the same u (u has only K/2 + 1 values) are
  removed in proportion within the tie, so the score does not depend on point storage order.

**Output**
- Per-object results, `objects_scored` and `settings` in the JSON; NaN is written as null.
- New `compare_results.py`: for each metric, how many objects A beats B on, ties, and the mean
  paired difference.

**Known limits**
- B2 can be gamed by jitter: K slightly shifted copies of one shape disagree in a thin shell at
  the surface, where most errors are, and score well above 0.5. Compare against such a baseline
  before reading much into B2.
- Both B2 and B3 still depend on which points are scored (adding easy points improves both), so
  only compare numbers computed on the same point set.
- Very boxy primitives (shape exponent near 0.1): their area may be off by up to about 3%
  (independent checks disagree that much); rounder shapes are within 0.4%.
