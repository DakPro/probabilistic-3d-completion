# Results: multi-hypothesis SuperFlex (approach A) and latent-variable SuperFlex (approach B)

All files are `model-evaluation-standard/eval.py` outputs (summary `metrics`, `settings` and one
`per_object` row per object), so `compare_results.py` works on any pair of them. Chair, 677 objects,
on the standard caches made by `model-evaluation-standard/build_cache.py` (fingerprints: occluded
`9ba1cb0f327c80c1`, topcut `36c37508faf7455e`, partial `1b4d8de8760a76bd`).

## Models

All three start from the robust SuperFlex checkpoint and are fine-tuned on the same data:
ONet chair train split, mixed `train_chair_partial.pt` + `train_chair_topcut.pt`
(`superflex.data.cache`, 5 views, 3,318 + 3,318 objects per epoch), **20 epochs**, checkpoint every epoch.
The only difference between each run and its earlier 6/10-epoch version is the epoch count (configs diffed).

| name | run | code | eval.py arguments |
|---|---|---|---|
| `mhp` | `e11_k3_mixed_nodrop_e20` | `multi-head-superflex/` | `--model multi-head --K 3` |
| `k1` | `e11k1_mixed_e20` (deterministic baseline, same training) | `multi-head-superflex/` | `--model multi-head --K 1` |
| `latent_K10` | `lv_priorfit_sg_e20b` | `ben-latent-variable/` | `--model latent --K 10 --sampler_args '{"temperature": 3, "mean_first": true}'` |
| `gpis_K10` | none (no training, wraps `k1`) | `resampling-superflex/` | `--model resampling-gpis --K 10`, with the `k1` checkpoint |

Pretrained models: `models/{mhp,k1,latent}_e20_chair/` (weights only, 8–10 MB each): `ckpt.pt`,
`config.yaml`, `meta.json` (source run, git commit, sampling settings, the metrics below) and, for the
two probabilistic models, `examples/` (validation chairs as `.ply` for the demo:
`python multi-head-superflex/scripts/mhp_demo.py --model results/models/mhp_e20_chair --input results/models/mhp_e20_chair/examples/val_chair_topcut_b467cd6b.ply --out demo`).
`eval.py` loads these folders directly (`--ckpt results/models/<m>/ckpt.pt --config results/models/<m>/config.yaml`).

Training checkpoints (with optimizer state, to resume training): `checkpoints/<run>/epoch_20.pt` +
`config.yaml`, 23–29 MB each. Every other epoch's checkpoint is on Ben's Drive (`mvp-cache/runs/<run>/epoch_N.pt`).

Example:
```
python model-evaluation-standard/eval.py --model latent --ckpt results/models/latent_e20_chair/ckpt.pt --config results/models/latent_e20_chair/config.yaml \
    --K 10 --sampler_args '{"temperature": 3, "mean_first": true}' \
    --partial_cache data/cache/val_chair_occluded.pt --out latent_K10_e20__occluded.json
```

## Folders

- `final_e20/`: the final models (epoch 20) and unchanged robust SuperFlex on all three sets, current `eval.py`. **Use these for the comparison.**
- `curves/`: the evaluation at epochs 1 (top-cut only), 2, 4, ..., 20 on top-cut and occluded, for learning curves
  (`<name>_e<epoch>__<set>.json`). All made with `eval.py` before 1c3b80b (the earlier B2/B3 band), including
  the epoch-20 files, so every point of a curve is comparable; `final_e20/` has the current numbers.
- `figures/`: report figures (PNG + PDF) from the 20-epoch models.
  - `fig_A_vs_deterministic`, `fig_B_probabilistic`, `fig_B_scores` (both energy scores and B4, every method),
    `fig_paired_vs_k1` (+ `paired_vs_k1.json`):
    `python multi-head-superflex/scripts/team_metric_plots.py --data results/final_e20 --out results/figures`
  - `fig_learning_curves` (metrics against epoch) and `fig_train_loss`:
    `python multi-head-superflex/scripts/learning_curves.py --data results/curves --logs results/logs --out results/figures`
- `timing_t4/`: time per chair of `gpis_K10` and `k1` on the same Colab T4 (8 chairs, the first left out as warm-up),
  the source of Approach E's time in the report.
- `logs/`: per-epoch `[train]` / `[val]` lines of the three training runs.
- `short_training/`: earlier runs (27 Nov) of the 6-epoch MHP / K=1 (`mhp_e11`, `k1_mixed`), the 10-epoch latent
  model (`latent_K<K>_T3`, K = 1, 2, 3, 5, 10, 20, 50, 100: the K sweep) and unchanged robust SuperFlex
  (`superflex_robust`), all with the earlier `eval.py`.

## Final models, epoch 20

Evaluated with `eval.py` as of 1c3b80b (30 Nov): B2/B3 are scored on the band around the ground-truth
surface only (the same points for every method), and two scores are new: `B1_energy_score_occ` (energy
score on occupancy vectors, strictly proper) and `B4_far_mean_err` (mean fraction of completions that
fill query points more than 0.05 from the true surface: parts that do not exist). A1-A3 and the Chamfer
B1 are unchanged from the earlier eval.

| model | set | A1 medoid IoU | A1 CD-L1 | A2 UCD | A3 unseen IoU | B1 energy (Chamfer) | B1 energy (occupancy) | B2 AUROC | B3 AUSE rel | B4 far err | infer s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MHP K=3 | occluded | 0.5287 | 0.0269 | 0.0286 | 0.4185 | 0.0155 | 0.1149 | 0.6124 | 0.7757 | 0.0066 | 0.025 |
| MHP K=3 | topcut | 0.5449 | 0.0466 | 0.0369 | 0.3797 | 0.0297 | 0.0965 | 0.6262 | 0.7447 | 0.0068 | 0.025 |
| MHP K=3 | partial | 0.5133 | 0.0297 | 0.0282 | 0.3474 | 0.0178 | 0.1127 | 0.6209 | 0.7574 | 0.0081 | 0.025 |
| K=1 baseline | occluded | 0.5315 | 0.0266 | 0.0278 | 0.4279 | 0.0266 | 0.1762 | 0.5000 | 1.0000 | 0.0063 | 0.020 |
| K=1 baseline | topcut | 0.5491 | 0.0459 | 0.0365 | 0.3947 | 0.0459 | 0.1558 | 0.5000 | 1.0000 | 0.0063 | 0.018 |
| K=1 baseline | partial | 0.5190 | 0.0290 | 0.0274 | 0.3636 | 0.0290 | 0.1756 | 0.5000 | 1.0000 | 0.0074 | 0.018 |
| Latent K=10 T=3 | occluded | 0.5278 | 0.0268 | 0.0281 | 0.4223 | 0.0165 | 0.1323 | 0.6119 | 0.7764 | 0.0075 | 0.025 |
| Latent K=10 T=3 | topcut | 0.5472 | 0.0460 | 0.0370 | 0.3947 | 0.0302 | 0.1054 | 0.6615 | 0.6613 | 0.0091 | 0.025 |
| Latent K=10 T=3 | partial | 0.5200 | 0.0291 | 0.0276 | 0.3626 | 0.0185 | 0.1329 | 0.6101 | 0.7808 | 0.0083 | 0.026 |
| SuperFlex robust (not fine-tuned) | occluded | 0.4163 | 0.0314 | 0.0314 | 0.3198 | 0.0314 | 0.2161 | 0.5000 | 1.0000 | 0.0171 | 0.018 |
| SuperFlex robust (not fine-tuned) | topcut | 0.3339 | 0.0924 | 0.0378 | 0.1213 | 0.0924 | 0.2044 | 0.5000 | 1.0000 | 0.0210 | 0.018 |
| SuperFlex robust (not fine-tuned) | partial | 0.3750 | 0.0376 | 0.0310 | 0.2449 | 0.0376 | 0.2212 | 0.5000 | 1.0000 | 0.0201 | 0.018 |

K=1 models have B2 = 0.5 and B3 = 1.0 by construction (one completion, no spread); their B1 (Chamfer)
equals their CD and their B4 is their own error rate off the surface.
Deterministic models must be run at `--K 1`: K identical copies get separately sampled surfaces,
which B1 counts as spread.
