# Head-latent SuperFlex (a CVAE on the primitive heads)

A conditional VAE on top of SuperFlex. A latent code `z` is drawn from a prior `p(z | partial input)`,
concatenated onto every primitive query just before the primitive heads, and decoded into one complete
superquadric assembly. Sampling many `z` gives a set of completions whose disagreement is used as uncertainty.

Registered in `model-evaluation-standard` as `--model head-latent` (`HeadLatentSampler` in `samplers.py`).
Two Colab notebooks run everything by editing one settings cell:

| Notebook | What it does |
|---|---|
| [`Trainer.ipynb`](notebooks/Trainer.ipynb) | sets up the environment, checks the CVAE wiring, trains for N epochs |
| [`Evaluator.ipynb`](notebooks/Evaluator.ipynb) | evaluates a trained run at several temperatures, plus an optional jitter baseline, and prints one comparison table |

## Design

```
partial cloud x ──point_encoder──> F ──reductor [max, mean]──> c_X (256)
                                                                 │
                       prior      p(z | x)    = N(mu_p, sigma_p) <┤   MLP  256 -> hidden -> 2·z_dim
complete cloud y ──(train only)──> c_Y (256)                      │
                       posterior  q(z | x, y) = N(mu_q, sigma_q) <┘   MLP  [c_X, c_Y] 512 -> hidden -> 2·z_dim

z ~ q(z | x, y)   during training            z ~ p(z | x)   at test time
decoder layers (unchanged) ──> primitive queries ──[ query ‖ z ]──> MLP heads ──> 16 superquadrics
```

- `z_dim = 32`. `reductor` is the max + mean pool over point features; `sample_z` is the reparameterisation trick
  (`superflex/models/cvae.py`).
- **Where `z` enters:** only at the heads. The transformer layers run once on the scan and never see `z`, so the
  primitive layout is fixed by the input and `z` can only change what the heads output from it.
- **New modules:** `prior`, `posterior` and the MLP `heads` (which replace SuperFlex's linear heads). Everything else
  loads from the robust SuperFlex checkpoint (`checkpoints/robust/ckpt.pt`) with `strict=False`; the notebook checks that no
  *core* key is missing or unexpected.
- **Posterior input:** the complete (`unoccluded_points`) cloud, which is why training needs the `*_with_clean.pt` caches.
  Validation and test run with `y=None`, so the posterior is never used there.

## Objective

```
L = L_recon( decode(x, z ~ q) )  +  w_kl · KL( q(z | x, y) ‖ p(z | x) )
```

- `L_recon` is SuperFlex's own loss (`loss.type: geom` = Hungarian-matched primitive geometry + existence, or `iou`).
- **Free bits, per dimension:** the KL is averaged over the batch for each of the `z_dim` dimensions, each is clamped to
  at least `free_bits`, then summed. A dimension below `free_bits` therefore receives **no** gradient, for the prior as well
  as the posterior (`kl_loss` in `cvae.py`).
- Defaults: `w_kl = 0.001`, `free_bits = 0.1` (`Loss.__init__`). Both come from the `loss:` section of the config.
- **KL warm-up (trainer):** `w_kl` is set per epoch from the trainer config:
  `w_kl = w_kl_max · clip((epoch − kl_start_epoch) / kl_warmup_epochs, 0, 1)`, with epochs counted from 0.
  Keys: `w_kl_max`, `kl_start_epoch`, `kl_warmup_epochs`. If `w_kl_max` is absent, no schedule is applied and the loss uses
  its own `w_kl`. Check the exact names against `configs/train_latent.yaml`.
- **Validation loss has no KL** (`posterior_dist` is `None` when `y=None`), so it does not change with `w_kl`.

### What to watch while training

The progress bar prints, besides the SuperFlex terms:

| Value | Meaning |
|---|---|
| `kl` | the clamped KL that is optimised. Its floor is `z_dim × free_bits` (3.2 at 0.1, 16.0 at 0.5), so it cannot show collapse by itself |
| `kl_raw` | the unclamped sum over dimensions. Use this to judge the latent |
| `kl_active` | dimensions above `free_bits` |
| `std_q`, `std_p` | mean posterior / prior standard deviation |
| `mu_gap` | mean `|mu_q − mu_p|`: how far the prior mean is from the posterior mean |

Rules of thumb we used (not hard thresholds): `kl_raw` of a few to a few tens of nats and plateauing is healthy; near 0 and
flat is collapse; hundreds and growing means the posterior has drifted away from what the prior can reproduce. During the
`w_kl = 0` epochs of a warm-up, `kl_raw` rises freely (to about 100 in our run) and says nothing about the final behaviour.
`kl_raw` can also be large only because `std_q` is much smaller than `std_p`; look at both.

## Sampling at test time

`HeadLatentSampler.sample_superquadrics(x, K)`:

1. encode the scan, get `mu_p, logvar_p` from the prior,
2. draw `z = mu_p + T · sigma_p · eps` (`T` is `temperature`, applied as `logvar + 2·log T`),
3. if `mean_first` (default), replace completion 0 by `z = mu_p`, the **best guess** (`native_best_idx = 0`),
4. decode all K with the heads.

`--sampler_args '{"temperature": 3, "mean_first": true}'` sets these. Temperature changes the diversity but not completion 0,
so `A1_native_*` are the same at every `T`.

## Run it on Colab

Open a notebook, edit the **Settings** cell, run all cells. Settings you will most likely change:

| Variable | Where | Meaning |
|---|---|---|
| `GITHUB_REPO`, `GH_TOKEN_SECRET` | both | repo to clone; Colab secret with a GitHub token (set to `None` if the repo is public) |
| `DRIVE_ROOT` | both | folder holding the caches and runs |
| `TRAIN_CACHES` | Trainer | caches **with** `unoccluded_points` |
| `ROBUST_CKPT_SRC` | Trainer | copy of the robust SuperFlex checkpoint, if the repo does not contain `checkpoints/robust/ckpt.pt` |
| `CFG_PATH` | Trainer | yaml; needs `latent:` indented under `superflex:` |
| `RUN`, `EPOCHS`, `BS`, `SAVE_ROOT` | Trainer | run name, length, batch size, output root |
| `EXTRA_OVERRIDES` | Trainer | any Hydra overrides, e.g. `"loss.w_kl=0.0001"`, `"+trainer.kl_start_epoch=2"` |
| `RUN`, `EPOCH` | Evaluator | which checkpoint: `<DRIVE_ROOT>/runs/<RUN>/epoch_<EPOCH>.pt` + `config.yaml` |
| `CACHE_SRC`, `EXPECTED_FP` | Evaluator | the standard `val_chair_occluded.pt` and its fingerprint |
| `TEMPERATURES`, `K` | Evaluator | which temperatures, how many completions |
| `RUN_JITTER`, `JITTER_SIGMAS` | Evaluator | the no-latent baseline |

Training writes `<SAVE_ROOT>/<RUN>/epoch_N.pt` and `config.yaml`; the evaluator reads the same layout.

Training uses the partial and top-cut chair caches (`train_chair_partial_with_clean.pt`,
`train_chair_topcut_with_clean.pt`, validation on `val_chair_topcut_with_clean.pt`). Evaluation uses the occluded set, which no
team model trains on.

## Evaluate from the command line

From `model-evaluation-standard/` (see its README for the metrics and the standard cache):

```bash
python eval.py --model head-latent --ckpt RUN/epoch_20.pt --config RUN/config.yaml \
    --partial_cache data/cache/val_chair_occluded.pt --K 10 \
    --sampler_args '{"temperature": 3}' --out latent_K10_T3.json
```

The cache fingerprint must be `9ba1cb0f327c80c1` (677 chairs); the evaluator notebook checks it before copying the cache.
`python compare_results.py a.json b.json` gives per-object comparisons. Evaluating the same checkpoint at two temperatures
is a valid paired comparison; comparing numbers across different `eval.py` versions is not.

## Results

Epoch-20 checkpoint, K = 10, 677 occluded chairs, one seed (`eval.py` with `B1_energy_score_occ` and `B4_far_mean_err`).

| | A1 medoid IoU ↑ | A3 unseen IoU ↑ | A2 UCD mean ↓ | B1 energy (Chamfer) ↓ | B1 energy (occ.) ↓ | B2 AUROC ↑ | B3 rel. AUSE ↓ | B4 far err ×100 ↓ |
|---|---|---|---|---|---|---|---|---|
| T = 1 | .4655 | .3902 | .0312 | .0190 | .1468 | .611 | .780 | .95 |
| T = 3 | .4647 | .3895 | .0331 | .0177 | .1224 | .678 | .598 | 1.13 |

Inference takes about 0.02 s per object for K = 10 (0.016–0.024 s over repeated runs on Colab; the GPU was not fixed, so only compare
timings from the same machine).

## How to read the uncertainty numbers

- **B2 and B3 rise with the spread of the completions even for pure noise.** In our runs, K copies of the best guess with
  Gaussian noise on the primitive translations (the jitter baseline in the evaluator notebook) matched the latent at equal
  `A2_ucd_mean` on B2 and B3. So always put a jitter row at matched A2 next to a latent row before claiming structure.
  (That comparison was made with an earlier definition of the B2/B3 near-surface band; re-run it with the notebook.)
- **The prior is narrow.** At `T = 1` the learned prior's standard deviation was about 0.11, which moves the superquadric
  parameters by about 2% between samples, while `z ~ N(0, 1)` moved them by about 25%. The decoder does react to `z`; the
  prior just gives it little to react to. This is why `T = 3` is the working setting.
- **Coverage is weak.** The best of 10 completions beats the best guess by only about 0.02 IoU, which is what jitter at the
  same spread also gives.
- **Targeting is slightly better than noise** for the first trained checkpoint: a paired bootstrap against matched jitter gave
  about +0.1 in the Spearman correlation between per-object spread and per-object error, with a 95% interval above 0.
  The effect was smaller or not significant for later variants.
- **Use `A1_*` and `A3_*` for accuracy claims.** They are set by completion 0 (the prior mean) and do not depend on `T`.

## Variants we tried (single runs, so differences of ~0.01 IoU are within seed noise)

| Change | Result |
|---|---|
| Lower `w_kl` and `free_bits` 0.5, with KL warm-up | the configuration behind the results above |
| Balanced KL (separate prior and posterior terms, `alpha = 0.8`, prior log-variance floor) | prior still collapsed to the floor; best guess slightly worse (≈ −0.01 IoU); no gain over jitter |
| Prior scale pinned to 1 (learned mean only) | posterior is forced to stay wide; prior samples at `T = 1` are off-distribution (spread ≈ 0.7); at `T ≈ 0.17` it behaves like the other runs |

None of these changed the coverage. The likeliest limit is the objective, not the KL settings: each scan has one
pseudo-ground-truth, so nothing rewards samples for being different plausible completions. A best-of-K loss (sample K codes,
back-propagate only through the best match) is the untested next step.

## Known limitations

- `z` only reaches the heads, so layout and primitive count cannot change between samples.
- B2/B3 are not evidence of useful uncertainty on their own (see above).
- Single seed, single category (chairs).
- The notebooks assume the repo layout `latent-variable-superflex/` + `model-evaluation-standard/` and the config key names
  quoted above; if your yaml differs, adjust `CFG_PATH` and `EXTRA_OVERRIDES`.

## Files

- `Trainer.ipynb`, `Evalouator.ipynb`: the Colab notebooks above
- `superflex/models/cvae.py`: `Prior`, `Posterior`, `reductor`, `sample_z`, `kl_per_dim`, `kl_loss`
- `superflex/loss/loss.py`: `LossGeometric`, `IoULoss`, and the `Loss` wrapper that adds `w_kl · KL`
- the `Trainer` class (called by `train/train.py`): training loop, validation, KL warm-up
- `configs/train_latent.yaml`: training config (`latent:` under `superflex:`)
- `../model-evaluation-standard/samplers.py`: `HeadLatentSampler`
- `../model-evaluation-standard/eval.py`, `compare_results.py`, `render_3d_gallery.py`: evaluation, per-object comparison, figures
