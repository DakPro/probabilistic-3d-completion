# dan-diffusion: diffusion prior over deformable superquadrics, for completing partial views

Implements the architecture from `docs/implementation-plan.md` (DoS: Diffusion over Superquadrics, extended with the
tapering / bending parameters of SuperFlex).

```
 TRAINING                                                   INFERENCE (partial view)
 ShapeNet point cloud ──SuperFlex──► primitives             partial cloud ──SuperFlex──► initial guess (superquadrics)
        │  (+ test-time optimisation)                                                          │
        ▼                                                                                      ▼
 K x 23 "object matrix" (volume-ordered slots)              encode ► add noise to level t0 = strength·T
        │ forward diffusion (DDPM, eps-prediction)                                             │
        ▼                                                                                      ▼
 denoiser (slot transformer / 1D U-Net) learns shapes       reverse DDIM t0→0 with the trained denoiser, plus
                                                            a data-fit nudge pulling the superquadrics onto the
                                                            observed points ► decode ► refined superquadrics
                                                            (several samples = several plausible completions)
```

## Status — read this first

| Piece | State |
|---|---|
| Geometry (`sq/`): deformed implicit function, surface sampling, volume, 6D rotation | done; 39 unit tests; **implicit function agrees with SuperFlex's own `sdf_batch`** near the surface (`tests/test_vs_superflex.py`) |
| Token codec (SuperFlex params ↔ K×23 matrix, ordering, normalisation) | done, round-trip tested (parameters and surface) |
| Denoiser, DDPM training, DDIM sampler, EMA | done, trained end-to-end on CPU |
| Partial-view inference (`model/diffusion/completion.py`, `run/complete.py`) | done and evaluated **on synthetic data only** |
| SuperFlex bridge (`model/data/superflex_bridge.py`) | `PredictionNpzInit` (reads SuperFlex npz files) tested. **`SuperFlexInit` (runs a checkpoint) is untested**: this clone has no weights/configs and needs CUDA |
| ShapeNet experiments | **not run**: no ShapeNet, no SuperFlex weights and no GPU were available in the build environment |

## Quick start on real data

1. Produce SuperFlex predictions for your training objects with SuperFlex's own scripts
   (`superflex/evaluate/to_npz.py`, then optionally `optimize.py` for the 1000-iteration test-time optimisation). Each
   gives a `PredictionHandler` npz. They must be in the dataset frame (SuperFlex denormalises for you).
2. Build the token dataset (fits the normalisation on the train split, prints a deformation report):
   `python -m model.data.build_tokens --pred chair=run/data/output_npz/shapenet/optim/shapenet_train.npz --out run/data/tokens_chair.npz`
   Check `share_any_deform` in the report: if almost no primitive is tapered/bent, the 8 extra channels have nothing to learn.
3. Train: `python -m run.train --tokens run/data/tokens_chair.npz --out run/runs/chair --config run/configs/default.yaml`
   (resumable with `--resume`, `--max-minutes` stops and checkpoints).
4. Complete partial views. Run SuperFlex on the partial clouds (same script, occluded input), then
   `python -m run.complete --ckpt run/runs/chair/last.pt --partials partials.npz --init-npz superflex_on_partials.npz --out run/runs/chair/completions`
   `partials.npz` holds `partials` (object array of (N,3) clouds, same frame/order as the init npz), optional `gt` (B,N,3), `names`.
   On a GPU machine `--superflex-dir/--superflex-file` runs a SuperFlex checkpoint directly instead.
   Output: `refined.npz` in SuperFlex's format (usable with its mesh/visualisation tools) and `metrics.json`.

Try everything without ShapeNet: `python -m run.make_synthetic --out run/data/synthetic` produces chair-like objects with tapered
legs and bent backrests, in SuperFlex's npz format, plus partial views and a simulated initial guess
(`--init-trans-noise/--init-scale-noise/--init-min-points` make it harder).

## The object matrix (23 channels per slot, K = 16 slots)

`[t(3) | r6(6) | log a(3) | eps(2) | tau(2) | b_z(2) b_x(2) b_y(2) | e(1)]`

* Rotation as the continuous 6D representation; sizes in log space; empty slots are zero rows with `e = -1`; slots ordered by
  decreasing closed-form volume (best ordering in DoS). All channels but `e` are standardised on existing training slots.
* **Bending as a 2-vector per axis**, `b = k·s_axis·(cos α, sin α)` instead of raw `(k, α)` (our choice, not from either paper):
  α is periodic and undefined at k≈0, and k·s_axis is size-independent. Decoding clamps k below SuperFlex's `1/min_radius`
  bound and snaps tiny taper/bend to exactly zero (the rigid sub-case).
* Tokens live in the **dataset frame**, not an object-normalised frame, so a partial cloud can be used as is at inference.
  Therefore all training objects must share one normalisation (ShapeNet's is fine).

## Inference knobs (`CompletionConfig`)

* `strength`: how far the initial guess is re-noised (t0 = strength·(T−1)). Low keeps the guess, high trusts the prior.
* `guidance_lambda`, `guidance_inner`: data-fit nudge on the denoiser's x0 estimate, bounded by λ·σ_t per step so it vanishes at
  low noise. `guide_exist` lets it toggle primitives; `free_empty` starts empty slots from pure noise (more recovered
  primitives, more hallucination).
* `num_samples`: independent completions of the same view (probabilistic completion; `eval.tmd` measures their spread).

## Results so far (synthetic chairs, 3000 train shapes, 1.3M-parameter denoiser, 138 epochs on CPU)

Initial guess = simulated "SuperFlex on a partial view". 20 test objects, 2 samples each, strength 0.2, λ 0.1.
Chamfer-L1 and F-score (τ = 0.02) against the complete object; `run/runs/synthetic_smoke/` has the logs and per-object metrics.

| Initial guess | primitives (GT ≈ 7.2) | Chamfer-L1 init → refined (best of 2) | F-score init → refined |
|---|---|---|---|
| hard (4 cm / 20 % fit error, hidden parts missing) | 4.5 → 6.0 | 0.058 → 0.044 (0.037) | 0.30 → 0.37 |
| easy (1 cm / 5 % error, few parts missing) | 6.2 → 6.6 | 0.020 → **0.032** (0.027) | 0.86 → **0.51** |

What this does and does not show:

* With a poor initial guess the denoiser recovers hidden primitives and lowers the error; the data-fit nudge adds a small
  further gain (hard set, 12 objects: 0.048 → 0.047 with it). Differences between settings are of the same order as the noise
  of a 12–20 object, 2-sample evaluation.
* **With an already good initial guess, refinement makes the result worse.** Noising to t0 washes out precise geometry, and
  the denoiser (small and undertrained here) does not restore centimetre accuracy. Use a low `strength`, or keep the initial
  guess when its data loss is already small.
* Re-noising cannot create primitives at low noise: the existence channel (±1) only flips at noise levels that also destroy
  the visible geometry. `free_empty` works around this but over-generates (10.6 primitives on the easy set). A slot-matched
  inpainting sampler (plan, Stage 5) would keep visible primitives exactly and sample only the missing ones; not implemented.
* These are toy numbers: the synthetic initial guess is a stand-in, the denoiser is tiny, and nothing here supports a claim
  about ShapeNet or real SuperFlex outputs.

## Not done / assumptions

* No canonicalisation of the remaining superquadric symmetries (axis relabelling, 90° rotations, sign flips) beyond volume
  ordering and the 6D rotation. With deformations most such moves change the surface unless the other deformation channels are
  remapped too, so it needs its own exact, tested implementation.
* DoS hyper-parameters not in the paper are assumptions, listed in `run/configs/default.yaml`. No Marching-Primitives baseline
  and no 1-NNA/COV evaluation (plan Stage 3a); `model/eval/` has Chamfer, F-score, one-sided distances and TMD only.
* `model/data/fit_superflex.py` from the plan was replaced by SuperFlex's own `to_npz.py` / `optimize.py`, which this repo reads.
* SuperFlex's test-time optimisation is not applied to the refined result.

## Layout and tests

```
dan-diffusion/
  model/                 library code, imported as `model.<pkg>`
    sq/                  geometry and 23-D token codec
    data/                IO, synthetic data, partial views, token builder, SuperFlex bridge
    models/              denoisers (1D U-Net, slot transformer)
    diffusion/           DDPM/DDIM, EMA, partial-view completion
    eval/                metrics (Chamfer, F-score, one-sided, TMD)
    tests/               pytest suite
  run/                   everything you execute, from the repo root as `python -m run.<name>`
    train.py  complete.py  make_synthetic.py
    configs/             default.yaml, smoke.yaml
    runs/                training logs, metrics (checkpoints are gitignored)
    data/                generated datasets and token files (gitignored)
  superflex/             the SuperFlex clone (unmodified)
```

`python -m pytest model/tests` (about 3 s on CPU). The SuperFlex cross-check extracts `sdf_batch` from `superflex/loss/utils.py`, because
that module as a whole needs SuperFlex's compiled Cython sampler.
