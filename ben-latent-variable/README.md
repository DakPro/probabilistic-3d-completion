# Latent-variable SuperFlex (approach B)

A conditional VAE on top of SuperFlex. A latent code z is drawn from p(z | partial input), and
each z decodes to one complete superquadric assembly. Sampling many z gives a distribution of
completions, and their disagreement measures uncertainty.

This folder holds only the latent-variable parts. The point encoder, decoder, primitive heads,
losses, caches, evaluation, gallery and test-time refinement are imported from
[`../multi-head-superflex`](../multi-head-superflex), so the results are directly comparable with the
multi-hypothesis (MHP) model and the K = 1 baselines there.

## Design

```
partial cloud x ──PVCNN──> point features F ──pool──> c = [mean F, max F]
                                                 ├─> prior      p(z | x)    = N(mu_p, sigma_p)
full shape y (train only) ──PointNet──┬──────────┴─> posterior  q(z | x, y) = N(mu_q, sigma_q)
                                      z ~ q (training)   or   z ~ p (test: S samples)
17 queries ──[decoder layer → FiLM(z)] × 3──> 16 superquadrics (+ assembly token)
```

**How z enters the decoder** (`latent.cond`, combinable with `+`):

| mode | what it does | why |
|---|---|---|
| `film` (default) | after every decoder layer, `queries ← queries · (1 + γ_l(z)) + β_l(z)` | acts at every layer; adding an offset only at the input was washed out by the pretrained decoder in MHP (Stage 1, E5–E7) |
| `query` | `init_queries ← init_queries + W z` | the MHP `hyp_emb` analogue, kept for ablation |
| `heads` | `final queries ← final queries + W z` before the primitive heads | the analogue of MHP's per-hypothesis heads (E8), which made hypotheses differ |

Every conditioning layer, and the prior's output layer, is **zero-initialised**. A model loaded
from the robust SuperFlex checkpoint therefore starts out *exactly* SuperFlex, for any z
(`test_zero_init_reproduces_superflex`), and training learns how to use z from there.

**Posterior starts nearly deterministic** (σ ≈ 0.14, `latent.post_logvar_init: -4`). With the
usual σ ≈ 1, the early codes are mostly noise, the decoder learns to ignore them, and the latent
collapses before it can carry anything.

**Posterior input** (`latent.posterior_input`), the posterior's view of the complete shape:
- `points` (default): the cached occupancy query points that lie inside the ground truth
  (`points_iou[occupancies]`), resampled to 512 points and encoded by a small PointNet.
- `params`: the pseudo-GT superquadric parameters, 16 primitives × 26 numbers, encoded by a set
  encoder. These describe exactly what the decoder must output, and they are only needed during
  training.

Both inputs are already in every cache.

**Objective** (`lvsf/loss.py`, final setting `loss.kl_mode=prior_fit`):

    L = recon(decode(x, z ~ q(z | x, y)))  +  β · KL( stopgrad(q) ‖ p(z | x) )

- `recon` is SuperFlex's own loss (Hungarian-matched primitive geometry, existence, and soft IoU),
  the same `LossGeometric` that the K = 1 and MHP models train with. It is the only term that trains
  the encoder, the decoder and the posterior.
- The KL term only fits the prior to the posterior codes: q is detached, and so is the prior's input
  (`latent.prior_stopgrad`, the pooled point features), so the KL never reaches the pretrained
  point encoder. Without that second stop-gradient the KL (up to about 20× the reconstruction loss)
  reshaped the encoder features and cost about 0.09 IoU (run L4 in the history).
- The latent modules train at 10× the base learning rate (`optimizer.latent_lr_mult`): they start
  from zero or from scratch, while the rest of the network is pretrained.
- The usual joint CVAE objective (`loss.kl_mode=joint`, with β warm-up, free bits and an optional
  GSNN term `loss.w_prior_sample`) is still available; with it the decoder learned to ignore z
  (runs L1-L3).

**Sampling at test time.** Hypothesis 0 is the prior mean (the single best guess); the others are
z = μ_p + T σ_p ε with temperature T = 3. More samples and a higher T raise the uncertainty
metrics without changing the best guess (`results/short_training/latent_K*_T3__*.json`: K = 1 to 100).

**Samples are hypotheses.** S samples per object are folded into the batch as rows `b·S + s`,
and `score_logits = 0` gives them equal weight. Every MHP tool works on them unchanged:
`uncertainty_eval.collect`, `case_gallery`, `plot_hypotheses`, `mhp_demo.py` and the `PartialRefiner`
used for test-time refinement.

## Setup

Set up `../multi-head-superflex` first (its README, "Setup"): this folder imports its `superflex`
package and runs with its environment. Paths in configs and on the command line (caches,
checkpoints) are relative to `multi-head-superflex/`, as for the MHP scripts.

## Pretrained model

`../results/models/latent_e20_chair/` (weights only, 10 MB): `ckpt.pt`, `config.yaml`, `meta.json`
(source run, sampling settings, final metrics) and `examples/` (validation chairs as `.ply`). It is
run `lv_priorfit_sg_e20b`, trained for 20 epochs with `configs/latent.yaml`; the full training
checkpoint is `../results/checkpoints/lv_priorfit_sg_e20b/epoch_20.pt`.

## Run it (CPU or GPU)

```bash
cd ../multi-head-superflex
python scripts/mhp_demo.py --model ../results/models/latent_e20_chair --samples 4 \
    --input ../results/models/latent_e20_chair/examples/val_chair_topcut_b467cd6b.ply --out demo_latent
```

This writes the prior mean and 3 samples as meshes (`hypothesis_{0..3}.ply`), `hypotheses.png`
(input, samples, disagreement) and `summary.json`. `--temperature` changes T (default 3).

## Evaluate

With the shared team evaluation (metrics A1-A3, B1-B3; `../model-evaluation-standard/README.md`),
from the repository root:

```bash
L=results/models/latent_e20_chair
python model-evaluation-standard/eval.py --model latent --ckpt $L/ckpt.pt --config $L/config.yaml \
    --K 10 --sampler_args '{"temperature": 3, "mean_first": true}' \
    --partial_cache data/cache/val_chair_occluded.pt --out latent__occluded.json
```

Final results (epoch 20, 677 chairs per set; all files and figures in [../results/](../results/README.md)):

| model | set | medoid IoU ↑ | unseen IoU ↑ | energy (Chamfer) ↓ | energy (occupancy) ↓ | error AUROC ↑ | rel. AUSE ↓ | far err ×100 ↓ |
|---|---|---|---|---|---|---|---|---|
| K=1 baseline | occluded / top-cut / partial | .532 / .549 / .519 | .428 / .395 / .364 | .0266 / .0459 / .0290 | .176 / .156 / .176 | - | - | .63 / .63 / .74 |
| MHP (K=3) | occluded / top-cut / partial | .529 / .545 / .513 | .419 / .380 / .347 | .0155 / .0297 / .0178 | .115 / .096 / .113 | .612 / .626 / .621 | .776 / .745 / .757 | .66 / .68 / .81 |
| **Latent (K=10, T=3)** | occluded / top-cut / partial | .528 / .547 / .520 | .422 / .395 / .363 | .0165 / .0302 / .0185 | .132 / .105 / .133 | .612 / .662 / .610 | .776 / .661 / .781 | .75 / .91 / .83 |

(`eval.py` as of 1c3b80b; the metric definitions are in `../model-evaluation-standard/README.md`.)

`evaluate.py` gives the latent model's own diagnostics with the MHP metrics (S prior samples = S
hypotheses), plus a `latent` block (`iou_prior_mean`, `iou_posterior`, `iou_posterior_shuffled`,
`z_effect_trans`, `prior_std`, `mu_q_spread`, `kl`):

```bash
python evaluate.py --ckpt ../results/models/latent_e20_chair/ckpt.pt \
    --val data/cache/val_chair_topcut.pt --samples 10 --mean-first --temperature 3 --out unc_lv.json \
    [--tto] [--render c877660e b467cd6b --render-out lv_png]
```

## Train

Build the training caches as in `../multi-head-superflex/README.md` ("Train"), download the robust
SuperFlex checkpoint (`bash scripts/download_checkpoints.sh` there), then:

```bash
python train_latent.py                     # configs/latent.yaml: the final model, 20 epochs (~85 min on a T4)
python train_latent.py latent.cond=film+heads run_name=lv_film_heads   # any key can be overridden
```

Checkpoints go to `multi-head-superflex/checkpoints/<run_name>/epoch_N.pt` with the merged
`config.yaml`. Each epoch prints `[train]` and `[val]` lines. Watch these values:

- `kl` and `kl_active_dims` (train): whether z carries information. If the active dimensions are
  near 0, the model is ignoring z.
- `iou_posterior` versus `iou_prior_mean` (val): what z *could* add when it knows the full shape,
  against the single best guess from the partial input.
- `iou_posterior_shuffled` (val): decodes with *another* object's posterior code. If it equals
  `iou_posterior`, the decoder is ignoring z, whatever the KL says.
- `mu_q_spread` (val): how far apart the posterior means of different objects are, in prior-std
  units. Near 0 means every object gets the same code.
- `iou_sample_best` and `disagreement` (val): the spread of the prior samples, which is the
  quantity the uncertainty evaluation uses.

## How we got here

The full log of runs L1-L9 is in [docs/development_history.md](docs/development_history.md). In short:
- **L1-L3:** with the usual CVAE objective the decoder ignored z (a code that had seen the full
  shape was worth at most +0.02 IoU); without the KL, z was used but the prior was useless.
- **L4:** fitting the prior to the posterior (`prior_fit`) made training unstable, because the
  large KL trained the shared point encoder.
- **L5:** adding the stop-gradient on the prior's input fixed it: stable training, z used.
- **L6-L7:** taking the prior mean as hypothesis 0 (`mean_first`) and sampling at T = 2-4 gives the
  best guess plus a tunable spread; T = 3 was chosen.
- **L8-L9:** the same recipe works on tables; occupancy heat maps show the samples disagree on the
  unseen back (chair) or top (table) and agree on the observed part.

## Occupancy heat maps

`occupancy_heatmap.py` draws many codes z ~ p(z|x) for chosen objects (default 100) and records, for every
point of a 3-D grid, the fraction f of decoded samples that put a superquadric there. f = 1 is consensus
(usually the observed part), 0 < f < 1 is where the guesses disagree.

```
python occupancy_heatmap.py --ckpt ../results/models/latent_e20_chair/ckpt.pt \
    --val data/cache/val_chair_topcut.pt --ids c877660e b467cd6b --samples 200 --temperature 3 --grid 56 --out heatmaps/
```

Each PNG has two views, in six columns: input | prior mean | f on the grid (faint = rare, dark = most samples)
| the ambiguous band only (0.1 ≤ f ≤ 0.9) | side and front projections of f | GT inside points. Each object
also gets an `.npz` with the grid and f. `heatmap_summary.json` gives, per object, the IoU of the prior mean, of the
consensus shape {f ≥ 0.5}, and the min/mean/max of the per-sample IoUs.

## Tests

```bash
../multi-head-superflex/.venv/bin/python -m pytest tests -q     # CPU, ~30 s
```

The tests cover:
- exact reproduction of SuperFlex at initialisation, for every conditioning mode;
- loading the robust checkpoint;
- sample folding order, fixed-code determinism and the standard-normal prior;
- the KL formula against `torch.distributions`, β annealing and free bits;
- gradients reaching every latent module;
- the posterior input;
- the full-shape information path, using the reconstruction loss only. Two complete shapes behind
  the same partial input must give different codes and different assemblies, and reconstruction
  must send a gradient to the posterior. There is also a check that the posterior starts with a
  small σ;
- an end-to-end run: tiny caches → one training epoch → evaluation with test-time refinement and
  rendering.

## Files

- `lvsf/model.py`: `LatentSuperFlex`, `FullShapeEncoder`, `ParamSetEncoder`, `full_shape_points`, `gt_param_set`
- `lvsf/loss.py`: `LatentLoss`, `kl_normal`
- `train_latent.py`: training loop. Configs are merged over the MHP `train.yaml`.
- `evaluate.py`: `PriorSampler` (prior samples as hypotheses), the MHP metrics, a latent block, renders
- `configs/latent.yaml`: the final run configuration (merged over the MHP `train.yaml`)
- `occupancy_heatmap.py`: occupancy heat maps over many prior samples
- `docs/development_history.md`: runs L1-L9
