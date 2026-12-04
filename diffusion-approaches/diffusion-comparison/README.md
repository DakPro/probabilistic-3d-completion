# diffusion-comparison

Compares **std-diffusion** (DoSs on rigid SuperDec superquadrics, 15-dim tokens) with **flex-diffusion** (the same
model on SuperFlex superquadrics with tapering and bending, 23-dim tokens), plus the deterministic SuperFlex
baseline as a reference. It measures IoU and the team metrics, training and sampling time, and gives side-by-side
figures with ground truth.

```
compare_std_flex.py   the tool (CLI + importable: C.run(C.parse_args([...])))
compare.ipynb         thin Colab notebook (setup cell + one run call + display)
run_pipeline.py       one runtime, end to end: data (download + prepare) -> train both models -> compare
make_standins.py      CPU only: tiny fake val caches for validating the tool (writes to local/, git-ignored)
```

Nothing is re-implemented. IoU, Chamfer, A1 to B3, the surface and occupancy conversion and the cache reader come
from `model-evaluation-standard/eval.py`. The GT surface is the input cache's own `surface` points. Meshes,
shading and camera come from `render_3d_gallery.py`. Sampling, decoding and the generative metrics come from each
folder's `train.py`, `geometry.py` and `evaluate.prior_metrics`. Completion comes from each folder's
`complete.register()`. Samplers are registered at runtime, so no shared file is edited.

## Which number answers which question

The two models are **unconditional priors**. An IoU against one particular GT chair only exists once the prior is
conditioned on something. There are three separate questions:

| question | numbers | what they mean |
|---|---|---|
| **(a) How well does each prior complete a partial scan?** | `RESULTS.md` §1a: A1 medoid IoU, A3 unseen IoU, A1 CD, A2 UCD, B1 energy, B2 AUROC, B3 AUSE, best-of-K IoU | The team protocol: `eval.py` run in-process on the **same** first `--max_objects` objects of `val_chair_partial.pt`, with the same K and seed, for `std-diffusion`, `flex-diffusion` and `deterministic`. Each prior is conditioned through its folder's stage-2 adapter: an init fit on the scan (SuperDec for std, SuperFlex robust for flex), then SDEdit from t\*, with RePaint anchoring of the primitives that the visible points support. So this IoU measures **prior + adapter**, not the prior alone. The adapters differ, as each folder's PLAN describes. Each object is seeded as in `eval.main()` (`seed + i`), and the summary should match `eval.main()` (`--check_eval_main`). The deterministic baseline runs with `--det_K 1`, as eval.py's docstring says, so its B1/B2/best-of-K are "–". |
| **(b) What can each representation reach at best?** | §1b: IoU of the training fits | The fits each prior learned from: the SuperDec fits (std) and the SuperFlex pseudo-GT (flex), val split. The `iou` column of the metrics csvs (upstream evaluation on the full, clean shape): all val chairs, the ids in both sets, and the completion objects. These are not scored against the same occupancies as (a), so read them only as a rough ceiling. It is not a property of the diffusion models. |
| **(c) How good are the priors as generative models?** | §1c: 1-NNA (→50 %), COV ↑, MMD-CD ↓ | Each folder's own `evaluate.prior_metrics`, forced to the same `n`, seeds, sampling steps, points per cloud and points per primitive. The `gt` table uses **one shared reference set**: FPS-2048 of the ShapeNet val surfaces, built once and patched into both functions at runtime. The oracle rows are random decoded *train* fits vs the same reference (the representation ceiling for generation). The `fits` table scores each model against its own val fits; its references differ by design. Frames: raw ONet and LION-normalised. |
| **Training time** | §2 | Read from the run: the checkpoint's `timing` entry and `timing.jsonl` (see below), otherwise the legacy logs (marked as such). Reports wall-clock total, s/epoch, ms/step, device name, parameter count, epochs/steps done, and final/best val ε-MSE. Val ε-MSE is computed on each model's own normalised tokens, so it tracks progress and does not compare the models. |
| **Sampling time** | §2 | Seconds per shape for the reverse process at 100 steps (`--time_steps`), batch 1 and batched (`--time_batch`), on the current device. Paper: 0.6 s/shape. §1a also lists the completion time per object (all K samples, including the init fit). |

## Figures (team style: `render_3d_gallery.py` meshes, shading and camera; PNG at 300 dpi + PDF)

- `figures/completion_grid_K{K}`: one row per val chair. Columns: partial input | GT surface (the input cache's
  `surface`) | deterministic | std samples 1..n_show | std best-of-K | flex samples 1..n_show | flex best-of-K. Every
  prediction panel shows the eval.py IoU against the cache's occupancies and the CD-L1 to the GT surface. Best-of-K is
  chosen by IoU against the GT, so it is an **oracle**. Panels are centred on the origin (`setup_3d_ax`). Faces that
  leave a panel's box are dropped and the caption then says "clipped" (matplotlib 3D does not clip).
- `figures/uncond_nn`: unconditional samples of each model, each next to its nearest reference val chair. Nearest
  means smallest squared-L2 Chamfer, the CD used by 1-NNA/COV/MMD.

## One-shot pipeline (`run_pipeline.py`)

Does everything on one runtime, so the models no longer have to be trained elsewhere first. Each step checks for its
output and only does the missing work, so a re-run after a disconnect continues where it stopped (training resumes
from `runs/<run>/last.pt`). Same layout under `--root` as the Drive `mvp-cache`, so existing data and runs are reused.

1. **env**: pip deps, Cython `fast_sampler`, SuperFlex checkpoints.
2. **data**: ShapeNet chairs (only the chair `pointcloud.npz`/`points.npz`/`*.lst` of the ONet zip, fetched with
   HTTP range requests), pseudo-GT check, `val_chair_partial.pt` with `--surface` (Build_Cache, val part; the clean
   cache is built only for an existing partial cache that lacks `surface`), SuperDec fits
   (std 00), std tokens (std 01), flex tokens and mesh volumes (flex 01).
3. **train**: std and flex `chair_main`; trained means checkpoint epoch >= `train.epochs`.
4. **compare**: `compare_std_flex.run` with the `compare.ipynb` arguments.

```bash
python diffusion-approaches/diffusion-comparison/run_pipeline.py --root /content/drive/MyDrive/mvp-cache --check   # status only
python diffusion-approaches/diffusion-comparison/run_pipeline.py --root /content/drive/MyDrive/mvp-cache            # everything
python diffusion-approaches/diffusion-comparison/run_pipeline.py --root <dir> -- --K 4 --max_objects 20             # args after -- go to compare
```
On Colab, call it in-kernel so that it can mount Drive: `import run_pipeline as P; P.main(['--root', D])`. Useful
flags: `--stages data train`, `--epochs N`, `--fit_metrics val` (skips the slow train-set fit evaluation),
`--std_ckpt/--flex_ckpt` (use existing runs), `--no_train`, `--no_download`, `--std_override model.head_norm=false`.

## Caching

`--out` holds `completion/{std,flex,det}_K*_seed*_n*.pt` (per-object outdicts and scores),
`ceiling_n*_seed*.json`, `prior/` (shared reference and metric jsons), `uncond/`, `sampling_time_*.json`,
`results.json`, `RESULTS.md` and `figures/`. A stage reuses its cache unless you pass `--force <stage>`
(`--force` alone recomputes all stages). `--stages figures report` therefore redraws without resampling. The cache
names include K, seed and n, so other settings get their own files.

The `prior` stage computes its Chamfer matrices with `fast_cd.py` (one augmented matmul per block of pairs, TF32 off,
symmetric S-S / R-R matrices computed by halves, R-R reused across seeds and between the two folders; plan in
`PRIOR_SPEEDUP_PLAN.md`). It is patched at runtime into `std_diffusion.metrics.pairwise_cd` and
`flex_diffusion.metrics.cd_matrix`, so both folders' own `prior_metrics` / `oracle_metrics` run unchanged and give
the same numbers (1-NNA and COV identical, MMD within 1e-6 relative; `diffusion-approaches/diffusion-comparison/tests/test_fast_cd.py`).
Each matrix is cached under `prior/cd_cache/<sha1 A>_<sha1 B>_<kind>.pt` (about 1.8 MB at 677 x 677), keyed by the
content of the two cloud sets, so a run that disconnects resumes per matrix instead of per reference; the log shows
one `[cd #k] ... (cache miss | cache hit: ...)` line per matrix. `--cd_cache mem` keeps them in memory only,
`--cd_cache off` disables the cache, and `--no_fast_cd` runs the folders' original kernels. The prior json names and
format do not change; `results.json` records `meta.fast_cd`. Benchmark: `python diffusion-approaches/diffusion-comparison/fast_cd.py
--bench [--n 128] [--points 2048]` (old vs new time and max error on the current device).

## Run

**Colab (T4)**: open `compare.ipynb`, run the setup cell, set `STD_CKPT` / `FLEX_CKPT` (default:
`MyDrive/mvp-cache/{std,flex}-diffusion/runs/chair_main/last.pt`), then run. It needs
`MyDrive/mvp-cache/cache/val_chair_partial.pt` with GT `surface` points
(`model-evaluation-standard/build_cache.py --condition partial`; for an older cache without them also
`val_chair_clean.pt` via `--clean_cache`) and
`MyDrive/mvp-cache/shapenet/ShapeNet/03001627/<id>/pointcloud.npz`.

**CLI** (equivalent):
```bash
python diffusion-approaches/diffusion-comparison/compare_std_flex.py \
  --std_ckpt  $D/std-diffusion/runs/chair_main/last.pt --flex_ckpt $D/flex-diffusion/runs/chair_main/last.pt \
  --partial_cache /content/cache/val_chair_partial.pt \
  --shapenet_root $D/shapenet/ShapeNet --out $D/diffusion-comparison/results \
  --K 10 --max_objects 100 --seed 0 --prior_seeds 0 1 2 --prior_steps 100
```
Main options: `--device`, `--det_ckpt/--det_config` (default: the committed `checkpoints/robust`), `--no_det`,
`--std_config/--flex_config` (default: the config stored in the checkpoint), `--prior_n` (default: all val chairs
present in both sets, 677), `--n_points 2048 --per_prim 1000`, `--prior_refs gt fits`, `--n_vis`,
`--vis_indices`, `--n_show`, `--n_uncond`, `--time_batch`, `--stages`, `--force`, `--check_eval_main`, `--label`.

**CPU validation (this container; SMOKE, numbers meaningless)**:
```bash
export SUPERFLEX_PVCNN=torch
python diffusion-approaches/diffusion-comparison/make_standins.py                       # local/cache/val_chair_{partial,clean}.pt, 4 chairs
python diffusion-approaches/diffusion-comparison/compare_std_flex.py \
  --std_ckpt diffusion-approaches/std-diffusion/runs/smoke_long \
  --flex_ckpt diffusion-approaches/flex-diffusion/local/runs/smoke \
  --partial_cache diffusion-approaches/diffusion-comparison/local/cache/val_chair_partial.pt \
  --out diffusion-approaches/diffusion-comparison/local/smoke_e2e \
  --K 4 --max_objects 4 --device cpu --ref_source npz --ref_npz diffusion-approaches/std-diffusion/data/synthetic/std_val_points.npz \
  --prior_n 8 --prior_seeds 0 1 --prior_steps 20 --n_points 512 --per_prim 300 --n_uncond 3 --n_vis 2 \
  --time_batch 8 --time_single 2 --label "SMOKE (CPU stand-ins): numbers are meaningless"
```
The stand-in "ShapeNet" chairs are SuperFlex pseudo-GT assemblies. Their occupancy is the pseudo-GT's own, so the
flex ceiling IoU there is ≈ 1 by construction. The partial view is a hidden-point-removal view, and the caches are
normalised per cloud as in the real ones. The std smoke model was trained on SYNTHETIC SuperDec fits. The flex smoke
model has 312 steps and its samples explode, which shows as "clipped".

## Timing fields added to both train.py files

`../std-diffusion/std_diffusion/train.py` and `../flex-diffusion/flex_diffusion/train.py` contain the same block
(`device_name`, `WallTimer`). Per epoch it appends one line to `<run>/timing.jsonl` with `train_s` (the
optimisation loop, CUDA-synchronised), `wall_s` (the whole epoch, including validation, sampling and checkpoint
writes), `steps`, and the running totals. It also stores `timing = {train_s_total, wall_s_total, steps_timed,
sessions, device, device_name}` in every checkpoint. The totals continue across Colab resumes (they restart from
`last.pt`, so epochs re-run after a disconnect are not double-counted). Runs started before this change have no such
entry. The tool then falls back to the legacy logs: std `log.jsonl` `s_per_epoch` (sampled every `log_every`
epochs, wall-ish) and flex `log.csv` `sec_epoch` (optimisation loop). It says which source it used. Restarting a
run from `last.pt` with the new code adds the fields from that point on (`timing_note`). Both test suites pass.

## Caveats

- **GT surface and frames.** As in `eval.py`, `y_gt` is the input cache's own `surface` points, in the same frame as
  the input. For an old cache without `surface`, `--clean_cache` is the fallback: its points are in a different frame,
  so A1 CD and B1 are then off (the tool warns, and the frame check line in §1a shows it). Cached completion results
  scored against another GT source are recomputed.
- **Not available with the current viewer.** `render_3d_gallery.clean_to_partial` no longer exists, so the training
  fits are not moved into the cache frame: §1b has no eval-protocol IoU/CD of the fits, and the completion figure has
  no "GT fit" columns.
- eval.py's CD samples **all** active primitives' surfaces, including the parts hidden inside other primitives. So
  even a perfect fit has CD > 0.
- IoU of an unconditional prior exists only through the stage-2 adapter (see (a)). A difference in (a) mixes the
  prior with the adapter and its init (SuperDec vs SuperFlex robust). (b) and (c) separate the representation and
  the prior.
- `flex-diffusion` and `std-diffusion` train on different targets (pseudo-GT vs SuperDec fits) but on the same
  3,318 train ids. Their val sets are the 677 ONet val chairs; `--prior_n` defaults to the intersection.
