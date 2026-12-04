# diffusion-on-superflex

The unconditional prior trained in [`../flex-diffusion`](../flex-diffusion) applied to the primitives that the **robust
SuperFlex** predicts for a partial chair scan: noise them to `t*`, denoise, K times. Nothing is trained here.

It is a thin wrapper: model loading, SuperFlex init, frames, tokens, reverse diffusion and noise seeding are
`flex_diffusion`'s, imported. With `anchor=True` the output is bit-identical to flex-diffusion's completion adapter
(tested). The difference is the default: **no anchoring**.

```
x_in -> robust SuperFlex -> flex frame -> volume-sorted 16 x 23 tokens -> noise to t_star -> reverse diffusion
     -> decode -> back to x_in's frame
```

```
configs/chair.yaml          inherits ../flex-diffusion/configs/chair.yaml (paths, checkpoint location)
diffusion_on_superflex/
  complete.py   settings, DiffusionOnSuperflexSampler (eval.py Sampler + API), load, register, run_eval, run_gallery
  data.py       load_cache / get_object (team caches, as eval.py)
  viz.py        overlay figure and panel helpers
tests/          CPU pytest; builds its own tiny random-weight checkpoint and synthetic cache
results/        layout check figures only (barely trained smoke model, synthetic scans): not results
```

## Setup (Colab)

Same environment as flex-diffusion (its notebooks' setup cell: dependencies, Cython sampler, `SUPERFLEX_PVCNN=torch`,
Drive mounted, `FLEX_ROOT=MyDrive/mvp-cache/flex-diffusion`). Then:

```python
import sys; sys.path.insert(0, "diffusion-approaches/diffusion-on-superflex")    # from the repo root
import diffusion_on_superflex as D

CKPT  = "/content/drive/MyDrive/mvp-cache/flex-diffusion/runs/chair_main/last.pt"
CACHE = "data/cache/val_chair_occluded.pt"          # model-evaluation-standard/build_cache.py
```

## Python API

```python
model = D.load(CKPT)                      # once. D.load() takes $FLEX_ROOT/runs/chair_main/last.pt
ds    = D.load_cache(CACHE)
obj   = D.get_object(ds, 3)               # x_in, surface, q_pts, q_occ, model_id, index

res = model.complete(obj["x_in"], K=10, seed=0 + 3)     # seed S + i = eval.py --seed S, object i
res.before             # B=1   raw robust SuperFlex primitives
res.before_roundtrip   # B=1   the same after the token codec round trip
res.completions        # B=K   denoised completions
```

All three are SuperFlex param dicts **in x_in's frame**, float32, on x_in's device: `scale (B,16,3)`, `shape (B,16,2)`,
`rotate (B,16,3,3)`, `trans (B,16,3)`, `exist (B,16,1)`, `tapering (B,16,2)`, `bending_k (B,16,3)`,
`bending_a (B,16,3)`.

**What "before" is.** `before` is the **raw SuperFlex output**, not the codec round trip: native slot order, after flex's
`SuperFlexInit` (existence thresholded at 0.5, then `sanitize`: clamps to valid ranges, orthonormal rotations, bends
below SuperFlex's own skip threshold zeroed). `before_roundtrip` is what the diffusion actually starts from: slots
sorted by volume, decode clamps applied. It is computed on first access, so it does not add to eval.py's inference time.

Also on `res`: `anchored` (16 bools, volume-sorted slots), `seed`, `noise_seed`, `t_start` (grid timestep used),
`n_steps` (reverse steps), `settings`.

## Settings

Defaults < config section `diffusion_on_superflex` < keyword arguments of `load` (eval.py / viewer: `--sampler_args`)
< per-call keywords of `model.complete`.

| key | default | meaning |
|---|---|---|
| `anchor` | `False` | RePaint anchoring of well-supported slots (flex-diffusion's behaviour when `True`) |
| `noise` | `True` | `False`: SuperFlex's tokens are used as they are as x_t at `t_star`, and the reverse steps are deterministic (DDIM). All K results are identical |
| `t_star` | 400 | noise level, 0 .. 999. The start is the largest grid step <= t_star (400 -> 394, 40 steps) |
| `steps` | 100 | size of the respaced reverse grid |
| `seed` | 0 | offset added to the noise seed (load time only; `complete(seed=...)` is the per-call seed) |
| `tau`, `cover_min`, `n_min` | 0.02, 0.3, 0.02 | used only with `anchor=True` |
| `superflex_ckpt`, `superflex_cfg` | robust | load time only |

```python
model.complete(x, 10, seed=0, t_star=200)
model.complete(x, 10, seed=0, anchor=True)
```

**Seeds.** `complete(x, K, seed=s)` gives what eval.py gets after `torch.manual_seed(s)`, and leaves the global RNG
untouched; `seed=None` draws from the global RNG. The K noises are one block, so K=3 is not a prefix of K=10.

## eval.py and the 3-D viewer

`samplers.py` is not edited; the sampler is registered at runtime, so run the team scripts through these wrappers (the
scripts called directly do not know `--model diffusion-on-superflex`).

```python
D.run_eval(["--ckpt", CKPT, "--partial_cache", CACHE, "--K", 10, "--out", "results_dosf_k10.json"])
D.run_gallery(["--ckpt", CKPT, "--partial_cache", CACHE, "--K", 10, "--lim", "auto", "--out_prefix", "figs/dosf"])
```

`--config` defaults to `configs/chair.yaml` here. `--sampler_args '{"t_star": 600}'` changes settings.
`render_3d_gallery.py` currently calls an `occupancy_per_completion` it does not define; `run_gallery` supplies it at
runtime while it is missing (eval.py's definition: inside any active primitive).

## Scripts (from the repo root)

```bash
S=diffusion-approaches/diffusion-on-superflex/scripts
# 100 chairs spread over the cache, K=1; the 4 with the largest net gain in union volume (--rank_by gross: added only)
python $S/top_added_volume.py --ckpt $CKPT --cache $CACHE --out_dir figs/top_volume
# fit before vs after denoising on those 4, K=1 (or --indices a b c d)
python $S/compare_before_after.py --ckpt $CKPT --cache $CACHE --from_json figs/top_volume/top_indices.json --out_dir figs/before_after
```

Pass the same `--t_star` / `--steps` / `--anchor` to both. "Before" is `before_roundtrip` in the volume script and the
raw SuperFlex output in the comparison script.

## Overlay view

Panels per object: input | all K completions on one axes | medoid | ground-truth surface.

```python
D.run_overlay(model, CACHE, [3, 17, 42], "figs/overlay.png", K=10, seed=0, alpha=0.1)

# or from your own data / for your own layouts (ax: a matplotlib 3-D axes, lim: half-width)
D.overlay_figure({"x_in": x, "completions": res.completions, "surface": gt, "label": "#3"}, "one.png")
D.draw_input_panel(ax, x_in, lim, title)
D.draw_overlay_panel(ax, completions, lim, title, alpha=0.1, color=None)
D.draw_mesh_panel(ax, params, lim, title, i=0)          # e.g. res.before
D.draw_surface_panel(ax, surface, lim, title)
D.medoid_index(completions)                             # as eval.py: smallest summed pairwise Chamfer-L1
D.row_limit(x_in, surface, completions)                 # overlay_figure's lim; far strays are cut off
```

All faces of all completions go into one `Poly3DCollection`. Corresponding primitives share a colour, and the medoid
panel uses the same colours. Correspondence is by surface distance (`viz.match_primitives`, within 0.08), not by slot
number. Pass `color="#2f6db5"` to `overlay_figure` for one colour. At opacity 0.1 and K=10 the places where
completions agree are close to solid (each line of sight crosses 20 or more faces); lower `alpha` (e.g. 0.03) to see
more of the spread. Darkness also counts primitives overlapping within one completion.

The medoid uses eval.py's surface sampling, which is random, so a near-tie can be broken differently from an eval.py run.

## Notebook

`notebooks/diffusion_on_superflex_colab.ipynb` (Colab T4, *Run all*): flex-diffusion data prepare, training that resumes
from `runs/<run>/last.pt`, the team cache, both scripts, the overlay view, a noise-seed comparison and, off by default,
`eval.py` and the prior metrics. Settings are in its Config cell. It clones branch `diffusion`, so only pushed code runs.
Outputs: `MyDrive/mvp-cache/diffusion-on-superflex/`. Tested on CPU with a tiny model and a synthetic cache only.

## Tests

```bash
cd diffusion-approaches/diffusion-on-superflex && python -m pytest -q tests
DOSF_TEST_CKPT=/path/last.pt python -m pytest -q tests      # with a real flex checkpoint
```

Needs the built Cython sampler (`SUPERFLEX_REPO` may point at a built copy of `latent-variable-superflex`). The tests
set `FLEX_ROOT` to a temp directory.

## Verified / not verified

Verified on CPU (aarch64, Python 3.10, torch 2.5.1): the 10 tests, with a random-weight checkpoint and with the smoke
checkpoint of `../diffusion-comparison/local/e2e`; `run_eval`, `run_gallery`, `run_overlay` on a synthetic cache in
build_cache.py's format made from the pseudo-GT.

Not verified: anything on a GPU or Colab; the trained `chair_main` checkpoint; the real `val_chair_occluded.pt`. There
are no quality numbers yet.

## Notes

- Without anchoring nothing ties a completion to the scan except the SDEdit start: at high `t_star` the visible parts can
  move or disappear. Check `A2_ucd_*` across `t_star`.
- As in flex-diffusion, the first run writes `frame_stats.json` into the config's `data_dir` (under `FLEX_ROOT`).
