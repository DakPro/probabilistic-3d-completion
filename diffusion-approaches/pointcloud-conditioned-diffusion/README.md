# pointcloud-conditioned-diffusion

Given a partial chair scan, draws K full 16-primitive SuperFlex superquadric assemblies.

![architecture](figures/pccd_architecture.png)

A 1D U-Net (base 32) denoises the 16 x 23 slot tokens. The scan is read once: robust SuperFlex's frozen PVCNN gives
point features, and its decoder (fine-tuned at 0.1x lr) turns them into 16 x 64 slot notes that are concatenated to
x_t. v-prediction, cosine schedule, CFG (null notes, p_uncond 0.15), DDIM-50 with EMA. 3.7M trainable parameters.

**Data:** the team's caches, as the other approaches: `mvp-cache/cache/train_chair.pt` for training,
`val_chair_partial.pt` for validation (built by `scripts-Colab/build_cache.ipynb`). The token codec is fitted on the
training cache (`mvp-cache/pccd/codec_train_chair.pt`).

## Layout

- `pc_cond_diffusion/`: `model.py` (network), `diffusion.py` (loss, sampler), `train.py`, `sample.py` (sampler,
  eval adapter, sweeps), `data.py` (cache loading, codec fit, checks), `tokens.py` (codec, geometry), `inputs.py`
- `configs/`: `chair.yaml` (20 epochs), `chair_500ep.yaml` (500 epochs), `smoke.yaml`
- `notebooks/`: `00_data` (codec + checks), `01_train`, `02_sample_eval`, `run_all` (all three; set `EPOCHS`)
- `scripts/`: `show_completions.py`, `report_figures.py`
- `tests/test_model.py`: `SUPERFLEX_PVCNN=torch python -m pytest tests -q` (CPU, ~10 min; `-m "not slow"` skips the
  training run)

## Running

On Colab, run `run_all.ipynb` (or 00 -> 01 -> 02). After a disconnect set `OVERWRITE = False` to resume from
`last.pt`. Runs go to `mvp-cache/pccd/runs/<train.out_dir>`, evaluations to `mvp-cache/pccd/eval/<run>/`.
Config overrides use `__` for nesting, e.g. `train.run('configs/chair.yaml', train__p_uncond=0.1)`.

For the command-line `eval.py`, register the sampler in `model-evaluation-standard/samplers.py`:

```python
def _pc_cond_diffusion(ckpt_path: str, cfg_path: str, device: str):
    sys.path.insert(0, str(PARENT_DIR / "diffusion-approaches" / "pointcloud-conditioned-diffusion"))
    from pc_cond_diffusion.sample import PCCondDiffusionSampler
    return PCCondDiffusionSampler(ckpt_path, cfg_path, device)

string_to_sampler["pc-cond-diffusion"] = _pc_cond_diffusion
```

Sampling settings (guidance, steps, SDEdit) come from the `sample:` block of the config. The notebooks register it
in-process instead (`sample.run_team_script`).

## Notes

- The caches store gt bending k unscaled (ONet frame); `CacheBatches` rescales it using the pseudo-GT npz.
- The training views include yaw augmentation up to +-pi, as for every approach trained on that cache.
