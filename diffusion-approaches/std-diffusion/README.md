# std-diffusion

Unconditional diffusion prior over **standard superquadrics** for ShapeNet chairs: a reimplementation of DoSs
("Rethinking 3D Shape Generation: Diffusion over Superquadrics", Liu et al., ICML 2026). Each chair is a
volume-sorted set of superquadric tokens, denoised by a 1D U-Net. The trained prior is also used for shape
completion (stage 2) through `model-evaluation-standard/eval.py`. The sibling `flex-diffusion/` is the same model on
SuperFlex primitives.

## Notebooks (Colab, run in this order)

Each notebook starts with the same setup cell (clone, deps, mount Drive).

1. `notebooks/00_fit_superdec.ipynb` (GPU): fits superquadrics to the ShapeNet train/val chairs with SuperDec.
2. `notebooks/01_prepare.ipynb`: builds the token dataset and `report.json`.
3. `notebooks/02_train.ipynb` (T4): trains with `configs/chair.yaml`; re-run to resume after a disconnect.
4. `notebooks/03_eval.ipynb`: prior metrics, gallery, ablations, editing figure and stage-2 completion.

Tests: `python -m pytest -q tests/` (CPU). Results are in `RESULTS.md`.
