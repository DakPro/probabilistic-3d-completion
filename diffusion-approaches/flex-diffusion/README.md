# flex-diffusion

Unconditional diffusion prior over **SuperFlex (flexible) superquadrics** for ShapeNet chairs: the DoSs model
(Liu et al., ICML 2026) with tapering and bending added to each primitive token. Each chair is a volume-sorted set of
SuperFlex tokens, denoised by a 1D U-Net. The trained prior is also used for shape completion (stage 2) through
`model-evaluation-standard/eval.py`. The sibling `std-diffusion/` is the same model on standard superquadrics.

## Notebooks (Colab, run in this order)

Each notebook starts with the same setup cell (clone, deps, mount Drive). The input fits are the SuperFlex pseudo-GT
in `superflex_pseudo_gt/results`, so there is no fitting step.

1. `notebooks/01_prepare.ipynb`: builds the token dataset, `report.json` and the reference point clouds.
2. `notebooks/02_train.ipynb` (T4): trains with `configs/chair.yaml`; re-run to resume after a disconnect.
3. `notebooks/03_eval.ipynb`: prior metrics, gallery, ablations, editing figure and stage-2 completion.

Tests: `python -m pytest -q tests` (CPU). Results are in `RESULTS.md`.
