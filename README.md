# Probabilistic 3D completion

Group 1's project: completing partially scanned objects with SuperFlex superquadrics, and giving several
plausible completions instead of one, so that we can tell where the model is unsure. The report is in
`report/`.

Repository: https://github.com/DakPro/probabilistic-3d-completion

Where things are
- `report/`: the report (report.tex, references and figures)
- `multi-head-superflex/`: SuperFlex with several output heads (Approach A, Ben). Also holds the SuperFlex
  model, data caches and training code that the other approaches build on
- `ben-latent-variable/`: latent variable in the decoder (Approach B, Ben)
- `latent-variable-superflex/`: latent variable in the head layer (Approach C, Igor)
- `dan-diffusion/`: conditioned diffusion (Approach D, Dan)
- `resampling-superflex/`: point cloud resampling with a Gaussian process (Approach E, Alex)
- `superflex_pseudo_gt/`: the pseudo-ground-truth superquadric fits that robust SuperFlex is trained on, and
  the pipeline that made them (Alex)
- `model-evaluation-standard/`: the shared evaluation script (eval.py) and samplers that every approach is
  scored with, plus the cache builder and render scripts
- `results/`: evaluation outputs, training logs and the trained checkpoints behind the report's tables
- `scripts-Colab/`, `scripts-PC/`: notebooks and scripts to download the data and run SuperFlex
- `occlusion.py`: makes self-occluded partial scans, `point_cloud_visualizer.py`: views point clouds

Setup: on Colab, upload `setup_colab.ipynb` and run it. Locally, clone the repo and run `setup.sh`.