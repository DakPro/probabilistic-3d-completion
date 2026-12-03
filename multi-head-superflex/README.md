<p align="center">
 <h1 align="center">SuperFlex: Deformable Superquadrics for Point Cloud Decomposition</h2></h1>
<p align="center">
<a href="https://gabrieltavernini.github.io/">Gabriel Tavernini</a><sup>1*</sup>,
<a href="https://elisabettafedele.github.io/">Elisabetta Fedele</a><sup>1*</sup>,
<a href="https://sites.google.com/site/tiagonovellodebrito">Tiago Novello</a><sup>2,3</sup>,
<a href="https://geometry.stanford.edu/?member=guibas">Leonidas Guibas</a><sup>2</sup>,
<a href="https://people.inf.ethz.ch/pomarc/">Marc Pollefeys</a><sup>1</sup>,
<a href="https://francisengelmann.github.io/">Francis Engelmann</a><sup>4</sup>
<br>
<sup>1</sup>ETH Zurich,
<sup>2</sup>Stanford University,
<sup>3</sup>IMPA
<sup>4</sup>USI Lugano <br>
</p>
<h2 align="center">ECCV 2026</h2>
<h3 align="center"><a href="https://github.com/gabrieltavernini/superflex">Code</a> | <a href="https://arxiv.org/abs/2607.01015">Paper</a> | <a href="https://superflex3d.github.io">Project Page</a> </h3>
<div align="center"></div>
</p>
<p align="center"> 
<a href="">
<img src="https://superflex3d.github.io/static/figures/teaser.jpg" alt="Logo" width="100%">
</a>
</p>
<p align="center">
<strong>SuperFlex</strong> expands the expressive power and applicability of superquadric decompositions by utilizing tapering and bending.
</p>
<br>


## 🚀 Quick Start

### Environment Setup

Clone the repository and set up the environment:

```bash
git clone git@github.com:GabrielTavernini/superflex.git
cd superflex

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Build sampler (required for training only)
python setup_sampler.py build_ext --inplace
```

### Download Pre-trained Models

Download the checkpoints:

```bash
bash scripts/download_checkpoints.sh
```

Alternatively, you can download the individual folders using the links below.

| Dataset | Deformations | Robust | Supervised | Link |
|:--------|:--------:|:-----------:|:-----:|:-----|
| ShapeNet | ❌ | ❌ | ❌ | [base](https://drive.google.com/drive/folders/1yz4rwho0rsQGb5pEQcPIucZUjohOlfBN?usp=sharing) |
| ShapeNet | ✅ | ❌ | ❌ | [superflex](https://drive.google.com/drive/folders/1Ospu8mFz4kEQf5a6pnOOx87z-xWR6kQe?usp=sharing) |
| ShapeNet + ASE | ✅ | ✅ | ❌ |[robust unsup.](https://drive.google.com/drive/folders/1bw-HHwQYKC62uUHF9t8QVdx_XVibESQb?usp=sharing) |
| ShapeNet + ASE | ✅ | ✅ | ✅ |[robust](https://drive.google.com/drive/folders/1cHbtZLToQRontte6CyzvQpL5IHUqk-x4?usp=sharing) |

### Inference Example
Once downloaded the checkpoints you can run an inference example by doing:
```bash
python demo_viser.py
```

<p align="center">
  <img src="https://superflex3d.github.io/static/figures/viser/demo0.jpg" width="32%" />
  <img src="https://superflex3d.github.io/static/figures/viser/demo1.jpg" width="32%" />
  <img src="https://superflex3d.github.io/static/figures/viser/demo2.jpg" width="32%" />
</p>

### Optimization Example
You can run an optimization example by doing:
```bash
python demo_optimization.py
```

<p align="center">
  <img src="https://superflex3d.github.io/static/figures/viser/optimization_start.jpg" width="49%" />
  <img src="https://superflex3d.github.io/static/figures/viser/optimization_end.jpg" width="49%" />
</p>

## 🪑 Inference on ShapeNet 

### Download Data

Download the ShapeNet dataset (73.4 GB):

```bash
bash scripts/download_shapenet.sh
```

The dataset will be saved to `data/ShapeNet/`. After having downloaded ShapeNet and the checkpoints, the following project structure is expected:
```
superflex/
├── checkpoints/          # Checkpoints storage
│   ├── unsup_robust/     # Checkpoint and config for unsup_robust
│   ├── robust/           # Checkpoint and config for robust
│   └── superflex/        # Checkpoint and config for superflex
├── data/                 # Dataset storage
│   └── ShapeNet/         # ShapeNet dataset
├── examples/             # Inference example
│   └── chair.glb         # ABO chair mesh
│   └── lamp.ply          # ShapeNet lamp pointcloud
├── scripts/              # Utility scripts
├── superflex/            # Main package
├── train/                # Training scripts
└── requirements.txt      # Dependencies
```
### Inference and visualization on test set

Generate and visualize results on ShapeNet test set:
```bash
bash scripts/run_on_shapenet.sh 
```
> **Note:** Saving the .npz file and mesh generation may take time depending on the size of the dataset and of the chosen resolution for the superquadrics, respectively.

### Optimization

Optimize and visualize results on ShapeNet test set:
```bash
bash scripts/run_optimization.sh 
```

### Training (optional)

If you want to retrain the network yourself you can either opt for single or multi-gpu training as follows.

**Single GPU training:**
```bash
python train/train.py
```

**Multi-GPU training (4 GPUs):**
```bash
torchrun --nproc_per_node=4 train/train.py
```
> **Note:** Weights & Biases is disabled by default but you can activate it in the [training config](configs/train.yaml).



## 🎲 Multi-hypothesis completion (MHP, Group 1 approach A)

This folder is SuperFlex (above) extended by our approach A. From one partial point cloud the model
predicts **K = 3 alternative primitive assemblies**, each with a probability. Where the hypotheses
disagree (typically the unobserved part, e.g. a cut-off chair back) is the uncertainty estimate.
The latent-variable model (approach B, `../ben-latent-variable/`) imports the `superflex` package
from this folder. The development history (runs E0-E13, ablations) is in
[docs/mhp_development_history.md](docs/mhp_development_history.md).

What we added to SuperFlex:

| file | what |
|---|---|
| `superflex/superflex.py` (`decoder.n_hypotheses`, `hyp_heads`, `score_*`) | K hypotheses folded into the batch; per-hypothesis query embeddings and primitive heads; a score head |
| `superflex/utils/hypotheses.py` | selecting / indexing hypotheses in the folded batch |
| `superflex/loss/loss.py` (`LossMultiHypothesis`, `loss.type: mh_geom`) | relaxed winner-takes-all over the hypotheses, winner chosen on the unobserved region, score head trained on the winner |
| `superflex/data/cache.py` | precomputed train/val caches: single-view (`partial`), top-cut (`topcut`), mixed training |
| `superflex/utils/uncertainty.py`, `scripts/uncertainty_eval.py` | disagreement, sparsification/AUSE, point AUROC, calibration |
| `superflex/tto.py` | optional test-time refinement on the visible input points |
| `scripts/mhp_demo.py`, `scripts/export_mhp_model.py` | run a packaged model on one point cloud; package a training checkpoint |
| `tests/` | CPU-only tests of all of the above (`python -m pytest tests -q`) |

### Setup

```bash
cd multi-head-superflex
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps   # (requirements-optional.txt: only for upstream data prep / scenes)
python setup_sampler.py build_ext --inplace          # C++ surface sampler (training + eval)
(cd ../latent-variable-superflex && python setup_sampler.py build_ext --inplace)   # the copy model-evaluation-standard/eval.py imports
bash scripts/download_checkpoints.sh                  # robust SuperFlex: the starting point for training
bash scripts/link_pseudo_gt.sh                        # pseudo-GT superquadric fits, for training only
```

No GPU is needed for the demo, the evaluation of a few objects or the tests: without CUDA the scripts
swap in pure-PyTorch versions of the PVCNN ops (for other scripts prefix them with
`python scripts/cpu_run.py`). Training needs a GPU (a T4 is enough).

### Pretrained models

In `../results/models/` (weights only, 8-10 MB each; `meta.json` has the source run, git commit and
the final metrics):

| folder | model |
|---|---|
| `mhp_e20_chair/` | **approach A, final**: K = 3, trained 20 epochs (run `e11_k3_mixed_nodrop_e20`) |
| `k1_e20_chair/` | deterministic baseline: the same network and training with K = 1 (run `e11k1_mixed_e20`) |
| `latent_e20_chair/` | approach B, final (see `../ben-latent-variable/`) |

The full training checkpoints (with optimizer state, to resume) are in `../results/checkpoints/`.
`examples/` in each folder holds input point clouds (`.ply`) of validation chairs, top-cut and single-view.

### Run it (CPU or GPU)

```bash
python scripts/mhp_demo.py --model ../results/models/mhp_e20_chair \
    --input ../results/models/mhp_e20_chair/examples/val_chair_topcut_b467cd6b.ply --out demo_out
```

This writes `hypothesis_{0,1,2}.ply` (superquadric meshes), `hypotheses.png` (input, hypotheses sorted
by probability, disagreement map; two views) and `summary.json` (probabilities, pairwise IoU between
hypotheses, disagreement). The same script runs the latent model (`--model ../results/models/latent_e20_chair
--samples 4`). Any `.ply/.obj/.glb/.npy` point cloud works; inputs are expected in the ShapeNet
normalised frame (y up). Use `--normalize` for arbitrary scans and `--z-up` for z-up data.
`--tto` adds test-time refinement of every hypothesis on the visible points (about +0.03 IoU).

### Evaluate

The project's shared evaluation is `../model-evaluation-standard/eval.py` (metrics A1-A3, B1-B3; see
its README), on the standard caches made by `build_cache.py` (chair, ONet val split, 677 objects;
`occluded` = Occluded ShapeNet, `topcut`, `partial`). From the repository root:

```bash
M=results/models/mhp_e20_chair
python model-evaluation-standard/build_cache.py --shapenet /path/to/ShapeNet --condition topcut
python model-evaluation-standard/eval.py --model multi-head --ckpt $M/ckpt.pt --config $M/config.yaml \
    --K 3 --partial_cache data/cache/val_chair_topcut.pt --out mhp__topcut.json
# the K=1 baseline: run deterministic models at --K 1
python model-evaluation-standard/eval.py --model multi-head --ckpt results/models/k1_e20_chair/ckpt.pt \
    --config results/models/k1_e20_chair/config.yaml --K 1 --partial_cache data/cache/val_chair_topcut.pt --out k1__topcut.json
python model-evaluation-standard/compare_results.py mhp__topcut.json k1__topcut.json   # per-object paired comparison
```

Our results, the commands for the report figures and the learning curves are in
[../results/README.md](../results/README.md). Final results (epoch 20, 677 chairs each):

| model | set | medoid IoU ↑ | unseen IoU ↑ | energy score ↓ | error AUROC ↑ | rel. AUSE ↓ |
|---|---|---|---|---|---|---|
| K=1 baseline | occluded / top-cut / partial | .532 / .549 / .519 | .428 / .395 / .364 | .0266 / .0459 / .0290 | - | - |
| **MHP (K=3)** | occluded / top-cut / partial | .529 / .545 / .513 | .419 / .380 / .347 | .0155 / .0297 / .0178 | .619 / .629 / .628 | .760 / .731 / .742 |
| Latent (K=10) | occluded / top-cut / partial | .528 / .547 / .520 | .422 / .395 / .363 | .0165 / .0302 / .0185 | .621 / .673 / .618 | .758 / .635 / .764 |

MHP's own diagnostics (top-1 / best-of-K IoU, win rates, score-head calibration, the case gallery used
during development) are `scripts/uncertainty_eval.py`, `scripts/eval_cached.py` and
`scripts/case_gallery.py`; see the development history for how they were used.

### Train

Fine-tunes the robust SuperFlex checkpoint on mixed single-view and top-cut chairs. Build the
training caches once (CPU; ShapeNet in the ONet format under `shapenet.path`, default `data/ShapeNet`):

```bash
python -m superflex.data.cache --split train --variant partial --out data/cache/train_chair_partial.pt
python -m superflex.data.cache --split train --variant topcut  --out data/cache/train_chair_topcut.pt
python -m superflex.data.cache --split val   --variant topcut  --out data/cache/val_chair_topcut.pt   # monitoring
```

Then (about 85 min on an L4 for 20 epochs; checkpoints in `checkpoints/<run_name>/epoch_N.pt`):

```bash
python train/train.py --config-name multihypothesis/train run_name=e11_k3_mixed_nodrop_e20 \
    dataset=shapenet_cached 'shapenet.categories=[03001627]' \
    superflex.decoder.n_hypotheses=3 superflex.decoder.hyp_emb_std=1.0 \
    superflex.decoder.score_detach=true superflex.decoder.score_hidden=128 \
    superflex.decoder.hyp_heads=true superflex.decoder.score_params=true superflex.decoder.dropout=0.0 \
    loss.wta_epsilon_start=0.667 loss.wta_epsilon=0.05 loss.wta_select=unobserved loss.score_soft_temp=0.02 \
    'cache.train=[data/cache/train_chair_partial.pt,data/cache/train_chair_topcut.pt]' \
    cache.val=data/cache/val_chair_topcut.pt trainer.num_epochs=20 \
    trainer.evaluate_every_n_epochs=1 trainer.save_every_n_epochs=1 trainer.num_workers=0
```

The K=1 baseline is the same command with `superflex.decoder.n_hypotheses=1 loss.K=1 loss.type=geom`
(run `e11k1_mixed_e20`). Package a checkpoint for the demo with
`python scripts/export_mhp_model.py --ckpt checkpoints/<run>/epoch_20.pt --config checkpoints/<run>/config.yaml --k 3 --out <folder>`.
`config.yaml` next to each checkpoint in `../results/checkpoints/` is the exact record of the run.

Tests: `python -m pytest tests -q` (CPU-only, about 30 s).

**Likelihood view (Neural-Process style).** `scripts/likelihood_eval.py` scores a checkpoint by the
predictive log-likelihood of the GT occupancy, reading the K hypotheses as a mixture with the score
head as its weights (soft occupancy temperature and floor fitted on half the objects). Its
`score_gain_nats` is how much the learned probabilities beat uniform ones (0 = no information).
`loss.wta_mode=mixture` trains the score head on the tempered mixture likelihood (gradient pi - r)
and weights each hypothesis' geometry loss by its responsibility r (`loss.mix_temp`, `mix_tau`,
`mix_floor`, `mix_prior`); see `superflex/utils/likelihood.py`.

## 🏡 Inference on Full Scenes 
We assume you have the .ply files of all the segmented objects in a single folder OBJECTS_SCENE_DIR. Fill required fields in the [script](scripts/run_on_scene.sh), following the given instructions. Now you are ready to run inference by doing:
```bash
bash scripts/run_on_scene.sh 
```

## 🙏  Acknowledgements
We adapted some codes from some awesome repositories including [superquadric_parsing](https://github.com/paschalidoud/superquadric_parsing), [CuboidAbstractionViaSeg](https://github.com/SilenKZYoung/CuboidAbstractionViaSeg), [volumentations](https://github.com/kumuji/volumentations), [LION](https://github.com/nv-tlabs/LION), [occupancy_networks](https://github.com/autonomousvision/occupancy_networks), and [convolutional_occupancy_networks](https://github.com/autonomousvision/convolutional_occupancy_networks). Thanks for making codes and data public available.

## 🤝 Contributing

We welcome contributions! Please feel free to submit issues, feature requests, or pull requests. For more specific questions or collaborations, please contact [Gabriel](mailto:gtavernini@ethz.ch) and [Elisabetta](mailto:efedele@ethz.ch).
