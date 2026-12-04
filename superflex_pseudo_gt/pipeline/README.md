# Pipeline that produced the pseudo-GT

These scripts wrap the **unmodified** upstream SuperFlex evaluation code (commit 15b63b2): `to_npz` gives
the network's initial fit, `optimize` refines each object, and `evaluate` computes the metrics. The only
upstream change is a one-line build fix for AMD GPUs (below). The results were made on an AMD RX 9070 XT
(ROCm 7.2.1 under WSL2), but nothing here is AMD-specific apart from that patch and `requirements-rocm.txt`.

## Setup

The scripts expect to sit **in the root of a SuperFlex checkout**, next to `superflex/`, `data/` and
`checkpoints/`. They `cd` to their own folder and run `python -m superflex.evaluate....`. Copy them into
the checkout; they don't run from here.

1. **AMD only:** apply the patch (`git apply rocm_backend.patch`). It adds the `src/` folder to the include
   paths when the custom kernels are compiled, so hipify also converts the `.cuh`/`.hpp` headers. Without
   it the kernels fail to build on ROCm. `multi-head-superflex/` needs the same line to run on AMD.
2. Install the dependencies (`requirements-rocm.txt` plus a matching PyTorch build). `python smoke_test.py`
   checks the GPU, the custom kernels and the pretrained model.
3. Put the pretrained weights at `checkpoints/superflex/ckpt.pt` (or `epoch_1000.pt`).
4. `python download_shapenet_subset.py --out data` downloads only the chair, table and car folders of the
   Occupancy Networks ShapeNet zip (about 37 GB instead of 73 GB), using HTTP range requests. It is resumable.
5. `python prepare_fps.py` writes `pointcloud_4096.npz` (farthest-point samples) for each object. It
   replaces upstream `superflex/data/prepare_shapenet.py`, which needs `torch_cluster`, a package with
   no ROCm build.

## Running

```
bash start_pseudo_gt.sh    # start or resume in the background
bash progress.sh           # chunks done per category/split, average IoU
bash stop_pseudo_gt.sh     # pause; loses at most the shard in progress
python merge_outputs.py    # once everything is done: writes data/output_npz/exp3/iou_tb/{train,val}.npz + csv
```

`run_pseudo_gt.sh` does the work; `start_pseudo_gt.sh` runs it in the background with up to 3 passes.
Per category and split it:

1. runs `to_npz` once over all objects (the network's initial fits);
2. cuts the objects into 64-object shards. Each shard is a small ShapeNet-style folder in `data/shards/`
   with symlinks to the real object folders, and `slice_npz.py` gives each shard its part of the initial
   fits;
3. runs `optimize` and then `evaluate` on each shard, writing to `data/output_npz/pgt_<cat>_<split>_s<k>/`.

Each finished stage leaves a marker file and is skipped on re-runs, which is what makes pausing safe. A
stage that fails or runs past 45 minutes is logged and skipped, and retried on the next pass. The run stops
with exit code 2 if PyTorch sees no GPU or 3 stages fail in a row. Logs go to `logs/pipeline.log`.

`merge_outputs.py` combines the shards into the files the training config expects and prints the quality
table. It refuses to merge a category until every object in its `.lst` is present. Pass `--cats` and
`--splits` to merge a subset. `merge_train_full.sh` made the full `train.npz` (both write to a temp folder first so the val
`summary.md` isn't overwritten).

All settings are environment variables at the top of `run_pseudo_gt.sh`, for example
`CATS=02958343 SPLITS=val bash run_pseudo_gt.sh`, and `DRY_RUN=1` prints the composed Hydra configs.

## Settings and why

| Setting | Value | Upstream | Why |
|---|---|---|---|
| Optimisation steps (`NUM_EPOCHS`) | 250 | 1000 | 4x faster; on a car test mean IoU was 0.838 vs 0.845 |
| Objects optimised together (`OPT_BS`) | 8 | | about 0.75 GB of GPU memory per object; the GPU is already fully used at 2; 32 ran out of 16 GB |
| Occupancy points in the refinement loss | all 100k per object | | a random 20k per step was also tested (`opt_experiment.py`); all 100k was kept |
| `torch.compile` | off (`TORCHDYNAMO_DISABLE=1`) | on | hangs on this GPU (gfx1201) for the heaviest functions, and gives no speed-up for the rest |
| Shard size | 64 objects | | about 5.4 min each at these settings |

At these settings the three categories (val + train, 18,228 objects) take about 26 hours on the RX 9070 XT.

`experiments/` has the throwaway scripts behind these choices: `bench_optimize.py` (speed per batch size)
and `opt_experiment.py` (steps vs IoU).
They are kept for reference only.
