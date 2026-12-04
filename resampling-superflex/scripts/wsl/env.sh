# Shared settings for the WSL run scripts. Override any of them by exporting it before running.
# Paths are inside WSL (Linux paths); the repo is reached through /mnt/<drive>/...
: "${REPO:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"  # team repo checkout (found from this file's location)
: "${VENV:=$HOME/superflex-venv}"                              # Python venv with torch (ROCm on this PC)
# the team's fine-tuned K=1 SuperFlex (the baseline every approach is compared with): ckpt.pt + config.yaml.
# The original robust SuperFlex is CKPT=$HOME/superflex/checkpoints/robust
: "${CKPT:=$REPO/results/models/k1_e20_chair}"
: "${SHAPENET:=$HOME/superflex/data/ShapeNet}"                 # ShapeNet (occupancy points.npz per object)
: "${PSEUDO_GT:=$HOME/superflex/data/output_npz/exp3/iou_tb}"  # pseudo-GT train/val .npz + metrics csv
: "${DATA:=$HOME/resample_data}"                               # downloads, caches and outputs for this approach
R="$REPO/resampling-superflex"
source "$VENV/bin/activate"
# ROCm in non-login shells: torch only sees the GPU with this set; torch.compile hangs on gfx1201
export HSA_ENABLE_DXG_DETECTION=1 TORCHDYNAMO_DISABLE=1
mkdir -p "$DATA/cache" "$DATA/out" "$DATA/occluded"
