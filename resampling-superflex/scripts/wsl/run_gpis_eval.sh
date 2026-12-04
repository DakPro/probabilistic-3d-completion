#!/bin/bash
# Team metrics with the shared team script (model-evaluation-standard/eval.py), on the GPU.
#   bash run_gpis_eval.sh NAME MODEL [K] [CACHE_NAME] [extra args for eval.py, e.g. --max_objects 5]
#   MODEL: deterministic (robust SuperFlex, use K=1) | resampling-gpis
#   CACHE_NAME defaults to the standard cache from model-evaluation-standard/build_cache.py.
# Output: $DATA/out/eval/NAME.json, log in NAME.log.
set -e
source "$(dirname "$0")/env.sh"
NAME=$1; MODEL=$2; K=${3:-10}; CACHE="$DATA/cache/${4:-val_chair_occluded.pt}"; shift 4 || shift $#
mkdir -p "$DATA/out/eval"
cd "$REPO"
python model-evaluation-standard/eval.py --model "$MODEL" --ckpt "$CKPT/ckpt.pt" --config "$CKPT/config.yaml" \
    --partial_cache "$CACHE" --K "$K" --out "$DATA/out/eval/$NAME.json" "$@" 2>&1 | tee "$DATA/out/eval/$NAME.log"
