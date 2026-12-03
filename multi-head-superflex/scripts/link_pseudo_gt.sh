#!/usr/bin/env bash
# Wire Alex's pseudo-GT (../superflex_pseudo_gt/results) into the paths the
# training configs expect:  data/output_npz/exp3/iou_tb/{train,val}{.npz,_metrics.csv}
# Uses the full train.npz once it exists, otherwise train_partial (chair + table).
# Run from multi-head-superflex/.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../../superflex_pseudo_gt/results" && pwd)"
DST="data/output_npz/exp3/iou_tb"
mkdir -p "$DST"

train="train"
[ -f "$SRC/train.npz" ] || train="train_partial"

ln -sf "$SRC/val.npz"              "$DST/val.npz"
ln -sf "$SRC/val_metrics.csv"      "$DST/val_metrics.csv"
ln -sf "$SRC/$train.npz"           "$DST/train.npz"
ln -sf "$SRC/${train}_metrics.csv" "$DST/train_metrics.csv"

echo "pseudo-GT linked from $SRC (train source: $train)"
ls -l "$DST"
