#!/usr/bin/env bash
# Merge the full train split (chair, table, car) into iou_tb/train.npz + train_metrics.csv.
# Uses a temp folder so iou_tb/summary.md (the val table) is not overwritten.
set -euo pipefail
cd "$(dirname "$0")"
source ~/superflex-venv/bin/activate
T=data/output_npz/exp3/tmp_train_full
D=data/output_npz/exp3/iou_tb
python merge_outputs.py --splits train --out "$T"
mv "$T/train.npz" "$D/train.npz"
mv "$T/train_metrics.csv" "$D/train_metrics.csv"
mv "$T/summary.md" "$D/summary_train.md"
rmdir "$T"
echo MERGE_OK
