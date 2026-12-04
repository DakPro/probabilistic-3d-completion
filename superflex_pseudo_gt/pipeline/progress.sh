#!/usr/bin/env bash
# Quick progress summary of the pseudo-GT run (cheap: reads only the log and marker files).
cd "$(dirname "$0")"
date "+%F %T"
if pgrep -f "[b]ash run_pseudo_gt.sh" >/dev/null; then echo "status: RUNNING"; else echo "status: not running"; fi
grep -E "ABORT|FAIL|TIMEOUT|pass finished|all done" logs/pipeline.log | tail -n 5
total_done=0; total=0
for s in val train; do for c in 03001627 04379243 02958343; do
  n=$(( ($(grep -c . data/ShapeNet/$c/$s.lst) + 63) / 64 ))
  d=$(ls data/output_npz/pgt_${c}_${s}_s*/.done_evaluate 2>/dev/null | wc -l)
  iou=$(grep -h "$c $s shard" logs/pipeline.log | grep mean_iou | awk '{s+=$NF; k++} END {if (k) printf "%.3f", s/k; else print "-"}')
  printf "%-6s %-9s %3d/%-3d chunks  avg chunk IoU %s\n" "$s" "$c" "$d" "$n" "$iou"
  total_done=$((total_done + d)); total=$((total + n))
done; done
echo "overall: $total_done/$total chunks"
tail -n 1 logs/pipeline.log
