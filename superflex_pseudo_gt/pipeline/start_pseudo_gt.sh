#!/usr/bin/env bash
# Start (or resume) the full pseudo-GT run in the background. Safe to close the terminal / VS Code afterwards.
# Finished shards are skipped, so this is also how you resume after stop_pseudo_gt.sh.
cd "$(dirname "$0")"
if pgrep -f "[b]ash run_pseudo_gt.sh" >/dev/null; then
  echo "Already running (pid $(pgrep -f '[b]ash run_pseudo_gt.sh' | head -1)). Progress: tail -f logs/pipeline.log"
  exit 0
fi
source ~/superflex-venv/bin/activate
mkdir -p logs
# Up to 3 passes: failed stages are skipped within a pass and retried by the next one.
# Exit code 2 = environment problem (no GPU / repeated failures): don't retry.
setsid nohup bash -c 'for pass in 1 2 3; do bash run_pseudo_gt.sh; rc=$?; [ $rc = 0 ] || [ $rc = 2 ] && break; done' >> logs/run.out 2>&1 < /dev/null &
sleep 1
echo "Started (pid $(pgrep -f '[b]ash run_pseudo_gt.sh' | head -1))."
echo "Progress:  tail -f ~/superflex/logs/pipeline.log"
echo "Pause:     bash ~/superflex/stop_pseudo_gt.sh   (loses at most the shard in progress)"
