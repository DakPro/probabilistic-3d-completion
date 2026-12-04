#!/usr/bin/env bash
# Pause the pseudo-GT run: stops the run script and the stage it is running. Finished shards are kept;
# the shard in progress is redone on resume (bash start_pseudo_gt.sh).
cd "$(dirname "$0")"
pid=$(pgrep -f "[b]ash run_pseudo_gt.sh" | head -1)
if [ -z "$pid" ]; then echo "Not running."; exit 0; fi
pkill -f "[b]ash run_pseudo_gt.sh"
pkill -f "superflex.evaluate.(to_npz|optimize|evaluate)"
sleep 3
pkill -9 -f "superflex.evaluate.(to_npz|optimize|evaluate)" 2>/dev/null
echo "[$(date '+%F %T')] ==== paused by stop_pseudo_gt.sh ====" >> logs/pipeline.log
echo "Stopped. GPU is free. Resume any time with: bash ~/superflex/start_pseudo_gt.sh"
