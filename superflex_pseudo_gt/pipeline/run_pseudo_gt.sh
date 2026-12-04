#!/usr/bin/env bash
# Pseudo-GT superquadric fits for ShapeNet: to_npz -> optimize -> evaluate, per category, split and SHARD.
# Upstream SuperFlex scripts are called unmodified; this only sets Hydra overrides.
#
# Each (category, split) is cut into shards of SHARD_SIZE objects. A shard is a tiny ShapeNet-style folder
# (data/shards/...) holding the shard's <split>.lst plus symlinks to the real object folders, passed to
# upstream via shapenet.path. Every finished stage of every shard writes a marker and is skipped on re-run,
# so stopping the run loses at most the shard in progress.
#
#   bash start_pseudo_gt.sh / bash stop_pseudo_gt.sh                 # full run in the background, pausable
#   CATS=02958343 SPLITS=val NUM_EPOCHS=50 OUT_PREFIX=timing bash run_pseudo_gt.sh   # timing run
#   DRY_RUN=1 bash run_pseudo_gt.sh                                  # print each stage's composed config only
#
# Outputs per shard (folder = <OUT_PREFIX>_<cat>_<split>_s<k>):
#   data/output_npz/<folder>/shapenet_<split>.npz                        initial network fits
#   data/output_npz/<folder>/optim/shapenet_<split>.npz                  optimised fits
#   data/output_npz/<folder>/optim/results/shapenet_<split>_metrics.csv  per-object IoU etc.
# merge_outputs.py combines the shards into data/output_npz/exp3/iou_tb/.
set -euo pipefail
cd "$(dirname "$0")"

# ---------------- settings (override with environment variables) ----------------
CATS=${CATS:-"03001627 04379243 02958343"}     # chair table car
SPLITS=${SPLITS:-"val train"}                  # val first: small, so usable results arrive early
OUT_PREFIX=${OUT_PREFIX:-pgt}
NUM_EPOCHS=${NUM_EPOCHS:-250}                  # optimisation steps (upstream default 1000; see logs/opt_experiment.log)
OPT_BS=${OPT_BS:-8}                            # objects optimised together: ~0.75 GB each; GPU is saturated from ~2
SHARD_SIZE=${SHARD_SIZE:-64}                   # objects per shard (~4.5 min of optimisation at 250 steps)
NPZ_BS=${NPZ_BS:-64}                           # batch size for the network pass
EVAL_BS=${EVAL_BS:-16}                         # batch size for evaluation
NUM_WORKERS=${NUM_WORKERS:-4}
CKPT_DIR=${CKPT_DIR:-checkpoints/superflex}
RUN_EVAL=${RUN_EVAL:-1}
STAGE_TIMEOUT=${STAGE_TIMEOUT:-2700}           # seconds; a stage taking longer is assumed hung (optimize ~5 min)
FAILED=0; CONSEC=0
# torch.compile hangs on gfx1201 for the heavy functions and gives no speed-up for the rest
# (logs/compile_probe.log), so it is off by default.
export TORCHDYNAMO_DISABLE=${TORCHDYNAMO_DISABLE:-1}
# WSL GPU bridge: normally set in ~/.profile, which non-login shells skip; without it torch sees no GPU.
export HSA_ENABLE_DXG_DETECTION=1
export PATH=/opt/rocm/bin:$PATH
MAX_CONSEC_FAIL=${MAX_CONSEC_FAIL:-3}          # this many failures in a row = environment problem: abort
# ---------------------------------------------------------------------------------

if [ -f "$CKPT_DIR/ckpt.pt" ]; then CKPT_FILE=ckpt.pt
elif [ -f "$CKPT_DIR/epoch_1000.pt" ]; then CKPT_FILE=epoch_1000.pt
else echo "No ckpt.pt or epoch_1000.pt in $CKPT_DIR" >&2; exit 1; fi

mkdir -p logs data/output_npz data/shards
LOG=logs/pipeline.log
DRY=${DRY_RUN:-0}
log() { if [ "$DRY" = 1 ]; then echo "$*"; else echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; fi; }

if [ "$DRY" != 1 ] && ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  log "ABORT: torch sees no GPU (HSA_ENABLE_DXG_DETECTION=$HSA_ENABLE_DXG_DETECTION)"; exit 2
fi

# Run one stage unless its marker exists. Usage: stage <marker> <name> <logfile> <cmd...>
stage() {
  local marker=$1 name=$2 logfile=$3; shift 3
  if [ "$DRY" = 1 ]; then echo "## $name"; "$@" --cfg job; return 0; fi
  if [ -f "$marker" ]; then return 0; fi
  log "start $name"
  local t0=$SECONDS rc=0
  # A failing or hung stage (killed after STAGE_TIMEOUT) is logged and skipped; the run moves on and the
  # stage, having no marker, is retried on the next pass / next start.
  timeout --kill-after=60 "$STAGE_TIMEOUT" "$@" >"$logfile" 2>&1 || rc=$?
  if [ "$rc" = 0 ]; then
    CONSEC=0
    touch "$marker"
    log "done  $name in $(( (SECONDS - t0) / 60 ))m$(( (SECONDS - t0) % 60 ))s"
  else
    [ "$rc" = 124 ] && log "TIMEOUT after ${STAGE_TIMEOUT}s: $name"
    log "FAIL  $name (exit $rc) - see $logfile; skipping, will retry later"
    tail -n 20 "$logfile" | sed 's/^/      /' | tee -a "$LOG"
    FAILED=$((FAILED + 1)); CONSEC=$((CONSEC + 1))
    if [ "$CONSEC" -ge "$MAX_CONSEC_FAIL" ]; then
      log "ABORT: $CONSEC failures in a row - looks like an environment problem, not a bad shard"; exit 2
    fi
    return 1
  fi
}

# Create shard folders for one (cat, split); prints the number of shards.
make_shards() {
  local cat=$1 split=$2 lst=data/ShapeNet/$1/$2.lst
  mapfile -t ids < <(grep -v '^\s*$' "$lst")
  local n=${#ids[@]} k=0
  for ((start = 0; start < n; start += SHARD_SIZE)); do
    local root=data/shards/${split}_${cat}_s${k}
    if [ ! -f "$root/$cat/$split.lst" ]; then
      mkdir -p "$root/$cat"
      for id in "${ids[@]:start:SHARD_SIZE}"; do
        ln -sfn "$PWD/data/ShapeNet/$cat/$id" "$root/$cat/$id"
      done
      printf '%s\n' "${ids[@]:start:SHARD_SIZE}" > "$root/$cat/$split.lst.tmp"
      mv "$root/$cat/$split.lst.tmp" "$root/$cat/$split.lst"
    fi
    k=$((k + 1))
  done
  echo "$k"
}

log "==== run: CATS=[$CATS] SPLITS=[$SPLITS] OUT_PREFIX=$OUT_PREFIX NUM_EPOCHS=$NUM_EPOCHS OPT_BS=$OPT_BS" \
    "SHARD_SIZE=$SHARD_SIZE ckpt=$CKPT_DIR/$CKPT_FILE TORCHDYNAMO_DISABLE=$TORCHDYNAMO_DISABLE (pid $$) ===="

for split in $SPLITS; do
  for cat in $CATS; do
    [ -f "data/ShapeNet/$cat/$split.lst" ] || { log "missing data/ShapeNet/$cat/$split.lst"; exit 1; }
    nshards=$(make_shards "$cat" "$split")
    log "---- $cat $split: $(grep -c . "data/ShapeNet/$cat/$split.lst") objects in $nshards shards ----"
    hydra_common=( "shapenet.categories=[\"$cat\"]" "dataloader.num_workers=$NUM_WORKERS"
                   "hydra.job.chdir=False" "hydra.output_subdir=null" "hydra.run.dir=logs/hydra" )

    # 1) network prediction (initial fit) once for the whole (cat, split), then sliced into shards.
    #    save_npz.yaml uses dataloader.split and lacks use_fps.
    full=data/output_npz/${OUT_PREFIX}_${cat}_${split}
    mkdir -p "$full"
    stage "$full/.done_to_npz" "to_npz   $cat $split (all objects)" "logs/${OUT_PREFIX}_${cat}_${split}_to_npz.log" \
      python -m superflex.evaluate.to_npz dataset=shapenet "dataloader.split=$split" "+shapenet.use_fps=true" \
        "output_dir=$full" "checkpoints_folder=$CKPT_DIR" "checkpoint_file=$CKPT_FILE" \
        "dataloader.batch_size=$NPZ_BS" "${hydra_common[@]}" || continue   # no initial fits: skip this (cat, split)
    if [ "$DRY" != 1 ] && [ ! -f "$full/.done_slice" ]; then
      if python slice_npz.py "$full/shapenet_$split.npz" "$split" "data/shards/${split}_${cat}" "$full" "$nshards" "$cat" \
           >>"$LOG" 2>&1; then touch "$full/.done_slice"
      else log "FAIL  slicing $cat $split; skipping, will retry later"; FAILED=$((FAILED + 1)); continue; fi
    fi

    for ((k = 0; k < nshards; k++)); do
      folder=${OUT_PREFIX}_${cat}_${split}_s${k}
      out=data/output_npz/$folder
      tag="$cat $split shard $((k + 1))/$nshards"
      [ -f "$out/.done_evaluate" ] && [ "$RUN_EVAL" = 1 ] && continue
      mkdir -p "$out/optim/results"
      common=( "shapenet.path=data/shards/${split}_${cat}_s${k}" "${hydra_common[@]}" )

      # 2) per-object optimisation. optimize.yaml uses shapenet.split and has use_fps: true.
      stage "$out/.done_optimize" "optimize $tag" "logs/${folder}_optimize.log" \
        python -m superflex.evaluate.optimize "source_folder=$folder" "shapenet.split=$split" \
          "num_epochs=$NUM_EPOCHS" "dataloader.batch_size=$OPT_BS" "${common[@]}" || continue

      # 3) evaluation of the OPTIMISED fits (eval.yaml has no source_folder key, hence the +).
      if [ "$RUN_EVAL" = 1 ]; then
        stage "$out/.done_evaluate" "evaluate $tag" "logs/${folder}_evaluate.log" \
          python -m superflex.evaluate.evaluate "+source_folder=$folder/optim" "shapenet.split=$split" \
            "dataloader.batch_size=$EVAL_BS" "${common[@]}" || continue
        [ "$DRY" = 1 ] || { grep -E "mean_iou" "logs/${folder}_evaluate.log" | sed "s|^|    $tag |" | tee -a "$LOG" || true; }
      fi
      [ "$DRY" = 1 ] && break   # one shard is enough to show the configs
    done
  done
done
if [ "$FAILED" -gt 0 ]; then log "==== pass finished with $FAILED failed stage(s) (grep FAIL $LOG) ===="; exit 1; fi
log "==== all done ===="
