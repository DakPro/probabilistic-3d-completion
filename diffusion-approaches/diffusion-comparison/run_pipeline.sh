#!/usr/bin/env bash
# Launcher for diffusion-approaches/diffusion-comparison/run_pipeline.py (data -> train std + flex -> compare).
#
# Usage (from anywhere):
#   bash diffusion-approaches/diffusion-comparison/run_pipeline.sh                 # full run (4000 epochs per model)
#   SMOKE=1 bash diffusion-approaches/diffusion-comparison/run_pipeline.sh         # quick end-to-end check, separate run names / output
#   CHECK_ONLY=1 bash diffusion-approaches/diffusion-comparison/run_pipeline.sh    # status report only, changes nothing
#   bash diffusion-approaches/diffusion-comparison/run_pipeline.sh --stages data   # extra args go to run_pipeline.py
#   bash diffusion-approaches/diffusion-comparison/run_pipeline.sh -- --K 4        # args after -- go on to compare_std_flex.py
#
# Every setting below can be overridden from the environment, e.g. ROOT=/data/mvp-cache EPOCHS=1000 bash ...
# Re-running is safe: finished steps are skipped and training resumes from runs/<run>/last.pt.
# Colab: mount Drive in the notebook first (from google.colab import drive; drive.mount('/content/drive')),
# then `!bash diffusion-approaches/diffusion-comparison/run_pipeline.sh`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# ------------------------------------------------------------------ settings
if [ -d /content ]; then DEFAULT_ROOT=/content/drive/MyDrive/mvp-cache; else DEFAULT_ROOT="$HERE/local/mvp-cache"; fi
ROOT="${ROOT:-${MVP_CACHE:-$DEFAULT_ROOT}}"   # data, runs and results (same layout as the Drive mvp-cache)
PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-auto}"                      # auto | cuda | cpu
EPOCHS="${EPOCHS:-}"                          # empty = config default (4000)
STD_RUN="${STD_RUN:-chair_main}"
FLEX_RUN="${FLEX_RUN:-chair_main}"
FIT_METRICS="${FIT_METRICS:-all}"             # all (as notebook 00) | val (skips the slow train-set fit scoring)
OUT="${OUT:-}"                                # empty = $ROOT/diffusion-comparison/results
SMOKE="${SMOKE:-0}"                           # 1 = short training + small comparison, kept apart from chair_main
CHECK_ONLY="${CHECK_ONLY:-0}"
LOG_DIR="${LOG_DIR:-$HERE/local/logs}"

COMPARE_EXTRA=()
if [ "$SMOKE" = "1" ]; then
  EPOCHS="${EPOCHS:-20}"
  STD_RUN=smoke; FLEX_RUN=smoke
  OUT="${OUT:-$ROOT/diffusion-comparison/results_smoke}"
  FIT_METRICS=val
  COMPARE_EXTRA=(--K 4 --max_objects 8 --prior_n 64 --prior_seeds 0 --n_vis 2 --n_uncond 4
                 --label "SMOKE (${EPOCHS} epochs): numbers are meaningless")
fi

# ------------------------------------------------------------------ split our args from compare args
PIPE_ARGS=(); CMP_ARGS=()
seen_sep=0
for x in "$@"; do
  if [ "$seen_sep" = 0 ] && [ "$x" = "--" ]; then seen_sep=1; continue; fi
  if [ "$seen_sep" = 0 ]; then PIPE_ARGS+=("$x"); else CMP_ARGS+=("$x"); fi
done

ARGS=(--root "$ROOT" --device "$DEVICE" --std_run "$STD_RUN" --flex_run "$FLEX_RUN" --fit_metrics "$FIT_METRICS")
[ -n "$EPOCHS" ] && ARGS+=(--epochs "$EPOCHS")
[ -n "$OUT" ] && ARGS+=(--out "$OUT")
[ "$SMOKE" = "1" ] && [ "$DEVICE" != "cuda" ] && ARGS+=(--allow_cpu)
ARGS+=(${PIPE_ARGS[@]+"${PIPE_ARGS[@]}"})
ALL_CMP=(${COMPARE_EXTRA[@]+"${COMPARE_EXTRA[@]}"} ${CMP_ARGS[@]+"${CMP_ARGS[@]}"})
RUN_ARGS=("${ARGS[@]}")
if [ ${#ALL_CMP[@]} -gt 0 ]; then RUN_ARGS+=(-- "${ALL_CMP[@]}"); fi

# ------------------------------------------------------------------ preflight
if [[ "$ROOT" == /content/drive/* ]] && [ ! -d /content/drive/MyDrive ]; then
  echo "ERROR: $ROOT is on Google Drive, but Drive is not mounted. In a notebook cell run:" >&2
  echo "  from google.colab import drive; drive.mount('/content/drive')" >&2
  exit 1
fi
command -v "$PYTHON" >/dev/null || { echo "ERROR: $PYTHON not found" >&2; exit 1; }
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/pipeline_$(date +%Y%m%d_%H%M%S).log"
export SUPERFLEX_PVCNN=torch PYTHONUNBUFFERED=1

echo "repo   $REPO"
echo "root   $ROOT"
echo "log    $LOG"
"$PYTHON" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), \
'|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" 2>/dev/null \
  || echo "torch  not installed (the env stage will stop and say so)"

# ------------------------------------------------------------------ run
cd "$REPO"
echo "== status =="
"$PYTHON" "$HERE/run_pipeline.py" "${ARGS[@]}" --check 2>&1 | tee "$LOG"
[ "$CHECK_ONLY" = "1" ] && exit 0

echo "== pipeline: $PYTHON $HERE/run_pipeline.py ${RUN_ARGS[*]} =="
start=$(date +%s)
set +e
"$PYTHON" "$HERE/run_pipeline.py" "${RUN_ARGS[@]}" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
mins=$(( ($(date +%s) - start) / 60 ))
if [ "$rc" -eq 0 ]; then
  echo "== done in ${mins} min. Results: ${OUT:-$ROOT/diffusion-comparison/results}/RESULTS.md  (log: $LOG) =="
else
  echo "== FAILED (exit $rc) after ${mins} min. See $LOG. Re-run the same command to resume. ==" >&2
fi
exit "$rc"
