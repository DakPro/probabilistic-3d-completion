#!/usr/bin/env bash
# Fresh runtime -> clone (or update) the repo -> run the full std vs flex pipeline.
# Standalone: copy this one file to the new machine and run it. Args are passed to run_pipeline.sh.
#
#   GH_TOKEN=ghp_... bash bootstrap.sh                 # full run
#   GH_TOKEN=ghp_... SMOKE=1 bash bootstrap.sh         # quick end-to-end trial
#   GH_TOKEN=ghp_... bash bootstrap.sh -- --K 4        # args after -- go to compare_std_flex.py
#
# Colab (GPU runtime), in one notebook cell:
#   from google.colab import drive, userdata; drive.mount('/content/drive')
#   import os; os.environ['GH_TOKEN'] = userdata.get('GH_TOKEN')
#   !bash bootstrap.sh
#
# Settings (environment): GH_TOKEN, REPO_URL, BRANCH, REPO_DIR, plus everything run_pipeline.sh reads
# (ROOT, EPOCHS, SMOKE, CHECK_ONLY, DEVICE, ...). Re-running is safe: done steps are skipped, training resumes.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Selucus/Probabilistic3DCompletion.git}"
BRANCH="${BRANCH:-diffusion}"
if [ -d /content ]; then DEFAULT_DIR=/content/Probabilistic3DCompletion; else DEFAULT_DIR="$HOME/Probabilistic3DCompletion"; fi
REPO_DIR="${REPO_DIR:-$DEFAULT_DIR}"

command -v git >/dev/null || { echo "ERROR: git not found" >&2; exit 1; }

# private repo: put the token in the URL for this command only (never written to .git/config)
url="$REPO_URL"
if [ -n "${GH_TOKEN:-}" ]; then url="${REPO_URL/https:\/\//https://${GH_TOKEN}@}"; fi

if [ -d "$REPO_DIR/.git" ]; then
  echo "== updating $REPO_DIR ($BRANCH) =="
  if [ -n "$(git -C "$REPO_DIR" status --porcelain --untracked-files=no)" ]; then
    echo "local changes in $REPO_DIR: not pulling, running the checked-out code as is"
  else
    git -C "$REPO_DIR" fetch -q "$url" "$BRANCH"
    git -C "$REPO_DIR" checkout -q "$BRANCH" 2>/dev/null || git -C "$REPO_DIR" checkout -q -b "$BRANCH" FETCH_HEAD
    git -C "$REPO_DIR" merge -q --ff-only FETCH_HEAD
  fi
else
  echo "== cloning $REPO_URL ($BRANCH) -> $REPO_DIR =="
  git clone -q -b "$BRANCH" "$url" "$REPO_DIR" || {
    echo "ERROR: clone failed. The repo is private: set GH_TOKEN to a GitHub token with read access." >&2; exit 1; }
  git -C "$REPO_DIR" remote set-url origin "$REPO_URL"
fi
git -C "$REPO_DIR" log --oneline -1

LAUNCHER="$REPO_DIR/diffusion-approaches/diffusion-comparison/run_pipeline.sh"
if [ ! -f "$LAUNCHER" ]; then
  echo "ERROR: $LAUNCHER is not on branch $BRANCH. Commit and push diffusion-approaches/diffusion-comparison/run_pipeline.{py,sh}." >&2
  exit 1
fi
exec bash "$LAUNCHER" "$@"
