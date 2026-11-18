#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-/content/drive/MyDrive/probabilistic-3d-completion/data/Occluded_ShapeNet}"
EXPECTED_FILES=22788

uv pip install -q -U huggingface_hub

# May boost download speed
hf download BlueMan6/Occluded_ShapeNet \
    --repo-type dataset \
    --local-dir "$DEST"

echo "Downloaded to: $DEST"

read -r n_files total < <(
    find "$DEST" -type f -printf '%s\n' | awk '{n++; s+=$1} END {print n+0, s+0}'
)
awk -v n="$n_files" -v s="$total" 'BEGIN {printf "%d files, %.2f GB\n", n, s/1e9}'

if [ "$n_files" -ne "$EXPECTED_FILES" ]; then
    echo "Expected $EXPECTED_FILES files, found $n_files" >&2
    exit 1
fi