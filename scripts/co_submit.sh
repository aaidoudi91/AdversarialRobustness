#!/bin/bash
# Submit a whole grid of utils/co_train.py as a Slurm job array, one GPU per run.
# Usage: bash scripts/co_submit.sh pilot [--epochs 30 ...]   (extra args go to utils.co_train)
#        CO_MAX_PARALLEL=8 bash scripts/co_submit.sh pilot     (max runs at the same time, default 8)
#        CO_ARRAY=0 bash scripts/co_submit.sh pilot            (only some indices, e.g. "0" or "0-3")
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATALAB_ACCOUNT:?Set DATALAB_ACCOUNT to the actual project account assigned to you}"
: "${DATALAB_VENV:=$PWD/.venv}"
grid="${1:?usage: co_submit.sh GRID [extra co_train args]}"
shift
n=$("$DATALAB_VENV/bin/python" -m utils.co_train --grid "$grid" --count)
array="${CO_ARRAY:-0-$((n - 1))}%${CO_MAX_PARALLEL:-8}"
mkdir -p logs
echo "grid=$grid runs=$n array=$array"
CO_GRID="$grid" sbatch --account="$DATALAB_ACCOUNT" --job-name="co-$grid" --array="$array" \
    --export=ALL,CO_GRID="$grid" scripts/co_array.sbatch "$@"
