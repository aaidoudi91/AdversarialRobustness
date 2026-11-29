#!/bin/bash
# Submit a grid of utils/co_train.py as a job array on the Polytechnique SallesInfo cluster.
# Usage: bash scripts/co_submit_x.sh pilot                (all runs, at most CO_MAX_PARALLEL at once)
#        CO_ARRAY=0 bash scripts/co_submit_x.sh pilot     (only some indices, e.g. "0" or "0-3")
#        CO_PENDING=1 bash scripts/co_submit_x.sh pilot   (only the runs not finished yet)
#        CO_EXCLUDE=ablette,autriche bash scripts/...     (avoid machines whose GPU is used outside Slurm)
# Setup once: python3 -m pip install --target .pylib --no-deps torchvision==0.23.0 torchattacks scipy
set -euo pipefail
echo "obsolete: this one-run-per-GPU version has no global GPU cap; use scripts/co_pack_submit_x.sh" >&2; exit 1
cd "$(dirname "$0")/.."
grid="${1:?usage: co_submit_x.sh GRID [extra co_train args]}"
shift
export PYTHONPATH="$PWD/.pylib${PYTHONPATH:+:$PYTHONPATH}"
n=$(python3 -m utils.co_train --grid "$grid" --count)
if [ -n "${CO_PENDING:-}" ]; then
    CO_ARRAY=$(python3 -m utils.co_train --grid "$grid" --pending "$@")
    [ -n "$CO_ARRAY" ] || { echo "grid=$grid: every run is finished"; exit 0; }
fi
array="${CO_ARRAY:-0-$((n - 1))}%${CO_MAX_PARALLEL:-12}"
mkdir -p logs
echo "grid=$grid runs=$n array=$array"
CO_GRID="$grid" sbatch --job-name="co-$grid" --array="$array" ${CO_EXCLUDE:+--exclude="$CO_EXCLUDE"} --export=ALL scripts/co_array_x.sbatch "$@"
