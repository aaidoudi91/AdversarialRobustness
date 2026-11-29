#!/bin/bash
# Submit the unfinished runs of a co_train grid, CO_PACK runs per GPU (default 3), as a job array on
# the Polytechnique SallesInfo cluster. Usage: bash scripts/co_pack_submit_x.sh GRID [co_train args]
#   CO_PACK=3 CO_MAX_GPUS=12 CO_EXCLUDE=host1,host2 CO_ONLY="0 1 2" bash scripts/co_pack_submit_x.sh full
set -euo pipefail
cd "$(dirname "$0")/.."
grid="${1:?usage: co_pack_submit_x.sh GRID [extra co_train args]}"
shift
export PYTHONPATH="$PWD/.pylib${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs
todo="${CO_ONLY:-$(python3 -m utils.co_train --grid "$grid" --pending "$@" | tr ',' ' ')}"
[ -n "$todo" ] || { echo "grid=$grid: every run is finished"; exit 0; }
packs="$PWD/logs/packs-$grid-$(date +%Y%m%d-%H%M%S).txt"
echo $todo | xargs -n "${CO_PACK:-3}" > "$packs"
n=$(wc -l < "$packs")
echo "grid=$grid runs=$(echo $todo | wc -w) packs=$n file=$packs"
CO_GRID="$grid" CO_PACKS="$packs" sbatch --job-name="co-$grid" --array="0-$((n - 1))%${CO_MAX_GPUS:-12}" \
    ${CO_EXCLUDE:+--exclude="$CO_EXCLUDE"} --export=ALL scripts/co_pack_x.sbatch "$@"
