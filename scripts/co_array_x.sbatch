#!/bin/bash
# One task of the catastrophic-overfitting grid on the Polytechnique "SallesInfo" Slurm cluster
# (one RTX A4000 per machine, GPUs not managed by Slurm: --exclusive gives one run per GPU).
# Submit with scripts/co_submit_x.sh. Max 2 h per job: a killed run resumes from resume.pt.
#SBATCH --job-name=co
#SBATCH --partition=SallesInfo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${CO_GRID:?CO_GRID is set by scripts/co_submit_x.sh}"
: "${DATALAB_DATA:=$PWD/data}"
export PYTHONPATH="$PWD/.pylib${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
hostname
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
# Someone outside Slurm may already use the GPU: resubmit this task elsewhere (this machine added
# to the exclusion list, at most 10 attempts), then stop.
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used:-0}" -gt "${CO_MAX_GPU_USED_MIB:-2000}" ]; then
    host=$(hostname -s)
    excl="${CO_EXCLUDE:+$CO_EXCLUDE,}$host"
    retry=$(( ${CO_RETRY:-0} + 1 ))
    echo "GPU_BUSY ${used} MiB already used on $host (attempt $retry)"
    if [ "$retry" -le 10 ]; then
        # Variables go through the environment (--export=ALL): a comma inside --export=VAR=a,b
        # would split the exclusion list.
        CO_EXCLUDE="$excl" CO_RETRY="$retry" sbatch --job-name="$SLURM_JOB_NAME" \
            --array="$SLURM_ARRAY_TASK_ID" --exclude="$excl" --export=ALL scripts/co_array_x.sbatch "$@"
    fi
    exit 0
fi
python3 -u -m utils.co_train --grid "$CO_GRID" --index "$SLURM_ARRAY_TASK_ID" \
    --device cuda --data-dir "$DATALAB_DATA" "$@"
