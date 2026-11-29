#!/bin/bash
# One task of the catastrophic-overfitting grid (utils/co_train.py). Submit with scripts/co_submit.sh.
#SBATCH --job-name=co
#SBATCH --partition=mesonet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${DATALAB_VENV:=$PWD/.venv}"
: "${DATALAB_DATA:=$PWD/data}"
: "${CO_GRID:?CO_GRID is set by scripts/co_submit.sh}"
source "$DATALAB_VENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
# A task killed by the time limit resumes from its last epoch when resubmitted (resume.pt).
srun python -u -m utils.co_train --grid "$CO_GRID" --index "$SLURM_ARRAY_TASK_ID" \
    --device cuda --data-dir "$DATALAB_DATA" "$@"
