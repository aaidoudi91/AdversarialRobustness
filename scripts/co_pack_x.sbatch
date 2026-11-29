#!/bin/bash
# Several runs of a co_train grid on ONE GPU of the Polytechnique SallesInfo cluster (a ResNet-18 w32
# uses < 2 GB and a small part of the GPU). Line SLURM_ARRAY_TASK_ID + 1 of $CO_PACKS lists the run
# indices of this task. Submit with scripts/co_pack_submit_x.sh. Max 2 h per job: an interrupted run
# resumes from resume.pt when resubmitted.
#SBATCH --job-name=co
#SBATCH --partition=SallesInfo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${CO_GRID:?}" "${CO_PACKS:?}"
: "${DATALAB_DATA:=$PWD/data}"
export PYTHONPATH="$PWD/.pylib${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
host=$(hostname -s)
# Global cap on the GPUs used at once by ALL our co-* jobs, resubmitted ones included (the %N of the
# array only covers the first submission). The running co-* jobs with the lowest job ids go first; the
# others resubmit themselves 5 to 15 min later. Shared machines: be fair to the other users.
cap="${CO_MAX_GPUS:-12}"
me="${SLURM_JOB_ID:?}"
rank=$(squeue -u "$USER" -h -t R -o "%A %j" | awk -v me="$me" '$2 ~ /^co/ && $1 + 0 < me + 0' | wc -l)
if [ "$rank" -ge "$cap" ]; then
    defer=$(( ${CO_DEFER:-0} + 1 ))
    echo "CAP: $rank co-* jobs already running (cap $cap) on $host, deferred (deferral $defer)"
    if [ "$defer" -le 200 ]; then
        CO_DEFER="$defer" sbatch --job-name="$SLURM_JOB_NAME" --array="$SLURM_ARRAY_TASK_ID" \
            --begin="now+$(( 300 + RANDOM % 600 ))" ${CO_EXCLUDE:+--exclude="$CO_EXCLUDE"} \
            --export=ALL scripts/co_pack_x.sbatch "$@"
    fi
    exit 0
fi
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
# The GPU may be used outside Slurm: require free memory and an idle GPU (max of 3 samples),
# otherwise resubmit this task elsewhere with this machine excluded (at most 30 attempts).
q() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits | head -1 | tr -d ' '; }
free=$(( $(q memory.total) - $(q memory.used) ))
util=$(q utilization.gpu)
for _ in 1 2; do sleep 2; u=$(q utilization.gpu); [ "$u" -gt "$util" ] && util=$u; done
if [ "$free" -lt "${CO_MIN_FREE_MIB:-8000}" ] || [ "$util" -gt "${CO_MAX_UTIL:-20}" ]; then
    # Shared list of busy machines, so that every resubmitted task avoids all of them at once.
    echo "$host" >> logs/busy_hosts.txt
    # Keep only real node names (concurrent appends on NFS can garble a line).
    excl=$( { echo "${CO_EXCLUDE:-}" | tr ',' '\n'; cat logs/busy_hosts.txt; } | sort -u \
            | grep -x -F -f <(sinfo -h -N -o %N | sort -u) | paste -sd, )
    retry=$(( ${CO_RETRY:-0} + 1 ))
    echo "GPU_BUSY on $host: ${free} MiB free, ${util}% used (attempt $retry)"
    if [ "$retry" -le 30 ]; then
        CO_EXCLUDE="$excl" CO_RETRY="$retry" sbatch --job-name="$SLURM_JOB_NAME" \
            --array="$SLURM_ARRAY_TASK_ID" --exclude="$excl" --export=ALL scripts/co_pack_x.sbatch "$@"
    fi
    exit 0
fi
runs=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CO_PACKS")
echo "host=$host runs=[$runs]"
pids=()
for i in $runs; do
    python3 -u -m utils.co_train --grid "$CO_GRID" --index "$i" --device cuda --data-dir "$DATALAB_DATA" "$@" \
        > "logs/${SLURM_JOB_NAME}-run${i}-${SLURM_JOB_ID}.out" 2>&1 &
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "pack finished, status=$status"
exit $status
