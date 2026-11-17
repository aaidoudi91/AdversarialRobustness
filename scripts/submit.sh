#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATALAB_ACCOUNT:?Set DATALAB_ACCOUNT to the actual project account assigned to you}"
mkdir -p logs
sbatch --account="$DATALAB_ACCOUNT" scripts/train.sbatch "$@"
