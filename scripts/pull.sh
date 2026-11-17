#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATALAB_REMOTE:?Example: juliet:/home/YOUR_ID/datalab-a3}"
mkdir -p logs
rsync -avz "$DATALAB_REMOTE/logs/" logs/
# Checkpoints stay remote. Copy the selected final checkpoint explicitly before submission.
