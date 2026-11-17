#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATALAB_REMOTE:?Example: juliet:/home/YOUR_ID/datalab-a3}"
rsync -avz --exclude=.git --exclude=.venv --exclude=venv --exclude=data \
 --exclude=logs --exclude=models --exclude=__pycache__ --exclude='*.pth' --exclude='*.pt' \
 ./ "$DATALAB_REMOTE/"
