#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${DATALAB_PYTHON:-python3}"
venv_dir="${DATALAB_VENV:-$PWD/.venv}"
requirements="${1:-requirements-mesonet.txt}"
"$python_bin" -m venv "$venv_dir"
"$venv_dir/bin/python" -m pip install --upgrade pip
"$venv_dir/bin/python" -m pip install -r "$requirements"
"$venv_dir/bin/python" -c 'import torch, torchvision; print("torch",torch.__version__,"torchvision",torchvision.__version__)'
