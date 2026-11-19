"""Shared utilities: seeding, device selection, repository paths and run metadata.
Smoke test: python -m utils.common"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_DATA_DIR = Path(os.environ.get("DATALAB_DATA", REPO_ROOT / "data"))


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU, CUDA and MPS); optionally force deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Best effort only: some CUDA ops remain non-deterministic.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_generator(seed: int) -> torch.Generator:
    """Return a CPU generator for reproducible DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn that derives NumPy/Python seeds from torch's."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(name: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA, then Apple MPS, then CPU; otherwise use the given name."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def git_info() -> dict[str, Any]:
    """Return the current commit hash and whether tracked files have local changes."""
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()

    try:
        status = run("status", "--porcelain", "--untracked-files=no")
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status)}
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return {"commit": "unknown", "dirty": None}


def run_metadata(seed: int, config: dict[str, Any] | None = None,
                 device: torch.device | None = None) -> dict[str, Any]:
    """Collect everything needed to trace a result back to code, environment and config."""
    return {
        "seed": seed,
        "config": config or {},
        "argv": sys.argv,
        "git": git_info(),
        "device": str(device) if device is not None else None,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _json_default(obj: Any) -> Any:
    """Convert numpy/torch scalars and arrays, paths, devices, dtypes and sets to JSON-friendly values."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.tolist()
    if isinstance(obj, (Path, torch.device, torch.dtype)):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write JSON atomically (temp file, then rename), creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=_json_default)
    os.replace(tmp, path)
    return path


def load_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON file produced by save_json."""
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    dev = get_device()
    print("repo root :", REPO_ROOT)
    print("device    :", dev)
    print("git       :", git_info())
    set_seed(0)
    a = torch.rand(3)
    set_seed(0)
    b = torch.rand(3)
    print("seed reproducible:", bool(torch.equal(a, b)))
    out = save_json(RESULTS_DIR / "_smoke_test.json",
                    {"meta": run_metadata(0, {"x": np.float32(0.5)}, dev)})
    print("json roundtrip:", load_json(out)["meta"]["config"])
    out.unlink()
