"""Throughput benchmark: seconds per forward-backward pass for each architecture, with extrapolated training and evaluation costs.
Run: python -m utils.benchmark [--archs lenet resnet18] [--epochs 30]"""

from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F

from .common import REPO_ROOT, get_device, set_seed

TRAIN_SIZE = 45_000
PLATFORM_PASSES_PER_IMAGE = 1000  # 2 norms x 100 APGD steps x EOT 5


def _sync(device: torch.device) -> None:
    """Wait for queued GPU work so that timings are meaningful."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _time(fn, device: torch.device, warmup: int = 3, iters: int = 10) -> float:
    """Average seconds per call after a warm-up."""
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.time()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.time() - t0) / iters


def bench(arch: str, device: torch.device, train_bs: int, eval_bs: int) -> tuple[float, float]:
    """Return (train seconds per image, attack seconds per image) for one forward-backward pass."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import model as starter
    net = starter.Net(starter.ARCHS[arch]).to(device)

    x = torch.rand(train_bs, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (train_bs,), device=device)
    net.train()

    def train_pass():
        net.zero_grad(set_to_none=True)
        F.cross_entropy(net(x), y).backward()

    t_train = _time(train_pass, device) / train_bs

    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    xe = torch.rand(eval_bs, 3, 32, 32, device=device, requires_grad=True)
    ye = torch.randint(0, 10, (eval_bs,), device=device)

    def attack_pass():
        torch.autograd.grad(F.cross_entropy(net(xe), ye, reduction="sum"), xe)

    t_attack = _time(attack_pass, device) / eval_bs
    return t_train, t_attack


def fmt(seconds: float) -> str:
    """Human-readable duration."""
    if seconds < 120:
        return f"{seconds:.0f}s"
    if seconds < 7200:
        return f"{seconds / 60:.0f}min"
    return f"{seconds / 3600:.1f}h"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archs", nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--train-batch", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=500)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import model as starter
    archs = a.archs or list(starter.ARCHS)
    device = get_device(a.device)
    set_seed(0)
    print(f"device={device} epochs={a.epochs} (extrapolated: assumes cost proportional to compute)")
    header = f"{'arch':14s}{'ms/1k img':>10s}{'std/ep':>9s}{'fgsm/ep':>9s}{'pgd10/ep':>10s}" \
             f"{'fgsm total':>12s}{'pgd10 total':>13s}{'eval 1k':>9s}{'eval 10k':>10s}"
    print(header)
    for arch in archs:
        t_train, t_attack = bench(arch, device, a.train_batch, a.eval_batch)
        ep = TRAIN_SIZE * t_train
        print(f"{arch:14s}{1000 * t_train * 1000:>10.1f}{fmt(ep):>9s}{fmt(2 * ep):>9s}{fmt(11 * ep):>10s}"
              f"{fmt(2 * ep * a.epochs):>12s}{fmt(11 * ep * a.epochs):>13s}"
              f"{fmt(1_000 * PLATFORM_PASSES_PER_IMAGE * t_attack):>9s}"
              f"{fmt(10_000 * PLATFORM_PASSES_PER_IMAGE * t_attack):>10s}")


if __name__ == "__main__":
    main()
