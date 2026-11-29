"""Evaluation protocol: natural and attacked accuracy (platform-style APGD-CE) with standard errors, saved as JSON.
Run: python -m utils.evaluate --protocol platform --n 1000 [--checkpoint PATH] [--split val|test]"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from .attacks import attack_library_info, perturbation_violation, run_attack
from .common import (DEFAULT_DATA_DIR, REPO_ROOT, RESULTS_DIR, get_device, run_metadata,
                     save_json, set_seed)
from .data import BatchLoader, load_cifar10, make_split, split_fingerprint

_APGD = {"steps": 100, "restarts": 1, "eot_iter": 5}
PROTOCOLS = {
    "platform": [("apgd-ce", "linf", 0.03, _APGD), ("apgd-ce", "l2", 0.5, _APGD)],
    "quick": [("pgd", "linf", 0.03, {"steps": 10}), ("pgd", "l2", 0.5, {"steps": 10})],
    # Same attacks as "platform" without EOT: identical for a deterministic model, 5x cheaper.
    "platform-det": [("apgd-ce", "linf", 0.03, {**_APGD, "eot_iter": 1}),
                     ("apgd-ce", "l2", 0.5, {**_APGD, "eot_iter": 1})],
}
VIOLATION_TOL = 1e-4


def _sync(device: torch.device) -> None:
    """Wait for queued GPU work so that timings are meaningful."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _limited(loader, max_n: int | None):
    """Yield batches from loader, truncated to max_n samples in total."""
    seen = 0
    for x, y in loader:
        if max_n is not None:
            if seen >= max_n:
                break
            x, y = x[: max_n - seen], y[: max_n - seen]
        seen += len(y)
        yield x, y


@torch.no_grad()
def _correct_fraction(model, x: torch.Tensor, y: torch.Tensor, n_draws: int) -> torch.Tensor:
    """Per-sample fraction of correct predictions over n_draws forward passes (no majority vote)."""
    correct = torch.zeros(len(y), device=x.device)
    for _ in range(n_draws):
        correct += (model(x).argmax(1) == y).float()
    return correct / n_draws


def _summary(fractions: list[torch.Tensor]) -> dict:
    """Mean accuracy (%) and its standard error over samples."""
    f = torch.cat(fractions).double()
    n = f.numel()
    sem = f.std(unbiased=True).item() / n ** 0.5 if n > 1 else float("nan")
    return {"accuracy": 100 * f.mean().item(), "sem": 100 * sem, "n": n}


def evaluate_natural(model, loader, n_draws: int = 1, max_n: int | None = None) -> dict:
    """Accuracy on clean images, averaged over n_draws forward passes."""
    fractions = [_correct_fraction(model, x, y, n_draws).cpu() for x, y in _limited(loader, max_n)]
    return _summary(fractions)


def evaluate_attack(model, loader, name: str, norm: str, eps: float, *, n_draws: int = 5,
                    max_n: int | None = None, seed: int = 0, **attack_kwargs) -> dict:
    """Accuracy on adversarial images; the attack runs once, then n_draws fresh forward passes are scored."""
    set_seed(seed)
    if name == "apgd-ce":
        attack_kwargs.setdefault("seed", seed)
    fractions, worst = [], float("-inf")
    t0 = time.time()
    for x, y in _limited(loader, max_n):
        x_adv = run_attack(name, model, x, y, eps, norm, **attack_kwargs)
        worst = max(worst, perturbation_violation(x, x_adv, eps, norm))
        fractions.append(_correct_fraction(model, x_adv, y, n_draws).cpu())
    _sync(loader.device)
    if worst > VIOLATION_TOL:
        raise RuntimeError(f"{name}/{norm}: perturbation violates its constraint by {worst:.2e}")
    return {**_summary(fractions), "violation": worst, "seconds": time.time() - t0}


def run_protocol(model, loader, protocol: str = "platform", *, n_draws: int = 5,
                 max_n: int | None = None, seed: int = 0) -> dict:
    """Natural accuracy plus the attacks of a protocol; score_sum adds the attacked accuracies."""
    model.eval()
    results = {"protocol": protocol, "n_draws": n_draws,
               "natural": evaluate_natural(model, loader, n_draws, max_n), "attacks": {}}
    for name, norm, eps, kw in PROTOCOLS[protocol]:
        stats = evaluate_attack(model, loader, name, norm, eps, n_draws=n_draws,
                                max_n=max_n, seed=seed, **dict(kw))
        results["attacks"][norm] = {"attack": name, "eps": eps, **kw, **stats}
    results["score_sum"] = sum(a["accuracy"] for a in results["attacks"].values())
    return results


def load_net(checkpoint: str | Path | None = None, device: torch.device | str = "cpu"):
    """Build model.Net; load via load_for_testing (as the platform does) or from a given checkpoint."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import model as starter
    net = starter.Net().to(device)
    if checkpoint is None:
        net.load_for_testing(REPO_ROOT)
    else:
        net.load(checkpoint)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def build_loader(split: str = "val", data_dir: str | Path = DEFAULT_DATA_DIR, val_size: int = 5000,
                 split_seed: int = 0, batch_size: int = 500, device: torch.device | str = "cpu",
                 offset: int = 0):
    """Loader over the validation split (skipping the first `offset` images, used for checkpoint selection) or the test split."""
    if split == "val":
        images, labels = load_cifar10(data_dir, train=True)
        _, idx = make_split(len(labels), val_size, split_seed)
        idx = idx[offset:]
        images, labels = images[idx], labels[idx]
        info = {"split": "val", "val_size": val_size, "split_seed": split_seed, "offset": offset,
                "hash": split_fingerprint(idx)}
    else:
        images, labels = load_cifar10(data_dir, train=False)
        info = {"split": "test"}
    return BatchLoader(images, labels, batch_size, device=device), info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=None, help="state_dict path; default: model.Net.load_for_testing")
    p.add_argument("--protocol", choices=sorted(PROTOCOLS), default="platform")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--n", type=int, default=1000, help="number of images (first n of the split)")
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out", default=None)
    p.add_argument("--offset", type=int, default=0)
    args = p.parse_args()

    if args.split == "test":
        print("WARNING: test split. Use it for calibration and final reporting only, never for tuning.")
    device = get_device(args.device)
    set_seed(args.seed)
    loader, info = build_loader(args.split, args.data_dir, batch_size=args.batch_size, device=device, offset=args.offset)
    net = load_net(args.checkpoint, device)
    res = run_protocol(net, loader, args.protocol, n_draws=args.draws, max_n=args.n, seed=args.seed)

    nat = res["natural"]
    print(f"device={device} n={nat['n']} protocol={args.protocol} draws={args.draws}")
    print(f"natural : {nat['accuracy']:.2f} +- {nat['sem']:.2f}")
    for norm, a in res["attacks"].items():
        print(f"{norm:6s}: {a['accuracy']:.2f} +- {a['sem']:.2f}  ({a['attack']}, eps={a['eps']}, "
              f"{a['seconds']:.1f}s, violation={a['violation']:.1e})")
    print(f"score (sum of attacked accuracies): {res['score_sum']:.2f}")

    ckpt = Path(args.checkpoint) if args.checkpoint else None
    stem = "default" if ckpt is None else (
        f"{ckpt.parent.name}_{ckpt.stem}" if ckpt.stem in ("best", "last") else ckpt.stem)
    out = args.out or RESULTS_DIR / "eval" / f"{stem}_{args.protocol}_{args.split}-off{args.offset}_n{args.n}_seed{args.seed}.json"
    save_json(out, {"meta": run_metadata(args.seed, vars(args), device), "data": info,
                    "libs": attack_library_info(), "results": res})
    print("saved:", out)


if __name__ == "__main__":
    main()