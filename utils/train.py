"""Training loop: standard, FGSM-RS and PGD adversarial training, with per-epoch validation and JSON logs."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .attacks import fgsm, pgd, preserve_rng
from .common import (DEFAULT_DATA_DIR, REPO_ROOT, RESULTS_DIR, get_device, run_metadata,
                     save_json, set_seed)
from .data import get_loaders
from .evaluate import evaluate_attack, evaluate_natural


@dataclass
class TrainConfig:
    """All hyper-parameters of a run; saved verbatim in the JSON log."""
    objective: str = "pgd"  # standard | fgsm-rs | pgd
    norm: str = "linf"
    eps: float = 0.03
    train_steps: int = 10  # PGD steps used for training
    epochs: int = 10
    batch_size: int = 128
    lr: float = 0.05  # peak learning rate
    momentum: float = 0.9
    weight_decay: float = 5e-4
    seed: int = 0
    val_size: int = 5000
    split_seed: int = 0
    sel_n: int = 1000  # validation images for the PGD-10 selection metric
    augment: bool = True
    arch: str = "lenet"


def loss_standard(model, x, y, cfg):
    """Plain cross-entropy on clean images."""
    out = model(x)
    return F.cross_entropy(out, y), out


def loss_adversarial(model, x, y, cfg):
    """Cross-entropy on FGSM-RS or PGD adversarial examples (Linf for FGSM-RS)."""
    if cfg.objective == "fgsm-rs":
        x_adv = fgsm(model, x, y, cfg.eps, random_start=True)
    else:
        x_adv = pgd(model, x, y, cfg.eps, norm=cfg.norm, steps=cfg.train_steps)
    out = model(x_adv)
    return F.cross_entropy(out, y), out


OBJECTIVES = {"standard": loss_standard, "fgsm-rs": loss_adversarial, "pgd": loss_adversarial}


def passes_per_sample(cfg: TrainConfig) -> int:
    """Forward-backward passes per training sample and step (training cost proxy)."""
    return {"standard": 1, "fgsm-rs": 2, "pgd": cfg.train_steps + 1}[cfg.objective]


def lr_factor(it: int, total: int, peak_frac: float = 0.4) -> float:
    """Triangular schedule: linear rise to the peak at peak_frac of training, then linear decay to 0."""
    t = (it + 1) / total
    return t / peak_frac if t < peak_frac else max(0.0, (1 - t) / (1 - peak_frac))


def _save(model, path: Path) -> None:
    """Save architecture and CPU weights through the model's own format."""
    model.save(str(path))


def build_net(device, arch: str = "lenet"):
    """Instantiate model.Net with a named architecture (random init, no weights loaded)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import model as starter
    return starter.Net(starter.ARCHS[arch]).to(device)


def train(model, train_loader, val_loader, cfg: TrainConfig, device, run_name: str,
          data_info: dict | None = None, objective=None) -> dict:
    """Train, validate every epoch, keep best.pth (selection metric) and last.pth, write the JSON log."""
    objective = objective or OBJECTIVES[cfg.objective]
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay, nesterov=True)
    total = cfg.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: lr_factor(it, total))
    ckpt_dir = REPO_ROOT / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metric = "val_nat" if cfg.objective == "standard" else "val_rob"
    best = {"epoch": 0, metric: -1.0}
    history = []
    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        seen = 0
        for x, y in train_loader:
            loss, out = objective(model, x, y, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach() * len(y)
            correct += (out.argmax(1) == y).sum()
            seen += len(y)
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": loss_sum.item() / seen,
               "train_acc": 100 * correct.item() / seen, "train_seconds": time.time() - t0}

        model.eval()
        with preserve_rng():
            row["val_nat"] = evaluate_natural(model, val_loader)["accuracy"]
            row["val_rob"] = evaluate_attack(model, val_loader, "pgd", cfg.norm, cfg.eps, n_draws=1,
                                             max_n=cfg.sel_n, steps=10)["accuracy"]
            row["val_nat_sel"] = evaluate_natural(model, val_loader, max_n=cfg.sel_n)["accuracy"]
        model.train()

        _save(model, ckpt_dir / "last.pth")
        if row[metric] > best[metric]:
            best = {"epoch": epoch, metric: row[metric]}
            _save(model, ckpt_dir / "best.pth")
        history.append(row)
        print(f"[{epoch:3d}/{cfg.epochs}] loss={row['train_loss']:.3f} train_acc={row['train_acc']:.1f} "
              f"val_nat={row['val_nat']:.1f} val_pgd10={row['val_rob']:.1f} "
              f"({row['train_seconds']:.0f}s){'  *best*' if best['epoch'] == epoch else ''}")

    summary = {"meta": run_metadata(cfg.seed, asdict(cfg), device), "data": data_info or {},
               "history": history, "best": best, "selection_metric": metric,
               "train_seconds": time.time() - t_start, "passes_per_sample": passes_per_sample(cfg),
               "n_params": sum(p.numel() for p in model.parameters()),
               "checkpoint_best": str(ckpt_dir / "best.pth")}
    save_json(RESULTS_DIR / "train" / f"{run_name}.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", default=None)
    p.add_argument("--objective", choices=sorted(OBJECTIVES), default="pgd")
    p.add_argument("--norm", choices=["linf", "l2"], default="linf")
    p.add_argument("--eps", type=float, default=None, help="default: 0.03 (linf) or 0.5 (l2)")
    p.add_argument("--train-steps", type=int, default=10)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--sel-n", type=int, default=1000)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--arch", default="lenet")
    a = p.parse_args()
    if a.objective == "fgsm-rs" and a.norm != "linf":
        p.error("fgsm-rs is implemented for Linf only; use --objective pgd for L2")

    cfg = TrainConfig(objective=a.objective, norm=a.norm,
                      eps=a.eps if a.eps is not None else (0.03 if a.norm == "linf" else 0.5),
                      train_steps=a.train_steps, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                      weight_decay=a.weight_decay, seed=a.seed, val_size=a.val_size,
                      split_seed=a.split_seed, sel_n=a.sel_n, augment=not a.no_augment, arch=a.arch)
    run_name = a.run_name or f"{cfg.arch}_{cfg.objective}_{cfg.norm}_s{cfg.seed}"
    device = get_device(a.device)
    set_seed(cfg.seed)
    train_loader, val_loader, info = get_loaders(a.data_dir, batch_size=cfg.batch_size, val_size=cfg.val_size,
                                                 split_seed=cfg.split_seed, seed=cfg.seed, device=device,
                                                 augment=cfg.augment)
    net = build_net(device, cfg.arch)
    print(f"run={run_name} device={device} params={sum(q.numel() for q in net.parameters())} cfg={asdict(cfg)}")
    s = train(net, train_loader, val_loader, cfg, device, run_name, info)
    print(f"best: {s['best']} | train time {s['train_seconds']:.0f}s | best checkpoint: {s['checkpoint_best']}")


if __name__ == "__main__":
    main()
