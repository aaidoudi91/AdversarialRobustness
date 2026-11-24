"""Run several training runs (seeds x objectives) in sequence, skip finished ones, evaluate each best checkpoint."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from .attacks import attack_library_info
from .common import (DEFAULT_DATA_DIR, RESULTS_DIR, get_device, load_json, run_metadata,
                     save_json, set_seed)
from .data import get_loaders
from .evaluate import build_loader, load_net, run_protocol
from .train import TrainConfig, build_net, train


def run_one(cfg: TrainConfig, name: str, device, data_dir: str, eval_n: int, protocol: str) -> dict:
    """Train (unless a log exists), then evaluate best.pth on validation; return one summary row."""
    log = RESULTS_DIR / "train" / f"{name}.json"
    if log.exists():
        print(f"[skip training] {name}")
        summary = load_json(log)
    else:
        set_seed(cfg.seed)
        train_loader, val_loader, info = get_loaders(
            data_dir, batch_size=cfg.batch_size, val_size=cfg.val_size, split_seed=cfg.split_seed,
            seed=cfg.seed, device=device, augment=cfg.augment)
        net = build_net(device, cfg.arch)
        summary = train(net, train_loader, val_loader, cfg, device, name, info)

    row = {"name": name, "best_epoch": summary["best"]["epoch"], "train_s": summary["train_seconds"]}
    ckpt = Path(summary["checkpoint_best"])
    eval_path = RESULTS_DIR / "eval" / f"{name}_best_{protocol}_val-off{cfg.sel_n}_n{eval_n}_seed{cfg.seed}.json"
    if eval_n > 0 and not eval_path.exists():
        if not ckpt.exists():
            print(f"[warning] checkpoint missing, evaluation skipped: {ckpt}")
        else:
            net = load_net(ckpt, device)
            loader, info = build_loader("val", data_dir, val_size=cfg.val_size,
                                        split_seed=cfg.split_seed, device=device, offset=cfg.sel_n)
            res = run_protocol(net, loader, protocol, n_draws=5, max_n=eval_n, seed=cfg.seed)
            save_json(eval_path, {"meta": run_metadata(cfg.seed, {"checkpoint": str(ckpt), "n": eval_n,
                                                                 "protocol": protocol}, device),
                                  "data": info, "libs": attack_library_info(), "results": res})
    if eval_path.exists():
        res = load_json(eval_path)["results"]
        row.update(nat=res["natural"]["accuracy"], linf=res["attacks"]["linf"]["accuracy"],
                   l2=res["attacks"]["l2"]["accuracy"], score=res["score_sum"])
    return row


def print_summary(rows: list[dict]) -> None:
    """Per-run table, then mean +- std over seeds for each configuration."""
    keys = ("nat", "linf", "l2", "score")
    print(f"\n{'run':58s}{'ep':>4s}{'nat':>7s}{'linf':>7s}{'l2':>7s}{'score':>8s}{'train_s':>9s}")
    for r in rows:
        vals = "".join(f"{r.get(k, float('nan')):7.1f}" for k in keys[:3]) + f"{r.get('score', float('nan')):8.1f}"
        print(f"{r['name']:58s}{r['best_epoch']:4d}{vals}{r['train_s']:9.0f}")
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["name"].rsplit("_s", 1)[0], []).append(r)
    print("\nmean +- std over seeds (only configurations with >= 2 seeds):")
    for g, rs in groups.items():
        if len(rs) < 2 or any("score" not in r for r in rs):
            continue
        cells = [f"{k}={statistics.mean(r[k] for r in rs):.1f}+-{statistics.stdev(r[k] for r in rs):.1f}"
                 for k in keys]
        print(f"{g} (n={len(rs)}): " + "  ".join(cells))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", default="resnet18-w32")
    p.add_argument("--objectives", nargs="+", default=["fgsm-rs"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--norm", choices=["linf", "l2"], default="linf")
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--train-steps", type=int, default=10)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--sel-n", type=int, default=1000)
    p.add_argument("--eval-n", type=int, default=2000, help="validation images for the final evaluation (0 = skip)")
    p.add_argument("--protocol", default="platform")
    p.add_argument("--tag", default="", help="prefix for run names; change it when changing untracked settings")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    a = p.parse_args()
    if "fgsm-rs" in a.objectives and a.norm != "linf":
        p.error("fgsm-rs is implemented for Linf only")
    if a.eval_n > a.val_size - a.sel_n:
        p.error("eval-n must be <= val-size - sel-n so that evaluation images are disjoint from selection images")

    device = get_device(a.device)
    eps = a.eps if a.eps is not None else (0.03 if a.norm == "linf" else 0.5)
    rows = []
    for seed in a.seeds:  # seed-major: every configuration gets seed 0 first
        for obj in a.objectives:
            cfg = TrainConfig(objective=obj, norm=a.norm, eps=eps, train_steps=a.train_steps,
                              epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                              weight_decay=a.weight_decay, seed=seed, val_size=a.val_size,
                              split_seed=a.split_seed, sel_n=a.sel_n, arch=a.arch)
            name = f"{a.tag}{a.arch}_{obj}_{a.norm}_e{a.epochs}_lr{a.lr:g}_s{seed}"
            rows.append(run_one(cfg, name, device, a.data_dir, a.eval_n, a.protocol))
    print_summary(rows)


if __name__ == "__main__":
    main()
