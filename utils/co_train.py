"""Catastrophic-overfitting (CO) experiment: FGSM-RS / N-FGSM training as a function of the random-start
radius k, with fine-grained probes, online collapse detection, sparse checkpoints and exact resume.

One call trains one run. Runs are described by a named grid and an index (one Slurm array task each):
    python -m utils.co_train --grid pilot --list            # show the runs of a grid
    python -m utils.co_train --grid pilot --index 0          # train run 0 of the pilot grid
    python -m utils.co_train --grid smoke --index 0 --device cpu   # tiny end-to-end check

What is stored per run (results/co/<name>.json + <ckpt_dir>/<name>/):
    - history: per-epoch train stats and validation (clean, training attack, PGD-10 Linf and L2);
    - probes: every probe_every iterations, on probe_n fixed validation images: clean, training attack,
      PGD-5 accuracy, gradient alignment (Andriushchenko & Flammarion 2020);
    - best.pth and last.pth (fp32), resume.pt (optimizer, scheduler, RNG states) to continue a run;
    - fp16 snapshots around the first detected collapse and at snapshot_epochs.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F

from .attacks import _grad, fgsm, pgd, preserve_rng
from .common import (DEFAULT_DATA_DIR, REPO_ROOT, RESULTS_DIR, get_device, load_json,
                     run_metadata, save_json, set_seed)
from .data import get_loaders
from .evaluate import _limited, build_loader, load_net, run_protocol
from .train import build_net, lr_factor

CKPT_ROOT = Path(os.environ.get("DATALAB_CKPT_DIR", REPO_ROOT / "checkpoints"))
LOG_DIR = RESULTS_DIR / "co"


@dataclass
class COConfig:
    """All settings of one run; saved verbatim in the JSON log."""
    arch: str = "resnet18-w32"
    eps: float = 0.03
    k_mult: float = 1.0          # random-start radius k = k_mult * eps (0: plain FGSM, no noise)
    alpha_mult: float = 1.25     # FGSM step alpha = alpha_mult * eps
    clip: bool = True            # False: no projection onto the eps-ball (N-FGSM), only [0, 1]
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.05
    lr_schedule: str = "constant"  # constant | triangle (same triangle as utils/train.py)
    momentum: float = 0.9
    weight_decay: float = 5e-4
    seed: int = 0                # fixes init and data order: same seed = paired runs across k / clip
    val_size: int = 5000
    split_seed: int = 0
    sel_n: int = 1000            # validation images for the per-epoch attacked metrics
    augment: bool = True
    probe_every: int = 50        # iterations between probes (~7 per epoch at batch 128)
    probe_n: int = 256           # fixed validation images used by the probes
    probe_pgd_steps: int = 5
    collapse_drop: float = 0.5   # collapse: probe PGD acc < (1 - drop) * running max ...
    collapse_min_peak: float = 15.0  # ... once that running max has reached this value (%)
    collapse_min_it: int = 0     # ... and not before this iteration
    window_before: int = 2       # fp16 snapshots kept from the probes just before the collapse
    window_after: tuple = (7,)   # fp16 snapshots this many probes after the collapse (~1 epoch)
    snapshot_epochs: tuple = ()  # extra fp16 snapshots at the end of these epochs
    eval_n: int = 1000           # final APGD evaluation (platform attacks, no EOT) on best/last
    limit_batches: int = 0       # debug only: truncate each epoch to this many batches
    tag: str = ""

    @property
    def k(self) -> float:
        return self.k_mult * self.eps

    @property
    def alpha(self) -> float:
        return self.alpha_mult * self.eps


def run_name(cfg: COConfig) -> str:
    return (f"{cfg.tag}co_{cfg.arch}_a{cfg.alpha_mult:g}_k{cfg.k_mult:g}_{'clip' if cfg.clip else 'noclip'}"
            f"_{cfg.lr_schedule}{cfg.lr:g}_e{cfg.epochs}_s{cfg.seed}")


# ---------------------------------------------------------------- grids (one entry = one Slurm task)

def _pilot():
    """Choose alpha: 3 alphas x 3 radii x clip/no-clip x 2 seeds = 36 runs (seed 0 first)."""
    for seed, clip, a, k in itertools.product((0, 1), (True, False), (1.25, 1.5, 2.0), (0.5, 1.0, 2.0)):
        yield {"alpha_mult": a, "k_mult": k, "clip": clip, "seed": seed, "snapshot_epochs": (10, 20)}


def _full():
    """Main experiment: alpha = 1.5 eps, k in {0, 0.25, ..., 2} eps, clip/no-clip, 10 seeds, 60 epochs
    = 180 runs, seed-major (every configuration gets seed 0 first, so partial results are balanced)."""
    ks = [i * 0.25 for i in range(9)]
    for seed, clip, k in itertools.product(range(10), (True, False), ks):
        yield {"alpha_mult": 1.5, "k_mult": k, "clip": clip, "seed": seed, "epochs": 60}


def _full125():
    """Same as full with the standard step alpha = 1.25 eps (Wong et al. 2020), 5 seeds = 90 runs."""
    ks = [i * 0.25 for i in range(9)]
    for seed, clip, k in itertools.product(range(5), (True, False), ks):
        yield {"alpha_mult": 1.25, "k_mult": k, "clip": clip, "seed": seed, "epochs": 60}


DECOUPLE_Z = (0.39, 0.54, 0.69, 0.84, 0.99)  # m - s around the boundary 0.69 found on full/full125


def _decouple():
    """Out-of-sample test of the m - s rule (report/prereg_decouple.md). No projection, so the aligned step
    m = alpha/eps and the noise std s = k/(sqrt(3) eps) are set independently. New steps m in {0.75, 1, 1.75, 2}
    (full/full125 only had 1.25 and 1.5), and for each m the noise s = m - z for z in DECOUPLE_Z (s >= 0;
    for m = 0.75 the two cells with s < 0 are replaced by s = 0). 19 cells x 3 seeds = 57 runs, seed-major."""
    cells = []
    for m in (0.75, 1.0, 1.75, 2.0):
        ss = sorted({round(max(m - z, 0.0), 2) for z in DECOUPLE_Z})
        cells += [(m, round(math.sqrt(3) * s, 3)) for s in ss]
    for seed, (m, k) in itertools.product(range(3), cells):
        yield {"alpha_mult": m, "k_mult": k, "clip": False, "seed": seed, "epochs": 60}


def _smoke():
    """Tiny end-to-end check of every code path (collapse detection forced by a 0% threshold)."""
    for clip in (True, False):
        yield {"arch": "lenet", "epochs": 2, "limit_batches": 12, "probe_every": 4, "probe_n": 64,
               "sel_n": 100, "eval_n": 50, "clip": clip, "collapse_min_peak": 0.0,
               "collapse_drop": -1.0, "collapse_min_it": 12, "window_after": (1,), "snapshot_epochs": (1,), "tag": "smoke_"}


GRIDS = {"pilot": _pilot, "full": _full, "full125": _full125, "decouple": _decouple, "smoke": _smoke}


# ---------------------------------------------------------------- helpers

def train_attack(model, x, y, cfg: COConfig):
    """The attack used for training (also measured on validation: 'adv_train' accuracy)."""
    return fgsm(model, x, y, cfg.eps, random_start=cfg.k_mult > 0, alpha=cfg.alpha, k=cfg.k, clip=cfg.clip)


@torch.no_grad()
def _n_correct(model, x, y) -> int:
    return int((model(x).argmax(1) == y).sum())


def _accuracy(model, loader, max_n, attack=None) -> float:
    correct = n = 0
    for x, y in _limited(loader, max_n):
        if attack is not None:
            x = attack(model, x, y)
        correct += _n_correct(model, x, y)
        n += len(y)
    return 100 * correct / n


def grad_alignment(model, x, y, eps: float) -> float:
    """Mean cosine between input gradients at x and at a uniform random point of the eps-box."""
    g1 = _grad(model, x, y)
    g2 = _grad(model, (x + (torch.rand_like(x) * 2 - 1) * eps).clamp(0, 1), y)
    return float(F.cosine_similarity(g1.flatten(1), g2.flatten(1), dim=1).mean())


def half_state(model) -> dict:
    """CPU copy of the state dict, floating tensors in fp16 (integers such as BN counters unchanged)."""
    return {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu().clone())
            for k, v in model.state_dict().items()}


def save_snapshot(model, state: dict, path: Path, **info) -> None:
    """fp16 checkpoint readable by model.Net.load (load_state_dict casts back to fp32)."""
    torch.save({"arch": model.arch, "state_dict": state, "dtype": "float16", **info}, path)


def _rng_state() -> dict:
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["cpu"])
    if s["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# ---------------------------------------------------------------- training

def train_run(cfg: COConfig, device, data_dir) -> dict:
    name = run_name(cfg)
    ckpt_dir = CKPT_ROOT / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}.json"
    if log_path.exists() and load_json(log_path).get("done"):
        print(f"[skip] {name} already finished")
        return load_json(log_path)

    set_seed(cfg.seed)
    train_loader, val_loader, data_info = get_loaders(
        data_dir, batch_size=cfg.batch_size, val_size=cfg.val_size, split_seed=cfg.split_seed,
        seed=cfg.seed, device=device, augment=cfg.augment)
    model = build_net(device, cfg.arch)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay, nesterov=True)
    n_batches = min(len(train_loader), cfg.limit_batches) if cfg.limit_batches else len(train_loader)
    total = cfg.epochs * n_batches
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, (lambda it: lr_factor(it, total)) if cfg.lr_schedule == "triangle" else (lambda it: 1.0))
    xp = val_loader.images[:cfg.probe_n].float().div(255)
    yp = val_loader.labels[:cfg.probe_n]

    st = {"epoch": 0, "it": 0, "history": [], "probes": [], "best": {"epoch": 0, "val_rob": -1.0},
          "peak": 0.0, "collapse": None, "after_left": list(cfg.window_after), "snapshots": [],
          "train_seconds": 0.0}
    resume = ckpt_dir / "resume.pt"
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        model.load(str(ckpt_dir / "last.pth"))
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        train_loader.gen.set_state(ck["loader_gen"])
        _set_rng_state(ck["rng"])
        st = ck["state"]
        print(f"[resume] {name} from epoch {st['epoch']} (snapshots before the collapse are not "
              f"restored: the in-memory window restarts empty)")
    ring = deque(maxlen=cfg.window_before)

    def probe(epoch_f: float) -> None:
        model.eval()
        with preserve_rng():
            row = {"it": st["it"], "epoch": epoch_f,
                   "clean": 100 * _n_correct(model, xp, yp) / len(yp),
                   "adv_train": 100 * _n_correct(model, train_attack(model, xp, yp, cfg), yp) / len(yp),
                   "pgd": 100 * _n_correct(model, pgd(model, xp, yp, cfg.eps, steps=cfg.probe_pgd_steps), yp)
                   / len(yp),
                   "grad_align": grad_alignment(model, xp, yp, cfg.eps)}
        model.train()
        row.update(window_stats())
        st["probes"].append(row)
        _collapse_logic(row)

    def snapshot(state: dict, it: int, epoch_f: float, why: str) -> None:
        path = ckpt_dir / f"snap_it{it:06d}.pth"
        save_snapshot(model, state, path, iteration=it, epoch=epoch_f, reason=why)
        st["snapshots"].append({"file": path.name, "it": it, "epoch": epoch_f, "reason": why})

    def _collapse_logic(row: dict) -> None:
        if st["collapse"] is None:
            st["peak"] = max(st["peak"], row["pgd"])
            if (st["peak"] >= cfg.collapse_min_peak and row["it"] >= cfg.collapse_min_it
                    and row["pgd"] < (1 - cfg.collapse_drop) * st["peak"]):
                st["collapse"] = {"it": row["it"], "epoch": row["epoch"], "peak": st["peak"], "pgd": row["pgd"],
                                  "adv_train": row["adv_train"]}
                print(f"  ** collapse detected at it {row['it']} (epoch {row['epoch']:.2f}): "
                      f"probe PGD {row['pgd']:.1f} vs peak {st['peak']:.1f}, adv_train {row['adv_train']:.1f}")
                for it, ep, s in ring:
                    snapshot(s, it, ep, "before_collapse")
                snapshot(half_state(model), row["it"], row["epoch"], "at_collapse")
                st["probes_since"] = 0
            elif cfg.window_before:
                ring.append((row["it"], row["epoch"], half_state(model)))
        else:
            st["probes_since"] = st.get("probes_since", 0) + 1
            if st["after_left"] and st["probes_since"] == st["after_left"][0]:
                st["after_left"].pop(0)
                snapshot(half_state(model), row["it"], row["epoch"], f"after_collapse_+{st['probes_since']}")

    acc = {}

    def reset_window() -> None:
        for key in ("loss", "correct", "l2", "linf", "at_eps", "n"):
            acc[key] = torch.zeros((), device=device)

    def window_stats() -> dict:
        n = max(acc["n"].item(), 1)
        out = {f"train_{k}": acc[k].item() / n for k in ("loss", "l2", "linf", "at_eps")}
        out["train_acc"] = 100 * acc["correct"].item() / n
        reset_window()
        return out

    reset_window()
    ep_sums = {}
    if st["it"] == 0:
        probe(0.0)
    t_run = time.time()
    for epoch in range(st["epoch"] + 1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        ep_sums = {k: torch.zeros((), device=device) for k in ("loss", "correct", "l2", "linf", "at_eps", "n")}
        for b, (x, y) in enumerate(train_loader):
            if b >= n_batches:
                break
            x_adv = train_attack(model, x, y, cfg)
            out = model(x_adv)
            loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            st["it"] += 1
            with torch.no_grad():
                d = (x_adv - x).flatten(1)
                batch = {"loss": loss.detach() * len(y), "correct": (out.argmax(1) == y).sum(),
                         "l2": d.norm(dim=1).sum(), "linf": d.abs().amax(1).sum(),
                         "at_eps": (d.abs() >= cfg.eps * (1 - 1e-4)).float().mean(1).sum(),
                         "n": torch.tensor(len(y), device=device)}
                for k, v in batch.items():
                    acc[k] += v
                    ep_sums[k] += v
            if st["it"] % cfg.probe_every == 0:
                probe(epoch - 1 + (b + 1) / n_batches)

        n = ep_sums["n"].item()
        row = {"epoch": epoch, "it": st["it"], "lr": opt.param_groups[0]["lr"],
               "train_loss": ep_sums["loss"].item() / n, "train_acc": 100 * ep_sums["correct"].item() / n,
               "train_l2": ep_sums["l2"].item() / n, "train_linf": ep_sums["linf"].item() / n,
               "train_at_eps": ep_sums["at_eps"].item() / n, "train_seconds": time.time() - t0}
        model.eval()
        with preserve_rng():
            row["val_nat"] = _accuracy(model, val_loader, None)
            row["val_adv_train"] = _accuracy(model, val_loader, cfg.sel_n, lambda m, a, b_: train_attack(m, a, b_, cfg))
            row["val_rob"] = _accuracy(model, val_loader, cfg.sel_n,
                                       lambda m, a, b_: pgd(m, a, b_, cfg.eps, "linf", steps=10))
            row["val_rob_l2"] = _accuracy(model, val_loader, cfg.sel_n,
                                          lambda m, a, b_: pgd(m, a, b_, 0.5, "l2", steps=10))
        model.train()
        row["eval_seconds"] = time.time() - t0 - row["train_seconds"]
        st["history"].append(row)
        st["epoch"] = epoch
        st["train_seconds"] += row["train_seconds"]

        model.save(str(ckpt_dir / "last.pth"))
        is_best = row["val_rob"] > st["best"]["val_rob"]
        if is_best:
            st["best"] = {"epoch": epoch, "val_rob": row["val_rob"]}
            model.save(str(ckpt_dir / "best.pth"))
        if epoch in cfg.snapshot_epochs:
            snapshot(half_state(model), st["it"], float(epoch), f"epoch_{epoch}")
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "loader_gen": train_loader.gen.get_state(),
                    "rng": _rng_state(), "state": st}, ckpt_dir / "resume.pt")
        _write_log(log_path, cfg, device, data_info, model, st, done=False)
        print(f"[{epoch:3d}/{cfg.epochs}] loss={row['train_loss']:.3f} nat={row['val_nat']:.1f} "
              f"adv_train={row['val_adv_train']:.1f} pgd_linf={row['val_rob']:.1f} pgd_l2={row['val_rob_l2']:.1f} "
              f"|d|2={row['train_l2']:.2f} ({row['train_seconds']:.0f}s + {row['eval_seconds']:.0f}s)"
              f"{'  *best*' if is_best else ''}")

    st["final_eval"] = final_eval(cfg, ckpt_dir, st, device, data_dir)
    st["wall_seconds_last_session"] = time.time() - t_run
    summary = _write_log(log_path, cfg, device, data_info, model, st, done=True)
    return summary


def final_eval(cfg: COConfig, ckpt_dir: Path, st: dict, device, data_dir) -> dict:
    """Platform attacks (APGD-CE 100 steps, Linf 0.03 and L2 0.5) without EOT, on validation images
    disjoint from those used for checkpoint selection (offset sel_n)."""
    if cfg.eval_n <= 0:
        return {}
    loader, info = build_loader("val", data_dir, val_size=cfg.val_size, split_seed=cfg.split_seed,
                                device=device, offset=cfg.sel_n)
    out = {"data": info}
    last_is_best = st["best"]["epoch"] == st["epoch"]
    for which in ("best",) if last_is_best else ("best", "last"):
        net = load_net(ckpt_dir / f"{which}.pth", device)
        res = run_protocol(net, loader, "platform-det", n_draws=1, max_n=cfg.eval_n, seed=cfg.seed)
        out[which] = {"natural": res["natural"]["accuracy"], "linf": res["attacks"]["linf"]["accuracy"],
                      "l2": res["attacks"]["l2"]["accuracy"], "score": res["score_sum"]}
        print(f"final eval {which}: {out[which]}")
    if last_is_best:
        out["last"] = out["best"]
    return out


def _write_log(path: Path, cfg: COConfig, device, data_info, model, st: dict, done: bool) -> dict:
    payload = {"meta": run_metadata(cfg.seed, asdict(cfg), device), "name": run_name(cfg), "data": data_info,
               "k": cfg.k, "alpha": cfg.alpha, "n_params": sum(p.numel() for p in model.parameters()),
               "done": done, **{k: v for k, v in st.items() if k not in ("after_left", "probes_since")}}
    save_json(path, payload)
    return payload


# ---------------------------------------------------------------- CLI

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", choices=sorted(GRIDS))
    p.add_argument("--index", type=int, default=None)
    p.add_argument("--list", action="store_true", help="print the runs of --grid and exit")
    p.add_argument("--count", action="store_true", help="print the number of runs of --grid and exit")
    p.add_argument("--pending", action="store_true",
                   help="print the comma-separated indices of the runs of --grid not finished yet, and exit")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    scalar = {f.name: f.type for f in fields(COConfig) if f.type in ("int", "float", "str")}
    for name, typ in scalar.items():
        p.add_argument("--" + name.replace("_", "-"), type={"int": int, "float": float, "str": str}[typ],
                       default=None)
    p.add_argument("--clip", type=int, choices=[0, 1], default=None)
    a = p.parse_args()

    runs = list(GRIDS[a.grid]()) if a.grid else [{}]
    if a.count:
        print(len(runs))
        return
    cli = {k: getattr(a, k) for k in scalar if getattr(a, k) is not None}
    if a.clip is not None:
        cli["clip"] = bool(a.clip)
    if a.list:
        for i, r in enumerate(runs):
            print(i, run_name(COConfig(**{**r, **cli})))
        return
    if a.pending:
        def finished(cfg):
            path = LOG_DIR / f"{run_name(cfg)}.json"
            return path.exists() and load_json(path).get("done")
        print(",".join(str(i) for i, r in enumerate(runs) if not finished(COConfig(**{**r, **cli}))))
        return
    if a.grid and a.index is None:
        p.error("--grid needs --index (or --list / --count)")
    cfg = COConfig(**{**runs[a.index or 0], **cli})
    device = get_device(a.device)
    print(f"run={run_name(cfg)} device={device} k={cfg.k:.4f} alpha={cfg.alpha:.4f} cfg={asdict(cfg)}")
    train_run(cfg, device, a.data_dir)


if __name__ == "__main__":
    main()
