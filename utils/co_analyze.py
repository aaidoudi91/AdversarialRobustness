"""Summarise the catastrophic-overfitting runs written by utils/co_train.py (results/co/*.json).
Run: python -m utils.co_analyze [--glob 'co_*e30*'] [--csv out.csv]"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict

from .co_train import LOG_DIR
from .common import load_json


def collapse_epoch(probes: list[dict], drop: float = 0.5, min_peak: float = 15.0):
    """First probe whose PGD accuracy falls below (1 - drop) x running max (once max >= min_peak)."""
    peak = 0.0
    for p in probes:
        peak = max(peak, p["pgd"])
        if peak >= min_peak and p["pgd"] < (1 - drop) * peak:
            return p["epoch"]
    return None


def sustained_collapse(probes: list[dict], drop: float = 0.5, min_peak: float = 15.0, span: float = 1.0):
    """First probe after which PGD accuracy stays below (1 - drop) x running max for `span` epochs.
    Same rule as collapse_epoch, but a dip that recovers within one epoch is not counted."""
    peak = 0.0
    for i, p in enumerate(probes):
        peak = max(peak, p["pgd"])
        if peak >= min_peak and p["pgd"] < (1 - drop) * peak:
            win = [q for q in probes[i:] if q["epoch"] <= p["epoch"] + span]
            if win[-1]["epoch"] >= p["epoch"] + span - 0.2 and all(q["pgd"] < (1 - drop) * peak for q in win):
                return p["epoch"]
    return None


def rows(pattern: str) -> list[dict]:
    out = []
    for path in sorted(LOG_DIR.glob(pattern + ".json")):
        d = load_json(path)
        if not d.get("done"):
            continue
        c = d["meta"]["config"]
        h = d["history"]
        fe = d.get("final_eval", {})
        out.append({
            "name": d["name"], "alpha": c["alpha_mult"], "k": c["k_mult"], "clip": c["clip"], "seed": c["seed"],
            "co_epoch": collapse_epoch(d["probes"]),
            "best_epoch": d["best"]["epoch"], "best_val_pgd": d["best"]["val_rob"],
            "last_val_pgd": h[-1]["val_rob"], "last_val_nat": h[-1]["val_nat"],
            "last_adv_train": h[-1]["val_adv_train"],
            "min_grad_align": min(p["grad_align"] for p in d["probes"][1:]),
            "best_nat": fe.get("best", {}).get("natural"), "best_linf": fe.get("best", {}).get("linf"),
            "best_l2": fe.get("best", {}).get("l2"), "best_score": fe.get("best", {}).get("score"),
            "s_per_epoch": statistics.mean(r["train_seconds"] + r["eval_seconds"] for r in h),
        })
    return out


def fmt(v, w=6, p=1):
    return f"{'-':>{w}s}" if v is None else f"{v:{w}.{p}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glob", default="co_*")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rs = rows(a.glob)
    print(f"{len(rs)} finished runs\n")
    head = ("clip", "alpha", "k", "seed", "CO ep", "best_ep", "PGDbest", "PGDlast", "advtr", "nat", "Linf",
            "L2", "score", "galign", "s/ep")
    print(" ".join(f"{h:>7s}" for h in head))
    for r in sorted(rs, key=lambda r: (not r["clip"], r["alpha"], r["k"], r["seed"])):
        print(f"{'clip' if r['clip'] else 'noclip':>7s} {r['alpha']:7g} {r['k']:7g} {r['seed']:7d} "
              f"{fmt(r['co_epoch'], 7, 2)} {r['best_epoch']:7d} {fmt(r['best_val_pgd'], 7)} {fmt(r['last_val_pgd'], 7)} "
              f"{fmt(r['last_adv_train'], 7)} {fmt(r['best_nat'], 7)} {fmt(r['best_linf'], 7)} {fmt(r['best_l2'], 7)} "
              f"{fmt(r['best_score'], 7)} {fmt(r['min_grad_align'], 7, 2)} {fmt(r['s_per_epoch'], 7, 0)}")

    print("\nper configuration (mean over seeds):")
    groups = defaultdict(list)
    for r in rs:
        groups[(r["clip"], r["alpha"], r["k"])].append(r)
    print(f"{'clip':>7s} {'alpha':>6s} {'k':>5s} {'n':>3s} {'CO':>5s} {'CO epochs':>14s} {'score':>7s} {'PGDlast':>8s}")
    for (clip, al, k), g in sorted(groups.items(), key=lambda kv: (not kv[0][0], kv[0][1], kv[0][2])):
        cos = [r["co_epoch"] for r in g if r["co_epoch"] is not None]
        sc = [r["best_score"] for r in g if r["best_score"] is not None]
        print(f"{'clip' if clip else 'noclip':>7s} {al:6g} {k:5g} {len(g):3d} {len(cos):2d}/{len(g):<2d} "
              f"{','.join(f'{c:.1f}' for c in cos) or '-':>14s} {fmt(statistics.mean(sc) if sc else None, 7)} "
              f"{fmt(statistics.mean(r['last_val_pgd'] for r in g), 8)}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        print("saved:", a.csv)


if __name__ == "__main__":
    main()
