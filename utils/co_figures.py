"""Figures and statistics of the catastrophic-overfitting (CO) experiment (results/co/*.json).

Main grid: 60 epochs, alpha in {1.25, 1.5} x eps, k in {0, 0.25, ..., 2} x eps, with and without the
projection on the eps-ball; seeds 0-4 for alpha = 1.5 and 0-2 for alpha = 1.25 (extra seeds dropped so
that every cell has the same size). CO date = sustained_collapse (probe PGD-5 accuracy below half of
its running maximum during at least one epoch).

Run: python -m utils.co_figures [--out report/figures]
Writes fig_*.pdf / fig_*.png, co_runs.csv (one row per run) and co_configs.csv (one row per cell),
and prints the statistical tests quoted in the report."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .co_analyze import collapse_epoch, sustained_collapse
from .co_train import LOG_DIR
from .common import load_json

EPOCHS = 60
SEEDS = {1.5: range(5), 1.25: range(3)}
EPS_L2_UNIT = 0.03 * math.sqrt(3 * 32 * 32)  # l2 norm of an FGSM perturbation of size eps

# Light-mode chart tokens (dataviz reference palette).
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_NOCLIP, C_CLIP = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
K_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#0d366b"]


# ----------------------------------------------------------------------------------------- data
def perturbation_stats(alpha: float, k: float, clip: bool, n: int = 400_001) -> tuple[float, float]:
    """Per coordinate, in units of eps: mean m of delta along sign(grad) and std s of delta, for
    delta = alpha*sign(g) + u (u ~ U[-k, k]), projected on [-1, 1] when clip. Ignores the [0, 1] box."""
    u = np.linspace(-k, k, n) if k > 0 else np.zeros(1)
    d = u + alpha
    if clip:
        d = np.clip(d, -1.0, 1.0)
    return float(d.mean()), float(d.std())


DECOUPLE_ALPHAS = (0.75, 1.0, 1.75, 2.0)  # grid `decouple` (report/prereg_decouple.md), seeds 0-2, no projection


def keep_run(c: dict, grid: str) -> bool:
    if c["epochs"] != EPOCHS:
        return False
    if grid == "decouple":
        return c["alpha_mult"] in DECOUPLE_ALPHAS and not c["clip"] and c["seed"] in range(3)
    return c["seed"] in SEEDS.get(c["alpha_mult"], ())


def load_runs(grid: str = "main"):
    import pandas as pd

    rows = []
    for path in sorted(LOG_DIR.glob("co_*.json")):
        d = load_json(path)
        c = d["meta"]["config"]
        if not d.get("done") or not keep_run(c, grid):
            continue
        pr, h, fe = d["probes"], d["history"], d.get("final_eval", {})
        co = sustained_collapse(pr)
        # Blind spot of the detector: a run that collapses before its PGD accuracy ever reaches 15 % is an
        # immediate collapse (rule fixed in report/prereg_decouple.md; no such run in the main grid).
        if co is None and max(p["pgd"] for p in pr) <= 15.0 and h[-1]["val_rob"] < 10.0:
            co = 0.0
        healthy = [r for r in h if co is None or r["epoch"] <= co] or h[:1]
        rows.append({
            "name": d["name"], "alpha": c["alpha_mult"], "k": c["k_mult"], "proj": bool(c["clip"]), "seed": c["seed"],
            "co": co, "co_first_dip": collapse_epoch(pr), "t": EPOCHS if co is None else co, "E": int(co is not None),
            "max_val_pgd": max(r["val_rob"] for r in h), "last_val_pgd": h[-1]["val_rob"], "last_val_nat": h[-1]["val_nat"],
            "delta_l2": float(np.mean([r["train_l2"] for r in healthy])),
            "best_epoch": d["best"]["epoch"],
            **{f"best_{k}": fe["best"][k] for k in ("natural", "linf", "l2", "score")},
            **{f"last_{k}": fe["last"][k] for k in ("natural", "linf", "l2", "score")},
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ms = {key: perturbation_stats(*key) for key in set(zip(df.alpha, df.k, df.proj))}
    df["m"] = [ms[key][0] for key in zip(df.alpha, df.k, df.proj)]
    df["s"] = [ms[key][1] for key in zip(df.alpha, df.k, df.proj)]
    return df


def recovery_epoch(probes: list[dict], co: float, frac: float = 0.75):
    """First probe after the collapse with PGD >= frac x pre-collapse peak, staying above half of it for 1 epoch."""
    peak = max(p["pgd"] for p in probes if p["epoch"] <= co)
    post = [p for p in probes if p["epoch"] > co]
    for i, p in enumerate(post):
        if p["pgd"] >= frac * peak:
            win = [q for q in post[i:] if q["epoch"] <= p["epoch"] + 1]
            if win[-1]["epoch"] >= p["epoch"] + 0.8 and all(q["pgd"] >= 0.5 * peak for q in win):
                return p["epoch"]
    return None


# ----------------------------------------------------------------------------------------- style
def style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "font.size": 8,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlesize": 8.5,
        "axes.titlecolor": INK, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 7.5, "legend.labelcolor": INK2,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "savefig.dpi": 220, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    print("saved", out / f"{name}.pdf")


def variant_label(clip: bool) -> str:
    return "FGSM-RS (projected)" if clip else "N-FGSM (not projected)"


# ----------------------------------------------------------------------------------------- figures
def fig_survival(df, out: Path):
    """Fraction of runs not yet collapsed vs epoch, one curve per k; rows alpha, columns variant."""
    import matplotlib.pyplot as plt

    ks = sorted(df.k.unique())
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
    for i, alpha in enumerate((1.5, 1.25)):
        for j, clip in enumerate((False, True)):
            ax = axes[i, j]
            for kk, col in zip(ks, K_RAMP):
                g = df[(df.alpha == alpha) & (df.proj == clip) & (df.k == kk)]
                t = np.sort(g.t[g.E == 1].to_numpy())
                xs = np.concatenate([[0], t, [EPOCHS]])
                ys = 1 - np.concatenate([[0], np.arange(1, len(t) + 1), [len(t)]]) / len(g)
                ax.step(xs, ys, where="post", color=col, label=f"{kk:g}", lw=1.4)
            n = len(df[(df.alpha == alpha) & (df.proj == clip) & (df.k == ks[0])])
            ax.set_title(f"{variant_label(clip)},  α = {alpha:g} ε  ({n} seeds per k)")
            ax.set_xlim(0, EPOCHS)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xticks(range(0, 61, 10))
            if j == 0:
                ax.set_ylabel("fraction of runs not collapsed")
            if i == 1:
                ax.set_xlabel("epoch")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, title="k / ε", loc="center right", bbox_to_anchor=(1.07, 0.5), title_fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "fig_survival")
    plt.close(fig)


def fig_time_to_co(df, out: Path):
    """Epoch of collapse vs k: one dot per run, runs without collapse in a band above 60, median line."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, alpha in zip(axes, (1.5, 1.25)):
        for clip, col, dx in ((False, C_NOCLIP, -0.035), (True, C_CLIP, 0.035)):
            g = df[(df.alpha == alpha) & (df.proj == clip)]
            rng = np.random.default_rng(0)
            y = np.where(g.E == 1, g.t, 66.0) + np.where(g.E == 1, 0.0, rng.uniform(-1.2, 1.2, len(g)))
            ax.scatter(g.k + dx, y, s=16, color=col, edgecolor="white", linewidth=0.8, zorder=3,
                       label=variant_label(clip))
            med = g.groupby("k").t.median()
            ax.plot(med.index + dx, med.values, color=col, lw=1.2, alpha=0.8, zorder=2)
        ax.axhspan(62.5, 69.5, color="#f0efec", zorder=0)
        ax.set_title(f"α = {alpha:g} ε  ({len(SEEDS[alpha])} seeds per point)")
        ax.set_xlabel("random-start radius k / ε")
        ax.set_xticks(np.arange(0, 2.01, 0.25))
        ax.set_xlim(-0.12, 2.12)
        ax.set_ylim(0, 70)
        ax.set_yticks(list(range(0, 61, 10)) + [66])
        ax.set_yticklabels([str(v) for v in range(0, 61, 10)] + ["none"])
    axes[0].set_ylabel("epoch of collapse")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out, "fig_time_to_co")
    plt.close(fig)


def fig_mechanism(df, cfg, logit, out: Path):
    """(a) CO rate vs measured ||delta||_2: the norm alone does not order the configurations.
    (b) CO rate vs m - s (aligned step minus noise std): the four families fall on one curve."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for (alpha, clip), g in cfg.groupby(["alpha", "proj"]):
        col = C_CLIP if clip else C_NOCLIP
        mk = "o" if alpha == 1.5 else "s"
        ls = "-" if alpha == 1.5 else "--"
        lab = f"{'projected' if clip else 'not projected'}, α = {alpha:g} ε"
        g = g.sort_values("k")
        axes[0].plot(g.delta_l2 / EPS_L2_UNIT, g.co_rate, ls, color=col, lw=1.0, alpha=0.7, zorder=2)
        axes[0].scatter(g.delta_l2 / EPS_L2_UNIT, g.co_rate, marker=mk, s=18, color=col, edgecolor="white",
                        linewidth=0.8, zorder=3, label=lab)
        axes[1].scatter(g.m - g.s, g.co_rate, marker=mk, s=18, color=col, edgecolor="white", linewidth=0.8,
                        zorder=3, label=lab)
        if alpha == 1.5:  # mark the two ends of the k sweep
            for row, txt, up in ((g.iloc[0], "k = 0", True), (g.iloc[-1], "k = 2ε", False)):
                axes[0].annotate(txt, (row.delta_l2 / EPS_L2_UNIT, row.co_rate), xytext=(0, 7 if up else -11),
                                 textcoords="offset points", ha="center", fontsize=6.5, color=INK2)
    axes[0].set_xlabel("mean ‖δ‖₂ during training  (units of ε√d, the FGSM norm)")
    axes[0].set_ylabel("fraction of runs collapsed by epoch 60")
    axes[0].set_title("(a) Collapse rate vs perturbation norm")
    z = np.linspace(-0.1, 1.6, 200)
    c0, cm, cs = logit
    axes[1].plot(z, 1 / (1 + np.exp(-(c0 + cm * z))), color=MUTED, lw=1.2, zorder=1,
                 label="logistic fit on m − s")
    axes[1].axvline(-c0 / cm, color=AXIS, lw=0.8, zorder=0)
    axes[1].text(-c0 / cm + 0.03, 0.08, f"m − s = {-c0 / cm:.2f} ε", fontsize=6.5, color=INK2)
    axes[1].set_xlabel("aligned step m minus noise std s  (units of ε)")
    axes[1].set_title("(b) Gradient-aligned step versus noise")
    for ax in axes:
        ax.set_ylim(-0.12, 1.12)
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05), fontsize=6.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out, "fig_mechanism")
    plt.close(fig)


def fig_tradeoff(df, out: Path):
    """Final APGD evaluation of the best checkpoint vs k (mean and min-max over seeds)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharex=True)
    metrics = (("best_linf", "ℓ∞ APGD accuracy (ε = 0.03), %"), ("best_l2", "ℓ2 APGD accuracy (ε = 0.5), %"),
               ("best_natural", "clean accuracy, %"))
    for ax, (key, lab) in zip(axes, metrics):
        for (alpha, clip), g in df.groupby(["alpha", "proj"]):
            col = C_CLIP if clip else C_NOCLIP
            ls = "-" if alpha == 1.5 else "--"
            s = g.groupby("k")[key].agg(["mean", "min", "max"])
            ax.plot(s.index, s["mean"], ls, color=col, lw=1.4,
                    label=f"{'projected' if clip else 'not projected'}, α = {alpha:g} ε")
            ax.fill_between(s.index, s["min"], s["max"], color=col, alpha=0.10, lw=0)
        ax.set_title(lab, fontsize=7.5)
        ax.set_xlabel("k / ε")
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
    axes[2].legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    save(fig, out, "fig_tradeoff")
    plt.close(fig)


def fig_trajectories(out: Path, names: list[tuple[str, str]]):
    """Probe accuracies and gradient alignment along training for a few example runs."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(names), figsize=(7.0, 3.2), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [2, 1]})
    for j, (name, title) in enumerate(names):
        d = load_json(LOG_DIR / f"{name}.json")
        pr = d["probes"]
        ep = np.array([p["epoch"] for p in pr])
        for key, col, lab in (("clean", MUTED, "clean"), ("adv_train", C_CLIP, "training attack"),
                              ("pgd", C_NOCLIP, "PGD-5")):
            axes[0, j].plot(ep, [p[key] for p in pr], color=col, lw=1.0, label=lab)
        axes[1, j].plot(ep, [p["grad_align"] for p in pr], color=INK2, lw=1.0)
        co = sustained_collapse(pr)
        for ax in axes[:, j]:
            if co is not None:
                ax.axvline(co, color=AXIS, lw=0.8, zorder=0)
        axes[0, j].set_title(title, fontsize=7.5)
        axes[1, j].set_xlabel("epoch")
        axes[1, j].set_ylim(-0.05, 1.05)
    axes[0, 0].set_ylabel("probe accuracy, %")
    axes[1, 0].set_ylabel("gradient alignment")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out, "fig_trajectories")
    plt.close(fig)


# ----------------------------------------------------------------------------------------- stats
def statistics_report(df, cfg):
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.duration.hazard_regression import PHReg
    from statsmodels.duration.survfunc import survdiff

    print(f"\n{len(df)} runs; collapses: {int(df.E.sum())}")
    agree = ((df.co.isna() & df.co_first_dip.isna()) | ((df.co - df.co_first_dip).abs() < 1.5)).mean()
    print(f"sustained vs first-dip collapse rule agree (same verdict, date within 1.5 epoch): {agree:.3f}")
    print(f"non-collapsed runs: min last-epoch val PGD-10 accuracy = {df[df.E == 0].last_val_pgd.min():.1f}")
    print("\nper-family Cox model, hazard ~ k:")
    for (alpha, clip), g in df.groupby(["alpha", "proj"]):
        r = PHReg(g.t.to_numpy(), g[["k"]].to_numpy(), status=g.E.to_numpy()).fit()
        print(f"  alpha {alpha:g} {'clip  ' if clip else 'noclip'}: log-HR per unit k = {r.params[0]:+.2f} "
              f"(se {r.bse[0]:.2f}), p = {r.pvalues[0]:.1e}")
    print("\nclip vs noclip, log-rank stratified by k (strata with at least one collapse):")
    for alpha in (1.5, 1.25):
        for lo, hi in ((0, 0.5), (0.75, 1.25), (1.5, 2)):
            g = df[(df.alpha == alpha) & (df.k >= lo) & (df.k <= hi)]
            g = g[g.groupby("k").E.transform("sum") > 0]
            if g.E.sum() == 0:
                continue
            _, p = survdiff(g.t.to_numpy(), g.E.to_numpy(), g.proj.astype(int).to_numpy(), strata=g.k.astype(str).to_numpy())
            med = g.groupby("proj").t.median()
            print(f"  alpha {alpha:g}, k in [{lo}, {hi}]: p = {p:.1e}; median epoch noclip {med.get(False, np.nan):.1f}, "
                  f"clip {med.get(True, np.nan):.1f}")
    g = df[(df.alpha == 1.5) & df.proj & (df.k <= 0.5)]
    _, p = survdiff(g.t.to_numpy(), g.E.to_numpy(), g.k.astype(str).to_numpy())
    print(f"\nidentical perturbation law (projected, alpha 1.5, k in 0/0.25/0.5): log-rank p = {p:.2f}")
    print("\nCox models on all runs (log-likelihood, higher is better):")
    for cols in (["delta_l2"], ["m", "s"], ["m", "s", "delta_l2"]):
        r = PHReg(df.t.to_numpy(), df[cols].to_numpy(), status=df.E.to_numpy()).fit()
        coefs = ", ".join(f"{c} {b:+.2f} (p {q:.1e})" for c, b, q in zip(cols, r.params, r.pvalues))
        print(f"  {cols}: llf {r.llf:.1f}; {coefs}")
    print("\nlogistic regression of 'collapsed by epoch 60':")
    out = {}
    for cols in (["delta_l2"], ["m", "s"]):
        r = sm.Logit(df.E, sm.add_constant(df[cols])).fit(disp=0)
        print(f"  {cols}: llf {r.llf:.1f}; " + ", ".join(f"{c} {b:+.2f}" for c, b in r.params.items()))
        out[tuple(cols)] = r
    r = out[("m", "s")]
    print(f"  50% boundary: s = {-r.params['const'] / r.params['s']:.2f} + {-r.params['m'] / r.params['s']:.2f} m")
    rz = sm.Logit(df.E, sm.add_constant(pd.DataFrame({"z": df.m - df.s}))).fit(disp=0)
    print(f"  on z = m - s: llf {rz.llf:.1f}; boundary z = {-rz.params['const'] / rz.params['z']:.2f}")
    return (rz.params["const"], rz.params["z"], 0.0)


FROZEN_SLOPE, FROZEN_Z0 = 13.3, 0.69  # rule fitted on the main grid, frozen in report/prereg_decouple.md
C_SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4


def frozen_p(z):
    return 1 / (1 + np.exp(-FROZEN_SLOPE * (np.asarray(z) - FROZEN_Z0)))


def decouple_report(out: Path) -> None:
    """Pre-registered test of the m - s rule on the `decouple` grid."""
    import matplotlib.pyplot as plt
    import statsmodels.api as sm

    df = load_runs("decouple")
    if df.empty:
        print("no finished run of the decouple grid")
        return
    df["z"] = (df.m - df.s).round(2)
    cell = df.groupby(["alpha", "k"]).agg(z=("z", "first"), s=("s", "first"), n=("E", "size"), n_co=("E", "sum"),
                                          co_rate=("E", "mean"), median_t=("t", "median"),
                                          best_score=("best_score", "mean")).reset_index()
    cell.to_csv(out / "decouple_cells.csv", index=False)
    df.to_csv(out / "decouple_runs.csv", index=False)
    print(cell.round(2).to_string())
    pred = frozen_p(df.z) > 0.5
    print(f"\n{len(df)} runs. Frozen rule accuracy: {(pred == (df.E == 1)).mean():.3f} (prediction: >= 0.80)")
    hi, lo = cell[cell.z >= 0.84], cell[cell.z <= 0.54]
    print(f"cells z >= 0.84 with >= 2/3 collapses: {(hi.co_rate >= 2 / 3 - 1e-9).sum()}/{len(hi)}; "
          f"cells z <= 0.54 with <= 1/3 collapses: {(lo.co_rate <= 1 / 3 + 1e-9).sum()}/{len(lo)}")
    if 0 < df.E.sum() < len(df):
        try:
            r = sm.Logit(df.E, sm.add_constant(df[["m", "s"]])).fit(disp=0)
            print("refit on (m, s), decouple runs only:", r.params.round(2).to_dict(),
                  f"boundary s = {-r.params['const'] / r.params['s']:.2f} + {-r.params['m'] / r.params['s']:.2f} m")
        except Exception as e:  # perfect separation
            print("refit failed:", type(e).__name__, e)
    style()
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    z = np.linspace(0.3, 1.05, 200)
    ax.plot(z, frozen_p(z), color=MUTED, lw=1.2, zorder=1, label="rule frozen before the runs")
    for i, (col, (alpha, g)) in enumerate(zip(C_SERIES, cell.groupby("alpha"))):
        g = g.sort_values("z")
        dx, dy = (i - 1.5) * 0.009, (i - 1.5) * 0.012  # dodge: several series share identical points
        ax.plot(g.z + dx, g.co_rate + dy, "-o", color=col, lw=1.4, ms=5, mec="white", mew=0.8,
                label=f"m = {alpha:g}")
    ax.set_xlabel("aligned step m minus noise std s  (units of ε)")
    ax.set_ylabel("fraction of runs collapsed by epoch 60")
    ax.set_ylim(-0.08, 1.08)
    ax.set_title("Out-of-sample test, no projection, 3 seeds per point")
    ax.legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, out, "fig_decouple")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "report" / "figures"))
    ap.add_argument("--grid", choices=("main", "decouple"), default="main")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.grid == "decouple":
        decouple_report(out)
        return
    df = load_runs()
    rec = []
    for _, r in df.iterrows():
        rec.append(recovery_epoch(load_json(LOG_DIR / f"{r['name']}.json")["probes"], r.co) if r.E else None)
    df["recovery"] = rec
    cfg = df.groupby(["alpha", "proj", "k"]).agg(
        n=("E", "size"), n_co=("E", "sum"), co_rate=("E", "mean"), median_T=("t", "median"),
        n_recovered=("recovery", lambda s: int(s.notna().sum())), m=("m", "first"), s=("s", "first"),
        delta_l2=("delta_l2", "mean"), best_linf=("best_linf", "mean"), best_l2=("best_l2", "mean"),
        best_score=("best_score", "mean"), best_natural=("best_natural", "mean"),
        last_val_pgd=("last_val_pgd", "mean")).reset_index()
    df.to_csv(out / "co_runs.csv", index=False)
    cfg.to_csv(out / "co_configs.csv", index=False)
    print(cfg.round(2).to_string())
    print(f"\nrecoveries: {df.recovery.notna().sum()} of {int(df.E.sum())} collapsed runs; "
          f"still collapsed at epoch 60 (val PGD < 10%): {int(((df.E == 1) & (df.last_val_pgd < 10)).sum())}")
    logit = statistics_report(df, cfg)
    style()
    fig_survival(df, out)
    fig_time_to_co(df, out)
    fig_mechanism(df, cfg, logit, out)
    fig_tradeoff(df, out)
    fig_trajectories(out, [
        ("co_resnet18-w32_a1.5_k0_clip_constant0.05_e60_s0", "FGSM, projected (k = 0): collapse"),
        ("co_resnet18-w32_a1.5_k1.25_noclip_constant0.05_e60_s1", "not projected, k = 1.25 ε: collapse, recovery"),
        ("co_resnet18-w32_a1.5_k2_noclip_constant0.05_e60_s0", "not projected, k = 2 ε: no collapse"),
    ])


if __name__ == "__main__":
    main()
