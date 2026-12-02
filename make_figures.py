"""Collect every finished run under runs/ and draw paper-comparable figures.

  python make_figures.py --runs runs --out figures

Writes (only the figures whose runs exist):
  figures/fig_b7_batch_epochs.{png,pdf}  ~ paper Fig. B.7 (CIFAR-10): linear eval vs batch size and epochs
  figures/fig_b8_temperature.{png,pdf}   ~ paper Fig. B.8 (CIFAR-10): linear eval vs temperature and batch size
  figures/fig_ablations.{png,pdf}        augmentation (Sec. 3) and projection-head / h-vs-z (Sec. 4.2) ablations,
                                         with the random-init floor and supervised ceiling
  figures/results.csv, figures/results.md  every run in one table

Error bars are the std over runs that share a config (e.g. several SEEDs); the paper's
B.7/B.8 bars are the std over 3 learning rates instead. Note the paper used ResNet-50.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Palette (validated default): ordinal blue ramp for batch size, categorical slots for the rest.
BLUE_RAMP = {3: ["#86b6ef", "#2a78d6", "#104281"], 4: ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
             2: ["#86b6ef", "#1c5cab"], 1: ["#2a78d6"]}
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
REF_GRAY = "#b5b3ab"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(runs_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        a_path = os.path.join(d, "args.json")
        if not os.path.exists(a_path):
            continue
        a = json.load(open(a_path))
        if "lr" in a and "temperature" not in a:  # supervised.py doesn't write args.json; skip anything odd
            continue
        row = dict(run=os.path.basename(d), batch_size=a.get("batch_size"), epochs=a.get("epochs"),
                   temperature=a.get("temperature"), head=a.get("head"), crop_only=a.get("no_color", False),
                   seed=a.get("seed"), lr_scale=a.get("lr_scale"))
        for layer in ("h", "z"):
            p = os.path.join(d, f"eval_{layer}.json")
            row[f"acc_{layer}"] = 100 * json.load(open(p))["test_acc"] if os.path.exists(p) else None
        log = os.path.join(d, "log.csv")
        if os.path.exists(log):
            last = list(csv.DictReader(open(log)))[-1:]
            row["train_hours"] = round(float(last[0]["time_s"]) / 3600, 2) if last else None
        if row["acc_h"] is not None:
            rows.append(row)
    refs = {}
    p = os.path.join(runs_dir, "random_init_eval.json")
    if os.path.exists(p):
        refs["random"] = 100 * json.load(open(p))["test_acc"]
    p = os.path.join(runs_dir, "supervised", "eval.json")
    if os.path.exists(p):
        refs["supervised"] = 100 * json.load(open(p))["test_acc"]
    return rows, refs


def agg(vals):
    v = np.array(vals, dtype=float)
    return v.mean(), (v.std() if len(v) > 1 else 0.0), len(v)


def is_default(r, tau=0.5):
    return r["head"] == "nonlinear" and not r["crop_only"] and abs(r["temperature"] - tau) < 1e-9


def grouped_bars(ax, groups, series, value, colors, series_label):
    """groups on x, one bar per series inside each group; value(g, s) -> (mean, std, n) or None."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for j, s in enumerate(series):
        means, stds, xs = [], [], []
        for i, g in enumerate(groups):
            v = value(g, s)
            if v is None:
                continue
            means.append(v[0]); stds.append(v[1]); xs.append(x[i] - 0.4 + width * (j + 0.5))
        if xs:
            ax.bar(xs, means, width * 0.92, color=colors[j], label=series_label(s), edgecolor=SURFACE, linewidth=1)
            if any(stds):
                ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.set_xticks(x)
    return x


def ylim_from(vals, refs=()):
    lo = min(list(vals) + list(refs))
    hi = max(list(vals) + list(refs))
    return max(0, np.floor((lo - 5) / 5) * 5), min(100, np.ceil((hi + 2) / 5) * 5)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


def fig_b7(rows, out):
    sel = [r for r in rows if is_default(r)]
    cells = defaultdict(list)
    for r in sel:
        cells[(r["epochs"], r["batch_size"])].append(r["acc_h"])
    # keep only epoch counts run at >= 2 batch sizes (e.g. drops the lone 1000-epoch baseline)
    per_ep = defaultdict(set)
    for e, b in cells:
        per_ep[e].add(b)
    cells = {k: v for k, v in cells.items() if len(per_ep[k[0]]) >= 2}
    epochs = sorted({e for e, _ in cells})
    batches = sorted({b for _, b in cells})
    if len(epochs) * len(batches) < 2 or len(batches) < 2:
        print("skip Fig. B.7: need >= 2 batch sizes (run slurm/sweep.sbatch)")
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    style(ax)
    grouped_bars(ax, epochs, batches, lambda e, b: agg(cells[(e, b)]) if cells.get((e, b)) else None,
                 BLUE_RAMP.get(len(batches), CATEGORICAL), lambda b: f"{b}")
    ax.set_xticklabels([str(e) for e in epochs])
    ax.set_xlabel("Training epochs", color=INK2)
    ax.set_ylabel("Linear eval top-1 (%)", color=INK2)
    ax.set_ylim(*ylim_from([np.mean(v) for v in cells.values()]))
    ax.legend(title="Batch size", frameon=False, ncol=len(batches), loc="upper left", fontsize=8, title_fontsize=8)
    ax.set_title("CIFAR-10, ResNet-18: batch size and training epochs (cf. paper Fig. B.7)", color=INK, fontsize=10, loc="left")
    save(fig, out, "fig_b7_batch_epochs")


def fig_b8(rows, out, epochs=None):
    base = [r for r in rows if r["head"] == "nonlinear" and not r["crop_only"]]
    taus = sorted({r["temperature"] for r in base})
    if len(taus) < 2:
        print("skip Fig. B.8: need >= 2 temperatures (MODE=temp sbatch slurm/sweep.sbatch)")
        return
    # use the epoch count where the most temperatures were run
    if epochs is None:
        by_ep = defaultdict(set)
        for r in base:
            by_ep[r["epochs"]].add(r["temperature"])
        epochs = max(by_ep, key=lambda e: (len(by_ep[e]), e))
    cells = defaultdict(list)
    for r in base:
        if r["epochs"] == epochs:
            cells[(r["batch_size"], r["temperature"])].append(r["acc_h"])
    batches = sorted({b for b, _ in cells})
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    style(ax)
    grouped_bars(ax, batches, taus, lambda b, t: agg(cells[(b, t)]) if cells.get((b, t)) else None,
                 CATEGORICAL, lambda t: f"τ = {t:g}")
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_xlabel("Batch size", color=INK2)
    ax.set_ylabel("Linear eval top-1 (%)", color=INK2)
    ax.set_ylim(*ylim_from([np.mean(v) for v in cells.values()]))
    ax.legend(frameon=False, ncol=len(taus), loc="upper left", fontsize=8)
    ax.set_title(f"CIFAR-10, ResNet-18: temperature, {epochs} epochs (cf. paper Fig. B.8)", color=INK, fontsize=10, loc="left")
    save(fig, out, "fig_b8_temperature")


def fig_ablations(rows, refs, out, epochs=None, batch=512):
    cand = [r for r in rows if r["batch_size"] == batch and abs(r["temperature"] - 0.5) < 1e-9]
    if epochs is None:  # the epoch count with the most distinct ablations
        by_ep = defaultdict(set)
        for r in cand:
            by_ep[r["epochs"]].add((r["head"], r["crop_only"]))
        if not by_ep:
            print("skip ablation figure: no bs-512 runs")
            return
        epochs = max(by_ep, key=lambda e: (len(by_ep[e]), e))
    cand = [r for r in cand if r["epochs"] == epochs]
    pick = lambda f, key="acc_h": [r[key] for r in cand if f(r) and r[key] is not None]
    bars = [
        ("Crop only (no color)", pick(lambda r: r["crop_only"] and r["head"] == "nonlinear")),
        ("No projection head", pick(lambda r: r["head"] == "none" and not r["crop_only"])),
        ("Linear head", pick(lambda r: r["head"] == "linear" and not r["crop_only"])),
        ("Non-linear head on z", pick(lambda r: r["head"] == "nonlinear" and not r["crop_only"], "acc_z")),
        ("SimCLR (non-linear head, h)", pick(lambda r: r["head"] == "nonlinear" and not r["crop_only"])),
    ]
    bars = [(n, agg(v)) for n, v in bars if v]
    if len(bars) < 2:
        print("skip ablation figure: fewer than 2 ablations finished")
        return
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(bars) + 1.2))
    style(ax)
    ax.yaxis.grid(False); ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(True); ax.spines["left"].set_color(AXIS)
    y = np.arange(len(bars))
    means = [m for _, (m, s, n) in bars]
    colors = [CATEGORICAL[0] if n.startswith("SimCLR") else "#86b6ef" for n, _ in bars]
    ax.barh(y, means, 0.62, color=colors, xerr=[s for _, (m, s, n) in bars], error_kw=dict(ecolor=INK2, elinewidth=1))
    for yi, m in zip(y, means):
        ax.text(m + 0.4, yi, f"{m:.1f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in bars], color=INK)
    lo = 0 if "random" in refs else max(0, np.floor((min(means) - 10) / 10) * 10)
    ax.set_xlim(lo, 100)
    for key, label in (("random", "random init"), ("supervised", "supervised")):
        if key in refs:
            ax.axvline(refs[key], color=REF_GRAY, linestyle="--", linewidth=1)
            ax.text(refs[key], len(bars) - 0.4, f" {label} {refs[key]:.1f}", fontsize=7.5, color=MUTED, va="bottom")
    ax.set_xlabel("Linear eval top-1 (%)", color=INK2)
    ax.set_title(f"Ablations, batch {batch}, {epochs} epochs (cf. paper Sec. 3, 4.2)",
                 color=INK, fontsize=10, loc="left", pad=14)
    save(fig, out, "fig_ablations")


def tables(rows, refs, out):
    keys = ["run", "batch_size", "epochs", "temperature", "head", "crop_only", "seed", "acc_h", "acc_z", "train_hours"]
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: "" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in rows]
    for k, v in refs.items():
        lines.append(f"\n{k} reference: {v:.2f}%")
    open(os.path.join(out, "results.md"), "w").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(out, "results.csv"), "and results.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--b8-epochs", type=int, default=None, help="epoch count for Fig. B.8 (default: auto)")
    ap.add_argument("--ablation-epochs", type=int, default=None, help="epoch count for the ablation figure (default: auto)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    rows, refs = load(args.runs)
    print(f"found {len(rows)} evaluated runs; references: {refs or 'none'}")
    if not rows:
        return
    tables(rows, refs, args.out)
    fig_b7(rows, args.out)
    fig_b8(rows, args.out, args.b8_epochs)
    fig_ablations(rows, refs, args.out, args.ablation_epochs)


if __name__ == "__main__":
    main()
