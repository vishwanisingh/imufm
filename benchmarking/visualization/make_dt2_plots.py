#!/usr/bin/env python3
"""
Visualization scripts for the task-recognition benchmark (healthy vs patient).

Usage:
    python make_transfer_plots.py --csv transfer_results.csv --outdir figures

Schema note: this table is multi-class task recognition, trained on 10 subjects
and evaluated separately on a healthy group (n=10) and a patient group (n=40),
averaged over 5 seeds. Unlike the injury benchmark, the std columns are small
(~0.01-0.02), so the rankings here are reliable rather than seed-noise.

FRAMING CAVEAT: whether this is "transfer" (train healthy -> eval patient) or
"subgroup robustness" (mixed training, evaluate two held-out groups) depends on
the training composition, which is NOT in the CSV. Titles below stay neutral
("healthy vs patient"); retitle to "transfer" only once the train split is
confirmed to be healthy-only.

Figures produced:
    1. taskrec_healthy_vs_patient.png     - acc on each group, per model
    2. taskrec_acc_gap.png                - healthy->patient degradation
    3. taskrec_pretrained_vs_scratch.png  - pretraining effect (patient acc)
    4. taskrec_r2_minus_acc.png           - prediction-collapse diagnostic
    5. taskrec_macro_f1.png               - class-balanced ranking
    6. taskrec_scatter_healthy_patient.png- healthy vs patient scatter + y=x
    7. taskrec_retention_ratio.png        - patient/healthy retention
    8. taskrec_pretraining_both_groups.png- pretraining delta, healthy vs patient
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
SCRATCH_OF = {
    "imagebind": "imagebind_scratch",
    "moment": "moment_scratch",
    "sslwearables_head": "sslwearables_scratch_head",
    "sslwearables_left": "sslwearables_scratch_left",
    "sslwearables_right": "sslwearables_scratch_right",
    "unimts": "unimts_scratch",
}
SCRATCH_SET = set(SCRATCH_OF.values())

def short(name):
    return (name.replace("sslwearables_scratch_", "ssl_scr_")
                .replace("sslwearables_", "ssl_")
                .replace("_scratch", "_scr"))

def is_scratch(name):
    return name in SCRATCH_SET

C_HEALTHY = "#4C72B0"
C_PATIENT = "#C44E52"
C_PRE = "#4C72B0"
C_SCR = "#CCB974"
C_POS = "#55A868"
C_NEG = "#C44E52"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})


def load(csv_path):
    return pd.read_csv(csv_path, comment="#")


def _save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ---------------------------------------------------------------------------
# 1. Healthy vs patient accuracy, per model, sorted by patient acc
# ---------------------------------------------------------------------------
def plot_healthy_vs_patient(df, outdir):
    d = df.sort_values("patient_acc", ascending=True)
    y = np.arange(len(d))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(y + h / 2, d.healthy_acc, h, xerr=d.healthy_acc_std,
            color=C_HEALTHY, label="healthy (n=10)",
            error_kw=dict(ecolor="#333", capsize=2, lw=0.8))
    ax.barh(y - h / 2, d.patient_acc, h, xerr=d.patient_acc_std,
            color=C_PATIENT, label="patient (n=40)",
            error_kw=dict(ecolor="#333", capsize=2, lw=0.8))
    for yi, hv, pv in zip(y, d.healthy_acc, d.patient_acc):
        ax.text(hv + 0.014, yi + h / 2, f"{hv:.3f}", va="center", fontsize=7.5)
        ax.text(pv + 0.014, yi - h / 2, f"{pv:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in d.model], fontsize=8)
    ax.set_xlabel("Accuracy")
    ax.set_xlim(0, max(d.healthy_acc) + 0.10)
    ax.set_title("Task recognition — healthy vs patient accuracy\n"
                 "(sorted by patient accuracy)", fontsize=11)
    ax.legend(loc="lower right")
    _save(fig, outdir, "taskrec_healthy_vs_patient.png")


# ---------------------------------------------------------------------------
# 2. Accuracy gap (healthy - patient), sorted
# ---------------------------------------------------------------------------
def plot_acc_gap(df, outdir):
    d = df.sort_values("acc_gap", ascending=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(y, d.acc_gap, xerr=d.acc_gap_std, color="#8172B3",
            error_kw=dict(ecolor="#333", capsize=2, lw=0.8))
    for yi, g in zip(y, d.acc_gap):
        ax.text(g + 0.002, yi, f"{g:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in d.model], fontsize=8)
    ax.set_xlabel("Accuracy gap  (healthy − patient)")
    ax.set_title("Healthy → patient degradation\n"
                 "(larger = worse generalization to patients)", fontsize=11)
    ax.set_xlim(0, max(d.acc_gap) + 0.03)
    _save(fig, outdir, "taskrec_acc_gap.png")


# ---------------------------------------------------------------------------
# 3. Pretrained vs scratch (single metric)
# ---------------------------------------------------------------------------
def plot_pretrained_vs_scratch(df, outdir, metric="patient_acc"):
    std = metric.replace("_acc", "_acc_std")
    def get(m, col):
        r = df[df.model == m]
        return (r[col].values[0] if len(r) else np.nan)

    backbones = list(SCRATCH_OF.keys())
    backbones.sort(key=lambda b: get(b, metric), reverse=True)
    pre = [get(b, metric) for b in backbones]
    pre_e = [get(b, std) for b in backbones]
    scr = [get(SCRATCH_OF[b], metric) for b in backbones]
    scr_e = [get(SCRATCH_OF[b], std) for b in backbones]

    x = np.arange(len(backbones))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - w / 2, pre, w, yerr=pre_e, label="pretrained", color=C_PRE,
           error_kw=dict(capsize=3, lw=1))
    ax.bar(x + w / 2, scr, w, yerr=scr_e, label="from scratch", color=C_SCR,
           error_kw=dict(capsize=3, lw=1))
    for xi, a, b in zip(x, pre, scr):
        delta = a - b
        col = C_POS if delta >= 0 else C_NEG
        ax.annotate(f"{delta:+.3f}", (xi, max(a, b) + 0.015), ha="center",
                    fontsize=8, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([short(b) for b in backbones], rotation=15, ha="right",
                       fontsize=8)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_ylim(0, max(max(pre), max(scr)) + 0.08)
    ax.set_title(f"Effect of pretraining on task recognition ({metric})\n"
                 "green = pretraining helps, red = pretraining hurts",
                 fontsize=11)
    ax.legend(loc="upper right")
    _save(fig, outdir, "taskrec_pretrained_vs_scratch.png")


# ---------------------------------------------------------------------------
# 4. r@2 minus acc: prediction-collapse diagnostic
# ---------------------------------------------------------------------------
def plot_r2_minus_acc(df, outdir):
    d = df.copy()
    d["h_diff"] = d.healthy_r_at_2 - d.healthy_acc
    d["p_diff"] = d.patient_r_at_2 - d.patient_acc
    d = d.sort_values("p_diff", ascending=True)
    y = np.arange(len(d))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9, 8))
    def cols(vals):
        return [C_POS if v >= 0 else C_NEG for v in vals]
    ax.barh(y + h / 2, d.h_diff, h, color=cols(d.h_diff), alpha=0.55)
    ax.barh(y - h / 2, d.p_diff, h, color=cols(d.p_diff), alpha=0.95)
    ax.axvline(0, color="#333", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in d.model], fontsize=8)
    ax.set_xlabel("top-2 recall  −  top-1 accuracy")
    ax.set_title("Prediction spread: r@2 minus accuracy\n"
                 "positive = right class usually in top-2;  "
                 "negative = collapsed predictions", fontsize=11)
    ax.legend(handles=[Patch(facecolor="gray", alpha=0.55, label="healthy"),
                       Patch(facecolor="gray", alpha=0.95, label="patient")],
              loc="lower right")
    _save(fig, outdir, "taskrec_r2_minus_acc.png")


# ---------------------------------------------------------------------------
# 5. Macro-F1 ranking (class-balanced)
# ---------------------------------------------------------------------------
def plot_macro_f1(df, outdir):
    d = df.sort_values("patient_macro_f1", ascending=True)
    y = np.arange(len(d))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(y + h / 2, d.healthy_macro_f1, h, xerr=d.healthy_macro_f1_std,
            color=C_HEALTHY, label="healthy",
            error_kw=dict(ecolor="#333", capsize=2, lw=0.8))
    ax.barh(y - h / 2, d.patient_macro_f1, h, xerr=d.patient_macro_f1_std,
            color=C_PATIENT, label="patient",
            error_kw=dict(ecolor="#333", capsize=2, lw=0.8))
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in d.model], fontsize=8)
    ax.set_xlabel("Macro-F1")
    ax.set_xlim(0, max(d.healthy_macro_f1) + 0.06)
    ax.set_title("Task recognition — macro-F1 (class-balanced)\n"
                 "(sorted by patient macro-F1)", fontsize=11)
    ax.legend(loc="lower right")
    _save(fig, outdir, "taskrec_macro_f1.png")


# ---------------------------------------------------------------------------
# 6. Scatter: healthy (x) vs patient (y) with y=x diagonal
#    Distance below the diagonal = transfer loss; shows skill and loss together.
# ---------------------------------------------------------------------------
def plot_scatter_healthy_patient(df, outdir):
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    lo = min(df.patient_acc.min(), df.healthy_acc.min()) - 0.03
    hi = max(df.healthy_acc.max(), df.patient_acc.max()) + 0.05
    # y = x reference (perfect transfer)
    ax.plot([lo, hi], [lo, hi], ls="--", color="#888", lw=1, zorder=1)
    ax.text(hi, hi, " y = x\n (perfect transfer)", fontsize=8, color="#888",
            va="top", ha="right")

    for _, r in df.iterrows():
        scr = is_scratch(r.model)
        color = C_SCR if scr else C_PRE
        ax.errorbar(r.healthy_acc, r.patient_acc,
                    xerr=r.healthy_acc_std, yerr=r.patient_acc_std,
                    fmt="o", ms=7, color=color, ecolor="#bbb",
                    elinewidth=0.8, capsize=2, zorder=3)
        ax.annotate(short(r.model), (r.healthy_acc, r.patient_acc),
                    textcoords="offset points", xytext=(7, -3),
                    fontsize=7.5, color="#333")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Healthy accuracy")
    ax.set_ylabel("Patient accuracy")
    ax.set_title("Healthy vs patient accuracy\n"
                 "(distance below the dashed line = drop on patients)",
                 fontsize=11)
    ax.legend(handles=[
        Patch(facecolor=C_PRE, label="pretrained"),
        Patch(facecolor=C_SCR, label="from scratch"),
    ], loc="upper left")
    _save(fig, outdir, "taskrec_scatter_healthy_patient.png")


# ---------------------------------------------------------------------------
# 7. Retention ratio: patient_acc / healthy_acc
#    Decouples transfer QUALITY from raw skill (a weak-but-flat model is not
#    "robust", it just had nothing to lose).
# ---------------------------------------------------------------------------
def plot_retention_ratio(df, outdir):
    d = df.copy()
    d["retention"] = d.patient_acc / d.healthy_acc
    # propagate std roughly (ratio of independent means)
    d["retention_std"] = d.retention * np.sqrt(
        (d.patient_acc_std / d.patient_acc) ** 2 +
        (d.healthy_acc_std / d.healthy_acc) ** 2)
    d = d.sort_values("retention", ascending=True)
    y = np.arange(len(d))
    # colour by absolute patient skill rank so viewer can see skill vs retention
    ranks = d.patient_acc.rank(pct=True)
    cmap = plt.get_cmap("viridis")
    colors = [cmap(r) for r in ranks]

    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.barh(y, d.retention, xerr=d.retention_std, color=colors,
            error_kw=dict(ecolor="#333", capsize=2, lw=0.8))
    ax.axvline(1.0, color="#333", lw=1, ls=":")
    for yi, r, pa in zip(y, d.retention, d.patient_acc):
        ax.text(r + 0.005, yi, f"{r*100:.0f}%", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in d.model], fontsize=8)
    ax.set_xlabel("Retention  =  patient accuracy / healthy accuracy")
    ax.set_xlim(min(d.retention) - 0.05, 1.05)
    ax.set_title("Accuracy retained on patients\n"
                 "(bar colour = absolute patient skill; dark=low, bright=high)",
                 fontsize=11)
    # colourbar proxy
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(d.patient_acc.min(),
                                                  d.patient_acc.max()))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.04, label="patient accuracy")
    _save(fig, outdir, "taskrec_retention_ratio.png")


# ---------------------------------------------------------------------------
# 8. Pretraining delta on both groups: is pretraining's effect transfer-specific?
# ---------------------------------------------------------------------------
def plot_pretraining_both_groups(df, outdir):
    def get(m, col):
        r = df[df.model == m]
        return (r[col].values[0] if len(r) else np.nan)

    backbones = list(SCRATCH_OF.keys())
    # order by patient delta
    d_h = {b: get(b, "healthy_acc") - get(SCRATCH_OF[b], "healthy_acc")
           for b in backbones}
    d_p = {b: get(b, "patient_acc") - get(SCRATCH_OF[b], "patient_acc")
           for b in backbones}
    backbones.sort(key=lambda b: d_p[b])

    x = np.arange(len(backbones))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - w / 2, [d_h[b] for b in backbones], w, color=C_HEALTHY,
           label="healthy  (pretrained − scratch)")
    ax.bar(x + w / 2, [d_p[b] for b in backbones], w, color=C_PATIENT,
           label="patient  (pretrained − scratch)")
    ax.axhline(0, color="#333", lw=1)
    for xi, b in zip(x, backbones):
        ax.annotate(f"{d_h[b]:+.3f}", (xi - w / 2, d_h[b]),
                    textcoords="offset points",
                    xytext=(0, 3 if d_h[b] >= 0 else -11),
                    ha="center", fontsize=7)
        ax.annotate(f"{d_p[b]:+.3f}", (xi + w / 2, d_p[b]),
                    textcoords="offset points",
                    xytext=(0, 3 if d_p[b] >= 0 else -11),
                    ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([short(b) for b in backbones], rotation=15, ha="right",
                       fontsize=8)
    ax.set_ylabel("Pretraining effect (Δ accuracy)")
    ax.set_title("Is pretraining's effect the same on both groups?\n"
                 "bars above 0 = pretraining helps that group", fontsize=11)
    ax.legend(loc="lower right")
    _save(fig, outdir, "taskrec_pretraining_both_groups.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmarking/results/transfer_results.csv")
    ap.add_argument("--outdir",
                    default="benchmarking/visualization/figures/transfer")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = load(args.csv)
    print(f"Loaded {len(df)} rows from {args.csv}. Writing to {args.outdir}/")
    plot_healthy_vs_patient(df, args.outdir)
    plot_acc_gap(df, args.outdir)
    plot_pretrained_vs_scratch(df, args.outdir)
    plot_r2_minus_acc(df, args.outdir)
    plot_macro_f1(df, args.outdir)
    plot_scatter_healthy_patient(df, args.outdir)          # new
    plot_retention_ratio(df, args.outdir)                  # new
    plot_pretraining_both_groups(df, args.outdir)          # new
    print("Done.")


if __name__ == "__main__":
    main()