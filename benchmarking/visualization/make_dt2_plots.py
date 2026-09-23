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

Figures produced (trimmed from an earlier 8 down to these 5 -- each of the
dropped ones was a different transform/view of data another chart already
shows: a healthy-vs-patient scatter when the bars below already show both
values per model, a retention ratio when the gap chart already shows the
same difference, and a single-group pretraining-effect chart subsumed by
the both-groups version):
    1. taskrec_healthy_vs_patient.png     - acc on each group, per model
    2. taskrec_acc_gap.png                - healthy->patient degradation
    3. taskrec_r2_minus_acc.png           - prediction-collapse diagnostic
    4. taskrec_macro_f1.png               - class-balanced ranking
    5. taskrec_pretraining_both_groups.png- pretraining delta, healthy vs patient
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

# Task recognition is 6-way (task 1-6), so a classifier guessing uniformly at
# random scores ~1/6 on accuracy (and macro-F1, in the balanced case) -- the
# same role CHANCE=0.5 plays in the binary injury_vs_healthy plots.
CHANCE = 1 / 6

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
    ax.axvline(CHANCE, color="gray", ls=":", lw=1)
    ax.text(CHANCE, -0.9, "chance", color="gray", fontsize=7.5,
            ha="center", va="top")
    ax.set_title("Task recognition - healthy vs patient accuracy\n"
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
# 3. r@2 minus acc: prediction-collapse diagnostic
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
# 4. Macro-F1 ranking (class-balanced)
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
    for yi, hv, pv in zip(y, d.healthy_macro_f1, d.patient_macro_f1):
        ax.text(hv + 0.014, yi + h / 2, f"{hv:.3f}", va="center", fontsize=7.5)
        ax.text(pv + 0.014, yi - h / 2, f"{pv:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([short(m) for m in d.model], fontsize=8)
    ax.set_xlabel("Macro-F1")
    ax.set_xlim(0, max(d.healthy_macro_f1) + 0.06)
    ax.axvline(CHANCE, color="gray", ls=":", lw=1)
    ax.text(CHANCE, -0.9, "chance", color="gray", fontsize=7.5,
            ha="center", va="top")
    ax.set_title("Task recognition - macro-F1 (class-balanced)\n"
                 "(sorted by patient macro-F1)", fontsize=11)
    ax.legend(loc="lower right")
    _save(fig, outdir, "taskrec_macro_f1.png")


# ---------------------------------------------------------------------------
# 5. Pretraining delta on both groups: is pretraining's effect transfer-specific?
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
    plot_r2_minus_acc(df, args.outdir)
    plot_macro_f1(df, args.outdir)
    plot_pretraining_both_groups(df, args.outdir)
    print("Done.")


if __name__ == "__main__":
    main()