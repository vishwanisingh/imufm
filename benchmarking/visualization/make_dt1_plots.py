#!/usr/bin/env python3
"""
Visualization scripts for the injury-vs-healthy foundation-model benchmark.

Usage:
    python make_plots.py --csv results.csv --outdir figures

Generates six figures, each targeting one finding from the analysis:
    1. best_model_comparison.png   - headline ranking (subject ROC-AUC ± std)
    2. eval_type_heatmap.png       - model x fine-tuning strategy grid
    3. pretrained_vs_scratch.png   - does self-supervised pretraining help?
    4. fewshot_trajectory.png      - label efficiency (few1 -> full)
    5. window_vs_subject.png       - where the discriminative signal comes from
    6. sensor_placement.png        - head vs left vs right wrist (SSL-Wearables)

All plots use the subject-level metrics (subject_roc_auc etc.) as the primary
axis, since window-level scores hover near chance. Error bars / annotations use
subject_roc_auc_std where available. The subject eval set is small (~60
subjects), so std bars are wide by design -- read them, don't ignore them.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
REGIME_ORDER = ["few1", "few3", "few5", "few10", "full"]
REGIME_LABELS = {"few1": "1-shot", "few3": "3-shot", "few5": "5-shot",
                 "few10": "10-shot", "full": "full"}
EVAL_ORDER = ["linear_probe", "ft_head_only", "ft_last_block", "ft_full"]
EVAL_LABELS = {"linear_probe": "linear probe", "ft_head_only": "head only",
               "ft_last_block": "last block", "ft_full": "full fine-tune"}

# Main pretrained encoders we care about for trajectory / gap plots
MAIN_ENCODERS = ["sslwearables_head", "sslwearables_right", "sslwearables_left",
                 "unimts", "moment", "imagebind", "handcrafted"]

# pretrained -> from-scratch pairs (ft_full comparison)
SCRATCH_PAIRS = [
    ("sslwearables_head", "sslwearables_scratch_head"),
    ("sslwearables_left", "sslwearables_scratch_left"),
    ("sslwearables_right", "sslwearables_scratch_right"),
    ("unimts", "unimts_scratch"),
    ("imagebind", "imagebind_scratch"),
    ("moment", "moment_scratch"),
]

CHANCE = 0.5
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def load(csv_path):
    df = pd.read_csv(csv_path)
    df["regime"] = pd.Categorical(df["regime"], categories=REGIME_ORDER, ordered=True)
    return df


def _save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ----------------------------------------------------------------------------
# 1. Headline ranking: best subject ROC-AUC per model (full data)
# ----------------------------------------------------------------------------
def plot_best_model_comparison(df, outdir):
    full = df[df.regime == "full"].copy()
    best = (full.sort_values("subject_roc_auc", ascending=False)
                .groupby("model", as_index=False).first())
    best = best.sort_values("subject_roc_auc")

    labels = [f"{m}\n({EVAL_LABELS.get(e, e)})"
              for m, e in zip(best.model, best.eval_type)]
    y = np.arange(len(best))
    vals = best.subject_roc_auc.values
    err = best.subject_roc_auc_std.fillna(0).values

    # highlight the winner
    colors = ["#4C72B0"] * len(best)
    colors[-1] = "#C44E52"

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(y, vals, xerr=err, color=colors, alpha=0.9,
            error_kw=dict(ecolor="#333", capsize=3, lw=1))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(CHANCE, color="gray", ls=":", lw=1)
    ax.text(CHANCE, len(best) - 0.3, "chance", color="gray",
            fontsize=8, ha="center", va="bottom")
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Subject-level ROC-AUC (best config, full data)")
    ax.set_title("Best configuration per model - injury vs healthy")
    for yi, v, e in zip(y, vals, err):
        ax.text(v + e + 0.008, yi, f"{v:.3f}", va="center", fontsize=8)
    _save(fig, outdir, "best_model_comparison.png")


# ----------------------------------------------------------------------------
# 2. Model x eval-type heatmap (full regime)
# ----------------------------------------------------------------------------
def plot_eval_type_heatmap(df, outdir):
    full = df[df.regime == "full"]
    piv = full.pivot_table(index="model", columns="eval_type",
                           values="subject_roc_auc")
    piv = piv.reindex(columns=[c for c in EVAL_ORDER if c in piv.columns])
    # order rows by their max score
    piv = piv.loc[piv.max(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(7, 7))
    data = piv.values.astype(float)
    im = ax.imshow(np.ma.masked_invalid(data), cmap="RdYlGn",
                   vmin=0.45, vmax=0.95, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([EVAL_LABELS.get(c, c) for c in piv.columns],
                       rotation=25, ha="right")
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=8, color="black")
    fig.colorbar(im, ax=ax, fraction=0.045, label="subject ROC-AUC")
    ax.set_title("Subject ROC-AUC by model × fine-tuning strategy (full data)")
    _save(fig, outdir, "eval_type_heatmap.png")


# ----------------------------------------------------------------------------
# 3. Pretrained vs from-scratch (ft_full, full data)
# ----------------------------------------------------------------------------
def plot_pretrained_vs_scratch(df, outdir):
    sel = df[(df.eval_type == "ft_full") & (df.regime == "full")]

    def get(model, col):
        r = sel[sel.model == model]
        return (r[col].values[0] if len(r) else np.nan)

    names, pt, sc, pt_e, sc_e = [], [], [], [], []
    for p, s in SCRATCH_PAIRS:
        names.append(p.replace("sslwearables_", "ssl_"))
        pt.append(get(p, "subject_roc_auc"))
        sc.append(get(s, "subject_roc_auc"))
        pt_e.append(get(p, "subject_roc_auc_std"))
        sc_e.append(get(s, "subject_roc_auc_std"))

    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, pt, w, yerr=pt_e, label="pretrained",
           color="#4C72B0", error_kw=dict(capsize=3, lw=1))
    ax.bar(x + w / 2, sc, w, yerr=sc_e, label="from scratch",
           color="#CCB974", error_kw=dict(capsize=3, lw=1))
    for xi, a, b in zip(x, pt, sc):
        ax.annotate(f"+{a - b:.03f}", (xi, max(a, b) + 0.02),
                    ha="center", fontsize=8, color="#333")
    ax.axhline(CHANCE, color="gray", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Subject ROC-AUC")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Effect of pretraining (full fine-tune, full data)")
    ax.legend()
    _save(fig, outdir, "pretrained_vs_scratch.png")


# ----------------------------------------------------------------------------
# 4. Few-shot label efficiency (linear probe)
# ----------------------------------------------------------------------------
def plot_fewshot_trajectory(df, outdir):
    sel = df[(df.eval_type == "linear_probe") & (df.model.isin(MAIN_ENCODERS))]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cmap = plt.get_cmap("tab10")
    for i, m in enumerate(MAIN_ENCODERS):
        s = sel[sel.model == m].sort_values("regime")
        if s.empty:
            continue
        xs = [REGIME_ORDER.index(r) for r in s.regime]
        ax.errorbar(xs, s.subject_roc_auc, yerr=s.subject_roc_auc_std,
                    marker="o", ms=4, lw=1.6, capsize=2,
                    color=cmap(i), label=m)
    ax.axhline(CHANCE, color="gray", ls=":", lw=1)
    ax.set_xticks(range(len(REGIME_ORDER)))
    ax.set_xticklabels([REGIME_LABELS[r] for r in REGIME_ORDER])
    ax.set_ylabel("Subject ROC-AUC")
    ax.set_xlabel("Training labels available")
    ax.set_ylim(0.45, 1.0)
    ax.set_title("Label efficiency (linear probe)")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, outdir, "fewshot_trajectory.png")


# ----------------------------------------------------------------------------
# 5. Window-level vs subject-level (linear probe, full data)
# ----------------------------------------------------------------------------
def plot_window_vs_subject(df, outdir):
    sel = df[(df.eval_type == "linear_probe") & (df.regime == "full") &
             (df.model.isin(MAIN_ENCODERS))].sort_values("subject_roc_auc")
    y = np.arange(len(sel))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hlines(y, sel.window_roc_auc, sel.subject_roc_auc,
              color="#bbb", lw=2, zorder=1)
    ax.scatter(sel.window_roc_auc, y, color="#8172B3", label="window-level",
               zorder=2, s=45)
    ax.scatter(sel.subject_roc_auc, y, color="#C44E52", label="subject-level",
               zorder=2, s=45)
    ax.axvline(CHANCE, color="gray", ls=":", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sel.model, fontsize=8)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("Window vs subject aggregation (linear probe, full data)")
    ax.legend()
    _save(fig, outdir, "window_vs_subject.png")


# ----------------------------------------------------------------------------
# 6. Sensor placement (SSL-Wearables head/left/right)
# ----------------------------------------------------------------------------
def plot_sensor_placement(df, outdir):
    placements = ["sslwearables_head", "sslwearables_left", "sslwearables_right"]
    sel = df[(df.model.isin(placements)) & (df.regime == "full")]
    piv = sel.pivot_table(index="eval_type", columns="model",
                          values="subject_roc_auc")
    piv = piv.reindex(index=[e for e in EVAL_ORDER if e in piv.index])
    piv = piv.reindex(columns=placements)

    x = np.arange(len(piv.index))
    w = 0.26
    colors = {"sslwearables_head": "#C44E52",
              "sslwearables_left": "#4C72B0",
              "sslwearables_right": "#55A868"}
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, m in enumerate(placements):
        ax.bar(x + (k - 1) * w, piv[m], w,
               label=m.replace("sslwearables_", ""), color=colors[m])
    ax.axhline(CHANCE, color="gray", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([EVAL_LABELS.get(e, e) for e in piv.index],
                       rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Subject ROC-AUC")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("SSL-Wearables sensor placement (full data)")
    ax.legend(title="placement")
    _save(fig, outdir, "sensor_placement.png")


# ----------------------------------------------------------------------------
# 7. Consolidated: pretrained vs scratch x (linear probe / full fine-tune)
# ----------------------------------------------------------------------------
def plot_consolidated_comparison(df, outdir):
    """One figure: every backbone, showing pretrained-LP, pretrained-FT and
    scratch-FT side by side. Scratch has no linear probe (random backbone),
    and handcrafted has no scratch/fine-tune variant at all (fixed features,
    nothing to fine-tune) -- missing bars are simply left out rather than
    faked."""
    full = df[df.regime == "full"]
    backbones = ["sslwearables_head", "sslwearables_left", "sslwearables_right",
                 "unimts", "moment", "imagebind", "handcrafted"]
    scratch_of = {
        "sslwearables_head": "sslwearables_scratch_head",
        "sslwearables_left": "sslwearables_scratch_left",
        "sslwearables_right": "sslwearables_scratch_right",
        "unimts": "unimts_scratch",
        "imagebind": "imagebind_scratch",
        "moment": "moment_scratch",
    }
    xlabels = {"sslwearables_head": "ssl_head", "sslwearables_left": "ssl_left",
               "sslwearables_right": "ssl_right", "unimts": "unimts",
               "moment": "moment", "imagebind": "imagebind",
               "handcrafted": "handcrafted"}

    def get(model, eval_type):
        if model is None:
            return (np.nan, 0.0)
        r = full[(full.model == model) & (full.eval_type == eval_type)]
        if r.empty:
            return (np.nan, 0.0)
        return (r.subject_roc_auc.values[0], r.subject_roc_auc_std.values[0])

    # three series
    series = [
        ("pretrained · linear probe", "#4C72B0",
         [get(b, "linear_probe") for b in backbones]),
        ("pretrained · full fine-tune", "#55A868",
         [get(b, "ft_full") for b in backbones]),
        ("from scratch · full fine-tune", "#CCB974",
         [get(scratch_of.get(b), "ft_full") for b in backbones]),
    ]

    x = np.arange(len(backbones))
    w = 0.26
    fig, ax = plt.subplots(figsize=(12, 6))
    for k, (label, color, vals) in enumerate(series):
        heights = [v for v, _ in vals]
        errs = [e for _, e in vals]
        offset = (k - 1) * w
        bars = ax.bar(x + offset, heights, w, yerr=errs, label=label,
                      color=color, error_kw=dict(capsize=2, lw=0.9, ecolor="#444"))
        for xi, h, e in zip(x, heights, errs):
            if not np.isnan(h):
                ax.text(xi + offset, h + e + 0.012, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax.axhline(CHANCE, color="gray", ls=":", lw=1)
    ax.text(len(backbones) - 0.5, CHANCE + 0.005, "chance",
            color="gray", fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([xlabels[b] for b in backbones], rotation=15, ha="right")
    ax.set_ylabel("Subject ROC-AUC")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("All backbones - pretrained vs from scratch, "
                 "linear probe vs full fine-tune (full data)")
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0.0, 0.402,
            "note: scratch has no linear probe (random backbone); "
            "handcrafted is linear-probe only (fixed features, no fine-tune)",
            fontsize=7.5, color="#666", style="italic")
    _save(fig, outdir, "consolidated_comparison.png")


# ----------------------------------------------------------------------------
# 8. All model x config bars, with per-model winner highlighted by text color
# ----------------------------------------------------------------------------
def plot_all_configs_winner_highlight(df, outdir, eval_subset=None,
                                      sort_by="model"):
    """Every model x eval-type combination as its own bar (nothing collapsed).
    For each model, the highest-scoring config ("winner") gets one text color;
    its other configs ("losers") get another.

    eval_subset: optional list of eval_types to include (e.g. ['linear_probe',
    'ft_full']). None = all four.
    sort_by: 'model' groups configs under each model (models ranked by their
    winning score); 'value' sorts every bar globally by subject ROC-AUC.
    """
    full = df[df.regime == "full"].copy()
    if eval_subset is not None:
        full = full[full.eval_type.isin(eval_subset)]

    # per-model winner flag (computed on whatever eval subset remains)
    full["is_winner"] = False
    for m, grp in full.groupby("model"):
        idx = grp["subject_roc_auc"].idxmax()
        full.loc[idx, "is_winner"] = True

    if sort_by == "value":
        # global ascending sort (bottom-up for barh -> highest ends on top)
        full = full.sort_values("subject_roc_auc", ascending=True)
    else:
        # models by winning score (desc), then configs within model
        model_rank = (full[full.is_winner]
                      .set_index("model")["subject_roc_auc"].to_dict())
        full["model_best"] = full["model"].map(model_rank)
        full = full.sort_values(["model_best", "model", "subject_roc_auc"],
                                ascending=[True, True, True])

    labels = [f"{r.model}  ·  {EVAL_LABELS.get(r.eval_type, r.eval_type)}"
              for _, r in full.iterrows()]
    y = np.arange(len(full))
    vals = full.subject_roc_auc.values
    err = full.subject_roc_auc_std.fillna(0).values
    winners = full.is_winner.values

    WIN_TXT = "#1a7f37"     # green   -> winning config for that model
    LOSE_TXT = "#b0b0b0"    # gray    -> losing config
    WIN_BAR = "#4C72B0"
    LOSE_BAR = "#c9d3e0"

    fig, ax = plt.subplots(figsize=(9, max(5, 0.42 * len(full) + 1.5)))
    bar_colors = [WIN_BAR if w else LOSE_BAR for w in winners]
    ax.barh(y, vals, xerr=err, color=bar_colors, alpha=0.95,
            error_kw=dict(ecolor="#888", capsize=2, lw=0.8))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)

    # color the y-tick label text by winner/loser too
    for tick, w in zip(ax.get_yticklabels(), winners):
        tick.set_color(WIN_TXT if w else LOSE_TXT)
        tick.set_fontweight("bold" if w else "normal")

    # value annotations, colored the same way
    for yi, v, e, w in zip(y, vals, err, winners):
        ax.text(v + e + 0.006, yi, f"{v:.3f}", va="center", fontsize=7.5,
                color=WIN_TXT if w else LOSE_TXT,
                fontweight="bold" if w else "normal")

    ax.axvline(CHANCE, color="gray", ls=":", lw=1)
    ax.text(CHANCE, len(full) - 0.2, "chance", color="gray",
            fontsize=8, ha="center", va="bottom")
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Subject-level ROC-AUC (full data)")

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=WIN_BAR, label="winning config (per model)"),
        Patch(facecolor=LOSE_BAR, label="losing config"),
    ], loc="lower right", fontsize=9)

    n = len(full)
    subset_note = ("all eval types" if eval_subset is None
                   else " + ".join(EVAL_LABELS.get(e, e) for e in eval_subset))
    sort_note = "sorted by ROC-AUC" if sort_by == "value" else "grouped by model"
    ax.set_title(f"All {n} model × config results - winner vs loser per model\n"
                 f"({subset_note}, {sort_note})", fontsize=11)
    fig.tight_layout()
    if sort_by == "value":
        name = "all_configs_sorted_lp_ft.png"
    elif eval_subset is None:
        name = "all_configs_winner_highlight.png"
    else:
        name = "all_configs_winner_highlight_lp_ft.png"
    _save(fig, outdir, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmarking/results/results.csv")
    ap.add_argument("--outdir", default="benchmarking/visualization/figures/baseline")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = load(args.csv)
    print(f"Loaded {len(df)} rows from {args.csv}. Writing figures to {args.outdir}/")
    plot_best_model_comparison(df, args.outdir)
    plot_eval_type_heatmap(df, args.outdir)
    plot_pretrained_vs_scratch(df, args.outdir)
    plot_fewshot_trajectory(df, args.outdir)
    plot_window_vs_subject(df, args.outdir)
    plot_sensor_placement(df, args.outdir)
    plot_consolidated_comparison(df, args.outdir)
    plot_all_configs_winner_highlight(df, args.outdir)  # all 4 eval types
    plot_all_configs_winner_highlight(df, args.outdir,
                                      eval_subset=["linear_probe", "ft_full"])
    plot_all_configs_winner_highlight(df, args.outdir,
                                      eval_subset=["linear_probe", "ft_full"],
                                      sort_by="value")
    print("Done.")


if __name__ == "__main__":
    main()