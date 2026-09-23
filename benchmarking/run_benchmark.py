"""End-to-end benchmark runner.
#TODO: Needs update
Pipeline per run:
  load pickles -> derive kinematics -> window (5 s) -> per model:
    extract frozen features -> subject-grouped probe (full-shot + few-shot)
    -> aggregate to subject level -> collect ROC-AUC / macro-F1 / acc.

This covers the FROZEN-FEATURE regimes (full-shot probe, few-shot probe) for
the patient/control target across all 7 task combos. Full fine-tuning (updating
encoder weights) is a heavier, model-specific step left as an extension
(UniMTS ships finetune.py; the others need a small per-model training loop).

Usage:
    python -m benchmarking.run_benchmark \
        --config benchmarking/config.yaml \
        --models sslwearables moment unimts imagebind \
        --device cuda \
        --output benchmarking/results \
        --downstream_tasks injury_vs_healthy task_recognition \
        --wandb \
        --wandb_run my_run_name
s

UniMTS additionally needs --unimts_repo and --unimts_ckpt.
"""
# from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import numpy as np

import yaml

from .data.io import load_records, Record
from .data.derive import derive, assemble
from .data.windows import make_windows
from .eval.probe import run_probe
from .eval.finetune import run_finetune
from .eval.task_recognition import run_transfer_probe


def _load_env_file(path):
    """Load simple KEY=VALUE lines (e.g. WANDB_API_KEY) into os.environ.

    Only fills keys not already set, so a real env var always wins over the
    file. Kept dependency-free (no python-dotenv) so it works unmodified on
    both a local checkout and the HPC conda env once .env.local is rsynced
    over alongside the code (see hpc/sync.sh).
    """
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_wandb = None             # set to wandb module in main() when --wandb is passed
_wb_epoch_rows: list = [] # accumulates per-epoch loss for end-of-run table
_wb_curve_data: dict = {} # key: (model, combo, eval_type, regime) -> subject OOF predictions
_wb_fold_aucs:  dict = {} # key: (model, combo, eval_type, regime) -> {roc_auc:[...], pr_auc:[...]}

_FEW_SHOT_METRICS = (
    "subject_roc_auc", "subject_roc_auc_std", "subject_pr_auc", "subject_pr_auc_std",
    "subject_macro_f1", "subject_ece",
    "subject_sensitivity", "subject_specificity", "subject_balanced_acc",
    "subject_opt_threshold",
    "window_roc_auc", "window_pr_auc", "window_macro_f1",
)


def _family_and_series(model: str):
    """'imagebind_scratch' -> ('imagebind', 'scratch'); 'imagebind' -> ('imagebind', 'pretrained')."""
    if "_scratch" in model:
        return model.replace("_scratch", ""), "scratch"
    return model, "pretrained"


def build_few_shot_chart(family: str, dt: str, eval_type: str, metric: str, cell: dict):
    """Line for the pretrained model's points, dot for the scratch model's
    single point, on shared axes. Built with matplotlib (not native W&B
    line charts) because wandb.plot.line_series was empirically confirmed
    to render nothing for a single-point series. Shared with
    rebuild_few_shot_charts.py, which applies the same fix retroactively
    to historical runs.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    pre, scr = cell["pretrained"], cell["scratch"]
    if pre:
        xs = sorted(pre)
        ax.plot(xs, [pre[k] for k in xs], marker="o", linestyle="-",
                color="#4C72B0", label=family)
    if scr:
        xs = sorted(scr)
        ax.plot(xs, [scr[k] for k in xs],
                marker="o", linestyle="-" if len(xs) >= 2 else "",
                markersize=10 if len(xs) == 1 else 6,
                color="#DD8452", label=f"{family}_scratch")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 5, 10, 40])
    ax.set_xticklabels(["1", "3", "5", "10", "full"])
    ax.set_xlabel("N labelled subjects per class")
    ax.set_ylabel(metric)
    ax.set_title(f"{family} | {dt} | {eval_type}\n{metric}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig

CHANNEL_GROUPS = ["accel", "angvel"]   # canonical 18-ch kinematics fed to models #TODO: for our 2 models 
#TODO:       ['accel']                       -> ssl-wearables style (1 sensor downstream)
    #   ['accel', 'angvel']             -> UniMTS / ImageBind 6-DoF IMU surrogate
    #   ['pos', 'rot']                  -> raw pose for models you train yourself
    #   ['vel','accel','jerk','angvel','angacc'] -> rich kinematics for the baby FM

# ----------------------------------------------------------------- pipeline

def prepare_derived_records(cfg) -> list[Record]:
    """Load raw pose, derive kinematics per subject (before windowing)."""
    records = load_records(cfg)
    rate = cfg["signal"]["native_rate_hz"]
    n_sensors = cfg["signal"].get("n_sensors", 3)
    out = []
    for r in records:
        d = derive(r.signals, rate, n_sensors)
        sig = assemble(d, CHANNEL_GROUPS)
        out.append(Record(r.subject, r.group, r.group_name, r.task, r.time, sig))
    print(f"[prep] derived kinematics for {len(out)} records "
          f"({sig.shape[1]} channels)")
    return out


def combos_from_cfg(cfg) -> list[str]:
    # return ["all"] + [f"task{t}" for t in cfg["data"]["tasks"]]
    return ["all"] #TODO: later on include all


def subset(records, combo):
    if combo == "all":
        return records
    t = int(combo.replace("task", ""))
    return [r for r in records if r.task == t]


def _flatten(res) -> dict:
    out = {"n_eval": res["n_eval"]}
    for level in ("window", "subject"):
        if level in res:
            for k, v in res[level].items():
                out[f"{level}_{k}"] = round(float(v), 4)
    fold_aucs = res.get("fold_subject_roc_aucs", [])
    if len(fold_aucs) >= 2:
        out["subject_roc_auc_std"] = round(float(np.std(fold_aucs, ddof=1)), 4)
    fold_pr_aucs = res.get("fold_subject_pr_aucs", [])
    if len(fold_pr_aucs) >= 2:
        out["subject_pr_auc_std"] = round(float(np.std(fold_pr_aucs, ddof=1)), 4)
    return out


def _merge_seed_results(results: list) -> dict:
    """Average run_probe results across N seeds; seed spread becomes the std."""
    merged = {"n_eval": results[0]["n_eval"]}
    for level in ("window", "subject"):
        by_metric: dict = {}
        for r in results:
            if level in r:
                for metric, v in r[level].items():
                    by_metric.setdefault(metric, []).append(v)
        if by_metric:
            merged[level] = {m: float(np.mean(vs)) for m, vs in by_metric.items()}
    aucs = [r["subject"]["roc_auc"] for r in results
            if "subject" in r and "roc_auc" in r.get("subject", {})]
    merged["fold_subject_roc_aucs"] = aucs
    pr_aucs = [r["subject"]["pr_auc"] for r in results
               if "subject" in r and "pr_auc" in r.get("subject", {})]
    merged["fold_subject_pr_aucs"] = pr_aucs
    return merged


def _log_embedding_plot(feats, y, subject, task=None,
                        model_name="", combo="all", tag="frozen",
                        seeds=(42, 123)):
    """UMAP (or t-SNE fallback) of embeddings, logged to W&B.

    tag="frozen"   -> frozen encoder, called once per model/combo
    tag="finetuned" -> encoder updated by fine-tuning, called after run_finetune

    Grid: one row per seed in `seeds` (subsample + projection reseeded each
    row, as a quick check that panel structure isn't a sampling artifact),
    three columns per row: colored by group (patient/control), by subject,
    by task. Subsample to 2000 windows for speed when the window count is
    large.
    """
    if _wandb is None or _wandb.run is None:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler

    feats_all    = np.asarray(feats)
    y_all        = np.asarray(y)
    subject_all  = np.asarray(subject)
    task_all     = np.asarray(task) if task is not None else None

    n_panels = 3 if task_all is not None else 2
    fig, axes = plt.subplots(len(seeds), n_panels,
                             figsize=(5 * n_panels, 5 * len(seeds)),
                             squeeze=False)

    method = None
    for row, seed in enumerate(seeds):
        feats_s, y_s, subject_s, task_s = feats_all, y_all, subject_all, task_all
        N = len(feats_all)
        if N > 2000:
            rng = np.random.default_rng(seed)
            idx = rng.choice(N, 2000, replace=False)
            feats_s, y_s, subject_s = feats_all[idx], y_all[idx], subject_all[idx]
            if task_all is not None:
                task_s = task_all[idx]

        feats_std = StandardScaler().fit_transform(feats_s)

        try:
            import umap as umap_lib
            coords = umap_lib.UMAP(n_components=2, random_state=seed).fit_transform(feats_std)
            method = "UMAP"
        except ImportError:
            from sklearn.manifold import TSNE
            perp = min(30, len(feats_std) - 1)
            coords = TSNE(n_components=2, random_state=seed, perplexity=perp).fit_transform(feats_std)
            method = "t-SNE"

        row_axes = axes[row]

        # panel 1: group label (patient / control)
        cmap_g = plt.colormaps.get_cmap("Set1").resampled(len(np.unique(y_s)))
        for cls in np.unique(y_s):
            m = y_s == cls
            row_axes[0].scatter(coords[m, 0], coords[m, 1],
                                c=[cmap_g(int(cls))], s=8, alpha=0.6,
                                label=f"class {int(cls)}")
        row_axes[0].set_title(f"seed={seed} | by group (patient/control)")
        row_axes[0].legend(markerscale=3, fontsize=8)

        # panel 2: subject identity: reveals subject-level clustering
        subj_ids = np.unique(subject_s)
        cmap_s   = plt.colormaps.get_cmap("tab20").resampled(len(subj_ids))
        for si, s in enumerate(subj_ids):
            m = subject_s == s
            row_axes[1].scatter(coords[m, 0], coords[m, 1],
                                c=[cmap_s(si)], s=8, alpha=0.5)
        row_axes[1].set_title(f"seed={seed} | by subject (each colour = 1 person)")

        # panel 3: task label
        if task_s is not None:
            cmap_t = plt.colormaps.get_cmap("Set2").resampled(len(np.unique(task_s)))
            for t in np.unique(task_s):
                m = task_s == t
                row_axes[2].scatter(coords[m, 0], coords[m, 1],
                                    c=[cmap_t(int(t))], s=8, alpha=0.6,
                                    label=f"task {int(t)}")
            row_axes[2].set_title(f"seed={seed} | by task")
            row_axes[2].legend(markerscale=3, fontsize=8)

        for ax in row_axes:
            ax.set_xlabel(f"{method}-1"); ax.set_ylabel(f"{method}-2")

    fig.suptitle(f"{model_name} | {combo} | {tag} embeddings ({method})", fontsize=10)
    fig.tight_layout()

    key = f"embeddings/{model_name}/{combo}/{tag}"
    _wandb.log({key: _wandb.Image(fig)})
    plt.close(fig)


def _log_cluster_diagnostics(feats, y, subject, task=None,
                             model_name="", combo="all", tag="frozen",
                             n_components=10, n_neighbors=30, min_dist=0.0,
                             min_cluster_size=15, seed=42):
    """HDBSCAN clustering on a UMAP projection, to sanity-check whether frozen
    (or fine-tuned) embeddings separate into natural clusters independent of
    the supervised probe. Quantitative diagnostic, not a visualization.

    Unlike _log_embedding_plot (2D, min_dist tuned for readable scatter plots),
    this projects to n_components dims with min_dist=0.0 and a higher
    n_neighbors - settings favor tight, well-separated clusters for HDBSCAN
    over visual aesthetics (see UMAP clustering best practices).
    """
    if _wandb is None or _wandb.run is None:
        return

    try:
        import umap as umap_lib
    except ImportError:
        return  # this diagnostic is UMAP-specific; skip if unavailable

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    feats    = np.asarray(feats)
    y        = np.asarray(y)
    subject  = np.asarray(subject)
    task_arr = np.asarray(task) if task is not None else None

    N = len(feats)
    if N > 2000:
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, 2000, replace=False)
        feats, y, subject = feats[idx], y[idx], subject[idx]
        if task_arr is not None:
            task_arr = task_arr[idx]

    feats_std = StandardScaler().fit_transform(feats)
    n_comp = min(n_components, feats_std.shape[1], len(feats_std) - 1)
    coords = umap_lib.UMAP(n_components=n_comp, n_neighbors=n_neighbors,
                           min_dist=min_dist, random_state=seed).fit_transform(feats_std)

    labels = HDBSCAN(min_cluster_size=min_cluster_size, copy=False).fit_predict(coords)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_frac = float(np.mean(labels == -1))

    # Agreement against all three panels shown in _log_embedding_plot: does the
    # unsupervised clustering line up with group, subject identity, or task?
    # ari/nmi of 1 = good clustering, 0 = no agreement.
    scores: dict[str, tuple[float, float]] = {}
    for suffix, labels_true in (("group", y), ("subject", subject), ("task", task_arr)):
        if labels_true is None or len(np.unique(labels_true)) < 2:
            continue
        ari = round(adjusted_rand_score(labels_true, labels), 4)
        nmi = round(normalized_mutual_info_score(labels_true, labels), 4)
        scores[suffix] = (ari, nmi)

    print(f"  [cluster-diag] {model_name}/{combo}/{tag}: {n_clusters} clusters, "
          f"{noise_frac:.1%} noise, "
          f"ARI(group)={scores.get('group', ('n/a',))[0]}  "
          f"ARI(subject)={scores.get('subject', ('n/a',))[0]}  "
          f"ARI(task)={scores.get('task', ('n/a',))[0]}")

    if not scores:
        return

    fig = build_cluster_chart(scores, n_clusters, noise_frac, model_name, combo, tag)
    key = f"clustering/{model_name}/{combo}/{tag}"
    _wandb.log({key: _wandb.Image(fig)})
    import matplotlib.pyplot as plt
    plt.close(fig)


def build_cluster_chart(scores: dict, n_clusters: int, noise_frac: float,
                        model_name: str, combo: str, tag: str):
    """Grouped ARI/NMI bar chart for one (model, combo, tag).

    scores: {"group"/"subject"/"task": (ari, nmi)}. Shared by the live
    diagnostic path and rebuild_cluster_charts.py, which reconstructs this
    exact chart from scalars already logged in past W&B runs -- one bar
    chart per call instead of 6-7 single-point scalar line charts (each
    metric here is only ever logged once, so a W&B line chart just renders
    a single dot for it).
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels_x = list(scores.keys())
    ari_vals = [scores[k][0] for k in labels_x]
    nmi_vals = [scores[k][1] for k in labels_x]
    x = np.arange(len(labels_x))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(4, len(labels_x) * 1.8), 4))
    ax.bar(x - width / 2, ari_vals, width, label="ARI", color="#4C72B0")
    ax.bar(x + width / 2, nmi_vals, width, label="NMI", color="#DD8452")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.set_ylabel("Agreement with unsupervised clusters")
    ax.set_title(f"{model_name} | {combo} | {tag}\n"
                 f"{n_clusters} clusters, {noise_frac:.1%} noise")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


_SUMMARY_COLS = [
    "model", "downstream_task", "eval_type", "regime",
    "subject_roc_auc", "subject_roc_auc_std",
    "subject_pr_auc",  "subject_pr_auc_std",
    "subject_macro_f1", "subject_ece",
    "subject_sensitivity", "subject_specificity", "subject_balanced_acc",
    "n_eval",
]


def _log_live_summary_table(rows: list):
    """Log an accumulating results table after each model completes.

    Logged as 'live_results' so W&B renders it as a filterable/sortable table
    in the run page. Users can pivot it into a bar chart directly in the UI.
    """
    if _wandb is None or _wandb.run is None:
        return
    data = [[r.get(c) for c in _SUMMARY_COLS] for r in rows
            if r.get("eval_type") in ("linear_probe",
                                      "ft_full", "ft_head_only", "ft_last_block")]
    if data:
        _wandb.log({"live_results": _wandb.Table(columns=_SUMMARY_COLS, data=data)})


def _make_epoch_log_fn(model: str, combo: str, regime: str, eval_type: str = "ft_full"):
    """Return a (fold_i, epoch, metrics_dict) callback that logs training curves live."""
    def _fn(fold_i: int, epoch: int, metrics: dict):
        row = {"model": model, "combo": combo, "regime": regime,
               "eval_type": eval_type, "fold": fold_i, "epoch": epoch}
        row.update(metrics)
        _wb_epoch_rows.append(row)
        if _wandb is None or _wandb.run is None:
            return
        # Namespaced under "livewatch" so these per-epoch streams (useful only
        # while watching an online run train) stay visually separate in the
        # W&B UI from the post-run summary charts (epoch_curves, results_table,
        # etc.), which are built from the same _wb_epoch_rows data but meant
        # to be read after the run finishes.
        prefix = f"livewatch/{eval_type}/{model}/{combo}/{regime}/fold{fold_i}"
        log_dict = {}
        if "train_loss" in metrics:
            log_dict[f"{prefix}/train_loss"] = metrics["train_loss"]
        if "val_loss" in metrics:
            log_dict[f"{prefix}/val_loss"] = metrics["val_loss"]
        if "val_auc" in metrics:
            log_dict[f"{prefix}/val_auc"] = metrics["val_auc"]
        if log_dict:
            _wandb.log(log_dict)
    return _fn


# Fixed, comprehensive column schema for results.csv. Must NOT be derived
# from whichever row happens to arrive first: classification_metrics()
# returns different keys for binary vs. multi-class downstream tasks (e.g.
# task_recognition's "r_at_2" doesn't exist for injury_vs_healthy), and a
# schema inferred from one row silently drops any key another row shape
# needs via DictWriter's extrasaction="ignore" -- that previously discarded
# window_r_at_2/subject_r_at_2 for every task_recognition row without error.
_RESULTS_FRONT = ["model", "combo", "downstream_task", "eval_type", "regime", "n_eval"]
_RESULTS_METRIC_COLUMNS = [
    "window_acc", "window_macro_f1", "window_roc_auc", "window_pr_auc", "window_r_at_2",
    "subject_acc", "subject_macro_f1", "subject_roc_auc", "subject_pr_auc", "subject_r_at_2",
    "subject_sensitivity", "subject_specificity", "subject_balanced_acc",
    "subject_opt_threshold", "subject_ece",
    "subject_roc_auc_std", "subject_pr_auc_std",
]
_RESULTS_FIELDNAMES = _RESULTS_FRONT + _RESULTS_METRIC_COLUMNS


def _claim_header(fh, fieldnames) -> bool:
    """Atomically decide whether THIS process must write the header, and
    write it immediately while still holding an exclusive lock.

    Without this, two processes racing to open a brand-new results.csv can
    both see size==0, both decide write_header=True, and both write a
    header line -- producing a duplicated header mid-file that a later
    csv.DictReader pass misreads as a data row (every field's value equal
    to its own column name). The lock serializes that check-and-write so
    only one process ever writes the header, no matter how close the race.
    """
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    try:
        wrote = os.fstat(fh.fileno()).st_size == 0
        if wrote:
            fh.write(",".join(fieldnames) + "\r\n")
            fh.flush()
        return wrote
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _open_sink(output_dir: str):
    """Open (or append to) the results CSV. Returns (sink, close, path, done).

    sink(row) writes one row and flushes immediately so partial runs are
    recoverable if the process is killed mid-benchmark.
    done is a set of (model, combo, eval_type, regime, downstream_task) tuples
    already in the file.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "results.csv")

    fh = open(path, "a", newline="")
    wrote_header = _claim_header(fh, _RESULTS_FIELDNAMES)

    done: set = set()
    if not wrote_header:
        with open(path, newline="") as _f:
            for r in csv.DictReader(_f):
                dt = r.get("downstream_task") or "injury_vs_healthy"
                done.add((r.get("model"), r.get("combo"), r.get("eval_type"), r.get("regime"), dt))
        print(f"[sink] found {len(done)} existing result(s), will skip duplicates")

    # Fixed schema, independent of which row/process/job gets here first --
    # keeps every job's appends aligned with the file's actual on-disk
    # header regardless of write order. Header itself already handled above.
    _writer = csv.DictWriter(fh, fieldnames=_RESULTS_FIELDNAMES, extrasaction="ignore")

    def sink(row: dict):
        # Concurrent SLURM jobs on different nodes each hold their own append
        # file handle to this same shared-filesystem path; O_APPEND is not
        # reliably atomic across NFS/network-FS clients the way it is on a
        # local disk, so without the lock two simultaneous writes can land at
        # the same offset and corrupt each other (this is what produced the
        # null-byte gaps found in results.csv).
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            _writer.writerow(row)
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def close():
        fh.close()

    return sink, close, path, done


_TRANSFER_FRONT = ["model", "combo", "downstream_task",
                   "train_n_subjects", "n_seeds_run",
                   "healthy_n_subjects", "patient_n_subjects"]
_TRANSFER_METRIC_COLUMNS = [
    "healthy_acc", "healthy_acc_std", "healthy_macro_f1", "healthy_macro_f1_std",
    "healthy_r_at_2", "healthy_r_at_2_std",
    "patient_acc", "patient_acc_std", "patient_macro_f1", "patient_macro_f1_std",
    "patient_r_at_2", "patient_r_at_2_std",
    "acc_gap", "acc_gap_std",
]
_TRANSFER_FIELDNAMES = _TRANSFER_FRONT + _TRANSFER_METRIC_COLUMNS


def _open_transfer_sink(output_dir: str):
    """Open (or append to) the transfer-probe results CSV.

    Written to transfer_results.csv (separate from results.csv) because the
    column schema - healthy_acc, patient_acc, acc_gap, … - differs from the
    standard probe rows and mixing them would leave most cells empty.

    Dedup key: (model, combo, downstream_task).
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "transfer_results.csv")

    fh = open(path, "a", newline="")
    wrote_header = _claim_header(fh, _TRANSFER_FIELDNAMES)

    done: set = set()
    if not wrote_header:
        with open(path, newline="") as _f:
            for r in csv.DictReader(_f):
                done.add((r.get("model"), r.get("combo"), r.get("downstream_task")))
        print(f"[transfer_sink] found {len(done)} existing result(s), will skip duplicates")

    # Fixed schema (see _RESULTS_FIELDNAMES) so column alignment doesn't
    # depend on which row happens to arrive first. Header already handled above.
    _writer = csv.DictWriter(fh, fieldnames=_TRANSFER_FIELDNAMES, extrasaction="ignore")

    def sink(row: dict):
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            _writer.writerow(row)
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def close():
        fh.close()

    return sink, close, path, done


def _load_oof_store(path: str) -> None:
    """Merge previously-persisted subject OOF predictions into _wb_curve_data.

    _wb_curve_data (which feeds roc_pr_curves/subject_score_dist/
    per_subject_scores/calibration charts) is otherwise pure in-memory:
    dedup means run_probe/run_finetune never re-executes for an
    already-done combo, so without this, those charts would only ever
    reflect whichever models THIS process happened to freshly compute --
    not the full accumulated history the way results.csv (re-read from
    disk every run) does. Safe to call even if the file doesn't exist yet.
    """
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (rec["model"], rec["combo"], rec["eval_type"],
                   rec["regime"], rec["downstream_task"])
            _wb_curve_data[key] = {"y_true": rec["y_true"], "y_prob": rec["y_prob"]}


def _persist_oof(path: str, key: tuple, oof: dict) -> None:
    """Append one subject-OOF record so future job runs can reload it."""
    model, combo, eval_type, regime, downstream_task = key
    rec = {"model": model, "combo": combo, "eval_type": eval_type,
           "regime": regime, "downstream_task": downstream_task,
           "y_true": oof["y_true"], "y_prob": oof["y_prob"]}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _load_fold_aucs_store(path: str) -> None:
    """Merge previously-persisted per-fold AUC lists into _wb_fold_aucs.

    Same in-memory-only problem as _wb_curve_data: dedup skips
    already-done combos, so without this, fold_auc_dist would only ever
    show whichever models THIS process happened to freshly compute.
    """
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (rec["model"], rec["combo"], rec["eval_type"],
                   rec["regime"], rec["downstream_task"])
            _wb_fold_aucs[key] = {"roc_auc": rec["roc_auc"], "pr_auc": rec["pr_auc"]}


def _persist_fold_aucs(path: str, key: tuple, val: dict) -> None:
    """Append one per-fold-AUC record so future job runs can reload it."""
    model, combo, eval_type, regime, downstream_task = key
    rec = {"model": model, "combo": combo, "eval_type": eval_type,
           "regime": regime, "downstream_task": downstream_task,
           "roc_auc": val.get("roc_auc", []), "pr_auc": val.get("pr_auc", [])}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _emit(row: dict, rows: list, sink, done: set):
    """Append to in-memory list, log to W&B, and flush to CSV immediately.

    Per-regime few-shot curve images (formerly _log_row) were dropped: the
    live_results table already carries this data raw and pivotable, and
    re-rendering + re-uploading a full image after every single regime
    completion (13 metrics x every model x every eval_type) was pure
    redundant clutter for anyone not actively watching the run live.
    """
    rows.append(row)
    sink(row)
    done.add((row.get("model"), row.get("combo"), row.get("eval_type"), row.get("regime"),
              row.get("downstream_task", "injury_vs_healthy")))


def evaluate_model(name, adapter, records, cfg, sink=None, done: set | None = None,
                   downstream_tasks: tuple = ("injury_vs_healthy",),
                   eval_types: tuple = ("linear_probe", "ft_full", "ft_head_only", "ft_last_block"),
                   transfer_sink=None, transfer_done: set | None = None,
                   oof_path: str | None = None,
                   fold_aucs_path: str | None = None,
                   ft_ckpt_dir: str | None = None) -> list[dict]:
    print(f"\n=== {name} ===")
    _sink = sink or (lambda r: None)
    _done = done if done is not None else set()
    _transfer_done = transfer_done if transfer_done is not None else set()
    adapter.load()
    n_folds = cfg["split"]["n_folds"]
    seed = cfg["split"]["seed"]
    ft_cfg = cfg.get("finetune", {})
    few_shot_ks = cfg.get("few_shot_subjects", [None, 1, 3, 5, 10])
    ft_epochs = ft_cfg.get("n_epochs", 20)
    ft_lr = ft_cfg.get("lr", 1e-4)
    ft_bs = ft_cfg.get("batch_size", 32)
    ft_full_bs = ft_cfg.get("full_batch_size", ft_bs)
    ft_patience = ft_cfg.get("patience", 5)
    n_few_seeds = cfg.get("few_shot_n_seeds", 5)
    rows = []

    for combo in combos_from_cfg(cfg):
        recs = subset(records, combo)
        if not recs:
            continue
        ws = make_windows(recs, cfg)
        feats = None  # lazy; shared across downstream tasks since ws.X is the same
        _frozen_emb_logged = False   # log frozen UMAP once per combo

        for downstream_task in downstream_tasks:
            # task_recognition: y = task labels (1-6), few-shot trains on healthy controls only, test on 1) healthy, test on 2) patients
            # injury_vs_healthy: y = group labels (0/1), standard per-class few-shot
            # TODO: transfer probe
            if downstream_task == "task_recognition":
                y_labels = ws.task
                group_arr = ws.y
                few_shot_fr_group = 0        # train on healthy controls only
                subject_level = False          # each subject does all tasks; window-level eval

                # --- transfer probe (Phase 2): train on healthy, eval on healthy + patients ---
                tr_key = (name, combo, downstream_task)
                if transfer_sink is not None and tr_key not in _transfer_done:
                    if feats is None:
                        feats = adapter.extract_features(ws.X)
                    tr_res = run_transfer_probe(
                        feats, ws.task, ws.y, ws.subject,
                        train_frac=0.5, seed=seed, n_seeds=n_few_seeds,
                    )
                    if tr_res:
                        tr_row = {"model": name, "combo": combo,
                                  "downstream_task": downstream_task, **tr_res}
                        transfer_sink(tr_row)
                        _transfer_done.add(tr_key)
                        _fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
                        print(f"  [transfer] {combo:7s} "
                              f"healthy_acc={_fmt(tr_res.get('healthy_acc', 'n/a'))}  "
                              f"patient_acc={_fmt(tr_res.get('patient_acc', 'n/a'))}  "
                              f"gap={_fmt(tr_res.get('acc_gap', 'n/a'))}  "
                              f"±{_fmt(tr_res.get('acc_gap_std', 'n/a'))}")
                # task_recognition only ever reports through the transfer
                # probe (transfer_results.csv) -- the standard linear_probe/
                # fine-tune sweep below answers a different question ("can
                # this representation recognize tasks at all") and doesn't
                # belong in results.csv alongside injury_vs_healthy rows.
                continue
            else:
                y_labels = ws.y
                group_arr = None
                few_shot_fr_group = None
                subject_level = True

            # --- linear probe (frozen features) ---
            if "linear_probe" in eval_types:
                # Skip scratch models as they have random features
                if adapter.is_scratch:
                    print(f"  [{downstream_task}] {combo:7s} [probe] skipped (scratch model)")
                for k in ([] if adapter.is_scratch else few_shot_ks):
                    regime = "full" if k is None else f"few{k}"
                    if (name, combo, "linear_probe", regime, downstream_task) in _done:
                        print(f"  [{downstream_task}] {combo:7s} [probe] {regime:<7s} skipped (already in results)")
                        continue
                    if feats is None:
                        feats = adapter.extract_features(ws.X)
                        # Logging the embedding plot once per model (skipped
                        # for adapters like handcrafted with no learned
                        # representation -- plotting fixed stats as an
                        # "embedding" would be misleading).
                        if not _frozen_emb_logged and adapter.plot_embeddings:
                            _log_embedding_plot(feats, ws.y, ws.subject,
                                                task=ws.task, model_name=name,
                                                combo=combo, tag="frozen")
                            _log_cluster_diagnostics(feats, ws.y, ws.subject,
                                                     task=ws.task, model_name=name,
                                                     combo=combo, tag="frozen")
                        _frozen_emb_logged = True
                    if k is None:
                        few = run_probe(feats, y_labels, ws.subject, n_folds, seed,
                                        few_shot_subjects=None, subject_level=subject_level)
                        if few.get("subject_oof"):
                            oof_key = (name, combo, "linear_probe", regime, downstream_task)
                            _wb_curve_data[oof_key] = few["subject_oof"]
                            if oof_path:
                                _persist_oof(oof_path, oof_key, few["subject_oof"])
                    else:
                        seed_runs = [
                            run_probe(feats, y_labels, ws.subject, n_folds, seed + s,
                                      few_shot_subjects=k, subject_level=subject_level,
                                      group=group_arr, few_shot_fr_group=few_shot_fr_group)
                            for s in range(n_few_seeds)
                        ]
                        few = _merge_seed_results(seed_runs)
                        if seed_runs[0].get("subject_oof"):
                            oof_key = (name, combo, "linear_probe", regime, downstream_task)
                            _wb_curve_data[oof_key] = seed_runs[0]["subject_oof"]
                            if oof_path:
                                _persist_oof(oof_path, oof_key, seed_runs[0]["subject_oof"])
                    if few.get("fold_subject_roc_aucs"):
                        auc_key = (name, combo, "linear_probe", regime, downstream_task)
                        auc_val = {
                            "roc_auc": few["fold_subject_roc_aucs"],
                            "pr_auc":  few.get("fold_subject_pr_aucs", []),
                        }
                        _wb_fold_aucs[auc_key] = auc_val
                        if fold_aucs_path:
                            _persist_fold_aucs(fold_aucs_path, auc_key, auc_val)
                    row = {"model": name, "combo": combo, "downstream_task": downstream_task,
                           "eval_type": "linear_probe", "regime": regime, **_flatten(few)}
                    _emit(row, rows, _sink, _done)
                    subj_auc = few.get("subject", {}).get("roc_auc")
                    auc_str = f"{subj_auc:.3f}" if subj_auc is not None else "n/a"
                    print(f"  [{downstream_task}] {combo:7s} [probe] {regime:<7s} "
                          f"subj_auc={auc_str}  ±{row.get('subject_roc_auc_std', 0):.3f}")

            # --- fine-tune variants (ft_full / ft_head_only / ft_last_block) ---
            _FT_MODES = {
                "ft_full":      "full",
                "ft_head_only": "head",
                "ft_last_block": "last",
            }
            ft_variants = [et for et in eval_types if et in _FT_MODES]
            if ft_variants and adapter.supports_finetune:
                ran_ft = False
                ft_ks = [None] if adapter.is_scratch else few_shot_ks
                for ft_variant in ft_variants:
                    ft_mode = _FT_MODES[ft_variant]
                    for k in ft_ks:
                        regime = "full" if k is None else f"few{k}"
                        if (name, combo, ft_variant, regime, downstream_task) in _done:
                            print(f"  [{downstream_task}] {combo:7s} [{ft_variant}] "
                                  f"{regime:<7s} skipped (already in results)")
                            continue
                        epoch_cb = _make_epoch_log_fn(name, combo, regime,
                                                      eval_type=ft_variant)
                        want_oof_feats = (k is None)
                        ckpt_path = (
                            os.path.join(ft_ckpt_dir,
                                        f"{name}__{combo}__{ft_variant}__{regime}__{downstream_task}.npz")
                            if ft_ckpt_dir else None
                        )
                        ft_few = run_finetune(adapter, ws.X, y_labels, ws.subject, n_folds, seed,
                                              few_shot_subjects=k, subject_level=subject_level,
                                              n_epochs=ft_epochs, lr=ft_lr,
                                              batch_size=(ft_full_bs if ft_variant == "ft_full" else ft_bs),
                                              epoch_log_fn=epoch_cb,
                                              group=group_arr, few_shot_fr_group=few_shot_fr_group,
                                              return_oof_feats=want_oof_feats,
                                              finetune_mode=ft_mode,
                                              ckpt_path=ckpt_path, patience=ft_patience)
                        if ckpt_path and os.path.exists(ckpt_path):
                            os.remove(ckpt_path)  # run finished; checkpoint no longer needed
                        if ft_few.get("subject_oof"):
                            oof_key = (name, combo, ft_variant, regime, downstream_task)
                            _wb_curve_data[oof_key] = ft_few["subject_oof"]
                            if oof_path:
                                _persist_oof(oof_path, oof_key, ft_few["subject_oof"])
                        if ft_few.get("fold_subject_roc_aucs"):
                            auc_key = (name, combo, ft_variant, regime, downstream_task)
                            auc_val = {
                                "roc_auc": ft_few["fold_subject_roc_aucs"],
                                "pr_auc":  ft_few.get("fold_subject_pr_aucs", []),
                            }
                            _wb_fold_aucs[auc_key] = auc_val
                            if fold_aucs_path:
                                _persist_fold_aucs(fold_aucs_path, auc_key, auc_val)
                        row = {"model": name, "combo": combo, "downstream_task": downstream_task,
                               "eval_type": ft_variant, "regime": regime, **_flatten(ft_few)}
                        _emit(row, rows, _sink, _done)
                        ft_subj_auc = ft_few.get("subject", {}).get("roc_auc")
                        ft_auc_str = f"{ft_subj_auc:.3f}" if ft_subj_auc is not None else "n/a"
                        print(f"  [{downstream_task}] {combo:7s} [{ft_variant}] {regime:<7s} "
                              f"subj_auc={ft_auc_str}  ±{row.get('subject_roc_auc_std', 0):.3f}")
                        if want_oof_feats and ft_few.get("oof_feats") is not None:
                            d = ft_few["oof_done"]
                            _log_embedding_plot(
                                ft_few["oof_feats"][d], ws.y[d], ws.subject[d],
                                task=ws.task[d] if ws.task is not None else None,
                                model_name=name, combo=combo,
                                tag=f"finetuned_{ft_variant}_{regime}",
                            )
                            _log_cluster_diagnostics(
                                ft_few["oof_feats"][d], ws.y[d], ws.subject[d],
                                task=ws.task[d] if ws.task is not None else None,
                                model_name=name, combo=combo,
                                tag=f"finetuned_{ft_variant}_{regime}",
                            )
                        ran_ft = True
                if ran_ft:
                    adapter.reset()  # restore pretrained weights before next downstream_task
                    feats = None     # re-extract frozen feats after reset

    return rows


# ----------------------------------------------------------------- adapters

def build_adapters(cfg, models, args):
    rate = cfg["signal"]["native_rate_hz"]
    reg = {}
    for key in models:
        pretrained = not key.endswith("_scratch")
        base = key[: -len("_scratch")] if not pretrained else key

        if base == "unimts":
            from .models.unimts_adapter import UniMTSAdapter
            reg[key] = UniMTSAdapter(rate, repo_dir=args.unimts_repo,
                                     checkpoint=args.unimts_ckpt, device=args.device,
                                     pretrained=pretrained)
        elif base == "sslwearables":
            from .models.ssl_wearables_adapter import SSLWearablesAdapter
            for tracker in ("head", "left", "right"):
                name = f"{key}_{tracker}"
                a = SSLWearablesAdapter(rate, tracker=tracker, device=args.device,
                                        pretrained=pretrained)
                a.name = name
                reg[name] = a
        elif base == "imagebind":
            from .models.imagebind_adapter import ImageBindAdapter
            reg[key] = ImageBindAdapter(rate, device=args.device, pretrained=pretrained)
        elif base == "moment":
            from .models.moment_adapter import MomentAdapter
            reg[key] = MomentAdapter(rate, device=args.device, pretrained=pretrained)
        elif key == "handcrafted":
            from .models.handcrafted_adapter import HandcraftedAdapter
            reg[key] = HandcraftedAdapter(rate)
        else:
            raise ValueError(f"Unknown model: {key!r}")
    return reg


def best_discriminator(rows):
    """Per model, the task combo with the highest subject-level ROC-AUC (full)."""
    best = {}
    for r in rows:
        combo = r.get("combo")
        if r.get("regime") != "full" or not combo or not combo.startswith("task"):
            continue
        auc = r.get("subject_roc_auc")
        if auc is None:
            continue
        if r["model"] not in best or auc > best[r["model"]][1]:
            best[r["model"]] = (r["combo"], auc)
    return best


# ----------------------------------------------------------------- main

def run(cfg, models, args) -> list[dict]:
    records = prepare_derived_records(cfg)
    adapters = build_adapters(cfg, models, args)
    sink, close, path, done = _open_sink(args.output)
    oof_path = os.path.join(args.output, "oof_predictions.jsonl")
    _load_oof_store(oof_path)
    fold_aucs_path = os.path.join(args.output, "fold_aucs.jsonl")
    _load_fold_aucs_store(fold_aucs_path)
    ft_ckpt_dir = os.path.join(args.output, "ft_checkpoints")
    os.makedirs(ft_ckpt_dir, exist_ok=True)
    downstream_tasks = tuple(getattr(args, "downstream_tasks", ["injury_vs_healthy"]))

    # Transfer sink is only opened when task_recognition is requested; the
    # results go to a separate file because the column schema differs.
    run_transfer = "task_recognition" in downstream_tasks
    if run_transfer:
        tr_sink, tr_close, tr_path, tr_done = _open_transfer_sink(args.output)
    else:
        tr_sink = tr_close = tr_path = None
        tr_done = set()

    eval_types = tuple(getattr(args, "eval_types", ["linear_probe", "ft_full", "ft_head_only", "ft_last_block"]))

    all_rows = []
    try:
        for name, adapter in adapters.items():
            all_rows += evaluate_model(name, adapter, records, cfg, sink=sink, done=done,
                                       downstream_tasks=downstream_tasks,
                                       eval_types=eval_types,
                                       transfer_sink=tr_sink, transfer_done=tr_done,
                                       oof_path=oof_path,
                                       fold_aucs_path=fold_aucs_path,
                                       ft_ckpt_dir=ft_ckpt_dir)
            _log_live_summary_table(all_rows)
    finally:
        close()
        if tr_close is not None:
            tr_close()
    # Re-read the full CSV so write_results has all rows, including ones
    # skipped this run because they already existed from a prior run.
    if os.path.exists(path):
        with open(path, newline="") as f:
            all_rows = []
            for r in csv.DictReader(f):
                for k, v in r.items():
                    try:
                        r[k] = int(v) if v.isdigit() else float(v)
                    except (ValueError, AttributeError):
                        pass
                all_rows.append(r)
    return all_rows


def write_results(rows, output_dir):
    path = os.path.join(output_dir, "results.csv")
    if not rows:
        print("[results] no rows to write")
        return path
    print(f"\n[results] {len(rows)} rows -> {path}")
    for model, (combo, auc) in best_discriminator(rows).items():
        print(f"[best discriminator] {model}: {combo} (subject ROC-AUC {auc})")

    if _wandb is not None and _wandb.run is not None:
        _log_wandb_charts(rows, _wb_epoch_rows, path)

    return path


def _log_wandb_charts(rows: list, epoch_rows: list, csv_path: str):
    """Upload all end-of-run summary charts and tables to W&B."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Drop malformed/legacy rows (e.g. a duplicated header line from a past
    # concurrent-write race getting misread as a data row -- every field's
    # value equal to its own column name) rather than let one bad row crash
    # end-of-run reporting after all the real evaluation work already
    # succeeded. Checking eval_type against the known set (not just
    # truthiness) also catches the header-echo case, where every field is a
    # non-empty string but not a real value.
    n_before = len(rows)
    rows = [r for r in rows if r.get("model")
            and r.get("eval_type") in ("linear_probe", "ft_full", "ft_head_only", "ft_last_block")]
    if len(rows) != n_before:
        print(f"[wandb] dropped {n_before - len(rows)} malformed row(s) from results.csv")

    # 1. Full results table
    keys = sorted({k for r in rows for k in r})
    front = ["model", "combo", "eval_type", "regime", "n_eval"]
    keys = front + [k for k in keys if k not in front]
    table = _wandb.Table(columns=keys, data=[[r.get(k) for k in keys] for r in rows])
    _wandb.log({"results_table": table})
    _wandb.save(csv_path)

    def _filter(eval_type, regime, model=None, combo=None):
        return [r for r in rows
                if r.get("eval_type") == eval_type
                and r.get("regime") == regime
                and (model is None or r.get("model") == model)
                and (combo is None or r.get("combo") == combo)]

    def _fig_to_wandb(fig):
        from PIL import Image as _PILImage
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)
        return _wandb.Image(_PILImage.open(buf))

    models = sorted({r["model"] for r in rows})
    combos = sorted({r["combo"] for r in rows})
    colors = plt.cm.tab10.colors

    # 2. Model comparison bar charts with error bars (one chart per eval_type present)
    _all_eval_types = sorted({r.get("eval_type") for r in rows if r.get("eval_type")})
    _et_labels = {
        "linear_probe": "Full-shot linear probe",
        "ft_full":      "Full-shot ft_full (all weights)",
        "ft_head_only": "Full-shot ft_head_only (frozen encoder)",
        "ft_last_block": "Full-shot ft_last_block (last block only)",
    }
    for eval_type in _all_eval_types:
        title = _et_labels.get(eval_type, f"Full-shot {eval_type}")
        chart_key = f"model_comparison_{eval_type}"
        data = _filter(eval_type, "full")
        data = [r for r in data if r.get("subject_roc_auc") is not None]
        if not data:
            continue
        mdls = [r["model"] for r in data]
        x = list(range(len(mdls)))
        width = max(4, len(mdls) * 1.3)
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(width * 2, 5))
        for ax, metric, std_key, label, color in [
            (ax_roc, "subject_roc_auc", "subject_roc_auc_std", "ROC-AUC", "#4C72B0"),
            (ax_pr,  "subject_pr_auc",  "subject_pr_auc_std",  "PR-AUC",  "#DD8452"),
        ]:
            means = [r.get(metric) or 0.0 for r in data]
            stds  = [r.get(std_key) or 0.0 for r in data]
            ax.bar(x, means, yerr=stds, capsize=5, color=color, alpha=0.85,
                   error_kw={"elinewidth": 1.5, "capthick": 1.5})
            ax.set_xticks(x)
            ax.set_xticklabels(mdls, rotation=30, ha="right")
            ax.set_ylabel(f"Subject {label}")
            ax.set_ylim(0, 1.05)
            ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="chance")
            ax.set_title(f"{title}: {label}")
            ax.legend(fontsize=8)
        fig.tight_layout()
        _wandb.log({chart_key: _fig_to_wandb(fig)})

    # 3. Few-shot learning curves - one chart per (combo, eval_type), ±1 SD bands.
    # Split by eval_type (rather than overlaying all 4 on one plot) so the
    # legend stays at ~1 line per model instead of ~1 per (model, eval_type)
    # -- with 12+ models x 4 eval_types that combined chart was an unreadable
    # ~36-entry legend.
    few_regimes = [("few1", 1), ("few3", 3), ("few5", 5), ("few10", 10), ("full", 40)]
    _et_titles = {
        "linear_probe":  "linear probe",
        "ft_full":       "ft_full (all weights)",
        "ft_head_only":  "ft_head_only (frozen encoder)",
        "ft_last_block": "ft_last_block (last block only)",
    }
    for combo in combos:
        for eval_type in _all_eval_types:
            fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 5))
            plotted = False
            for i, model in enumerate(models):
                color = colors[i % len(colors)]
                for ax, metric, std_key in [
                    (ax_roc, "subject_roc_auc", "subject_roc_auc_std"),
                    (ax_pr,  "subject_pr_auc",  "subject_pr_auc_std"),
                ]:
                    xs, ys, errs = [], [], []
                    for regime, k in few_regimes:
                        match = _filter(eval_type, regime, model=model, combo=combo)
                        if match and match[0].get(metric) is not None:
                            xs.append(k)
                            ys.append(match[0][metric])
                            errs.append(match[0].get(std_key) or 0.0)
                    if not xs:
                        continue
                    # Scratch models only ever have 1 point (forced to "full"
                    # regime only) -- plot() with a single point just renders
                    # a lone marker, no connecting line. Skip the ±1 SD band
                    # for that case since there's nothing to shade between
                    # fewer than 2 points.
                    ax.plot(xs, ys, marker="o", linestyle="-" if len(xs) >= 2 else "",
                            label=model, color=color,
                            markersize=10 if len(xs) == 1 else 6)
                    if len(xs) >= 2:
                        ax.fill_between(xs,
                                        [y - e for y, e in zip(ys, errs)],
                                        [y + e for y, e in zip(ys, errs)],
                                        alpha=0.12, color=color)
                    plotted = True
            if plotted:
                for ax, ylabel in [(ax_roc, "Subject ROC-AUC"), (ax_pr, "Subject PR-AUC")]:
                    ax.set_xscale("log")
                    ax.set_xticks([1, 3, 5, 10, 40])
                    ax.set_xticklabels(["1", "3", "5", "10", "full"])
                    ax.set_xlabel("N labelled subjects per class")
                    ax.set_ylabel(ylabel)
                    ax.set_ylim(0, 1.05)
                    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="chance")
                    ax.legend(fontsize=7, ncol=2 if len(models) > 8 else 1)
                title = _et_titles.get(eval_type, eval_type)
                fig.suptitle(f"Few-shot curve ({combo}) - {title}  ±1 SD")
                fig.tight_layout()
                _wandb.log({f"few_shot_curve/{combo}/{eval_type}": _fig_to_wandb(fig)})
            else:
                plt.close(fig)

    # 4. Probe vs ft_* delta bar charts - one chart per ft variant vs linear_probe
    _ft_variants_present = [et for et in _all_eval_types if et != "linear_probe"]
    for ft_variant in _ft_variants_present:
        delta_entries = []
        for model in models:
            for combo in combos:
                probe = _filter("linear_probe", "full", model=model, combo=combo)
                ft    = _filter(ft_variant,     "full", model=model, combo=combo)
                if not probe or not ft:
                    continue
                entry = {"model": model, "combo": combo}
                for metric, std_key in [
                    ("subject_roc_auc", "subject_roc_auc_std"),
                    ("subject_pr_auc",  "subject_pr_auc_std"),
                ]:
                    p_val = probe[0].get(metric)
                    f_val = ft[0].get(metric)
                    if p_val is not None and f_val is not None:
                        p_std = probe[0].get(std_key) or 0.0
                        f_std = ft[0].get(std_key) or 0.0
                        entry[f"delta_{metric}"] = round(f_val - p_val, 4)
                        entry[f"delta_{metric}_std"] = round(float(np.sqrt(p_std**2 + f_std**2)), 4)
                if "delta_subject_roc_auc" in entry or "delta_subject_pr_auc" in entry:
                    delta_entries.append(entry)
        if not delta_entries:
            continue
        mdls = [f"{e['model']}\n{e['combo']}" for e in delta_entries]
        x = list(range(len(mdls)))
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(max(8, len(mdls) * 2.6), 5))
        for ax, delta_key, std_key, ylabel, title in [
            (ax_roc, "delta_subject_roc_auc", "delta_subject_roc_auc_std",
             "Δ Subject ROC-AUC", "ROC-AUC delta"),
            (ax_pr,  "delta_subject_pr_auc",  "delta_subject_pr_auc_std",
             "Δ Subject PR-AUC",  "PR-AUC delta"),
        ]:
            deltas = [e.get(delta_key) or 0.0 for e in delta_entries]
            d_stds = [e.get(std_key)   or 0.0 for e in delta_entries]
            bar_colors = ["#2ecc71" if d >= 0 else "#e74c3c" for d in deltas]
            ax.bar(x, deltas, yerr=d_stds, capsize=5, color=bar_colors, alpha=0.85,
                   error_kw={"elinewidth": 1.5, "capthick": 1.5})
            ax.set_xticks(x)
            ax.set_xticklabels(mdls, rotation=30, ha="right")
            ax.set_ylabel(ylabel)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(f"{ft_variant} − probe: {title}  ±propagated SD")
        fig.tight_layout()
        _wandb.log({f"probe_vs_{ft_variant}_delta": _fig_to_wandb(fig)})

    # 5. ROC and PR curves per model (full-shot, one chart per eval type) with chance line
    from sklearn.metrics import roc_curve as _roc_sk
    from sklearn.metrics import precision_recall_curve as _prc_sk
    from sklearn.metrics import auc as _auc_fn
    for eval_type in _all_eval_types:
        items = sorted(
            [(m, oof) for (m, c, et, r, dt), oof in _wb_curve_data.items()
             if et == eval_type and r == "full" and dt == "injury_vs_healthy"],
            key=lambda x: x[0],
        )
        if not items:
            continue
        n_mdls = len(items)
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5))
        colors = plt.cm.tab10(np.linspace(0, 0.9, n_mdls))

        # diagonal chance line for ROC
        ax_roc.plot([0, 1], [0, 1], color="gray", linestyle="--",
                    linewidth=1.0, label="chance", zorder=0)
        prevalence = float(np.mean(items[0][1]["y_true"]))
        ax_pr.axhline(prevalence, color="gray", linestyle="--",
                      linewidth=1.0, label=f"chance (prev={prevalence:.2f})", zorder=0)

        for (model, oof), color in zip(items, colors):
            y_true = np.array(oof["y_true"])
            p_pos = np.array(oof["y_prob"])[:, 1]
            fpr, tpr, _ = _roc_sk(y_true, p_pos)
            roc_auc = _auc_fn(fpr, tpr)
            ax_roc.plot(fpr, tpr, color=color, lw=1.8,
                        label=f"{model} (AUC={roc_auc:.3f})")
            prec, rec, _ = _prc_sk(y_true, p_pos)
            pr_auc = _auc_fn(rec, prec)
            ax_pr.plot(rec, prec, color=color, lw=1.8,
                       label=f"{model} (AP={pr_auc:.3f})")

        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title(f"ROC Curves - {eval_type} (full-shot)")
        ax_roc.legend(fontsize=7, loc="lower right")
        ax_roc.set_aspect("equal")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"PR Curves - {eval_type} (full-shot)")
        ax_pr.legend(fontsize=7, loc="upper right")
        ax_pr.set_xlim(-0.02, 1.02)
        ax_pr.set_ylim(-0.02, 1.02)
        fig.tight_layout()
        _wandb.log({f"roc_pr_curves/{eval_type}": _fig_to_wandb(fig)})

    # 6. Per-subject score distribution - strip plot + filterable table
    for eval_type in _all_eval_types:
        items = sorted(
            [(m, oof) for (m, c, et, r, dt), oof in _wb_curve_data.items()
             if et == eval_type and r == "full" and dt == "injury_vs_healthy"],
            key=lambda x: x[0],
        )
        if not items:
            continue

        n_models = len(items)
        fig, axes = plt.subplots(1, n_models, figsize=(max(6, n_models * 3), 5), sharey=True)
        if n_models == 1:
            axes = [axes]

        rng = np.random.default_rng(42)
        subj_table_rows = []

        for ax, (model, oof) in zip(axes, items):
            y_true  = np.array(oof["y_true"])
            y_prob  = np.array(oof["y_prob"])
            p_pat   = y_prob[:, 1]

            opt_row = next((r for r in rows
                            if r.get("model") == model
                            and r.get("eval_type") == eval_type
                            and r.get("regime") == "full"
                            and r.get("subject_opt_threshold") is not None), None)
            opt_thresh = float(opt_row["subject_opt_threshold"]) if opt_row else 0.5

            for cls_idx, (cls_name, color) in enumerate(
                    [("control", "#4C72B0"), ("patient", "#DD8452")]):
                mask = y_true == cls_idx
                jitter = rng.uniform(-0.12, 0.12, int(mask.sum()))
                ax.scatter(np.full(mask.sum(), cls_idx) + jitter,
                           p_pat[mask], alpha=0.75, color=color, s=35, zorder=3)
                for score in p_pat[mask]:
                    correct = int((score >= opt_thresh) == bool(cls_idx))
                    subj_table_rows.append([model, eval_type, cls_name,
                                            round(float(score), 4), bool(correct)])

            ax.axhline(0.5,       color="gray", linestyle="--", linewidth=0.8)
            ax.axhline(opt_thresh, color="red",  linestyle=":",  linewidth=1.0,
                       label=f"Youden ({opt_thresh:.2f})")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["control", "patient"])
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(model, fontsize=9)
            ax.legend(fontsize=7)
            if ax is axes[0]:
                ax.set_ylabel("P(patient)")

        fig.suptitle(
            f"Per-subject score distribution - {eval_type}  (each dot = 1 subject, "
            f"red line = Youden threshold)")
        fig.tight_layout()
        _wandb.log({f"subject_score_dist/{eval_type}": _fig_to_wandb(fig)})

        if subj_table_rows:
            subj_table = _wandb.Table(
                columns=["model", "eval_type", "true_label", "p_patient", "correct"],
                data=subj_table_rows,
            )
            _wandb.log({f"per_subject_scores/{eval_type}": subj_table})

    # 7. Calibration: reliability diagrams + ECE comparison
    from sklearn.calibration import calibration_curve as sklearn_cal_curve

    # Reliability diagrams - one subplot per model, all eval types overlaid
    _cal_palette = {
        "linear_probe":  ("#4C72B0", "-"),
        "ft_full":       ("#DD8452", "--"),
        "ft_head_only":  ("#2ecc71", "-."),
        "ft_last_block": ("#e74c3c", ":"),
    }
    full_models = sorted({m for (m, c, et, r, dt) in _wb_curve_data if r == "full"})
    if full_models:
        n = len(full_models)
        fig, axes = plt.subplots(1, n, figsize=(max(6, n * 3.5), 4), sharey=True)
        if n == 1:
            axes = [axes]
        for ax, model in zip(axes, full_models):
            ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect")
            for eval_type in _all_eval_types:
                color, ls = _cal_palette.get(eval_type, ("#888888", "--"))
                oof = _wb_curve_data.get((model, "all", eval_type, "full", "injury_vs_healthy"))
                if oof is None:
                    continue
                y_true = np.array(oof["y_true"])
                p_pos  = np.array(oof["y_prob"])[:, 1]
                try:
                    frac_pos, mean_pred = sklearn_cal_curve(y_true, p_pos, n_bins=10)
                    ax.plot(mean_pred, frac_pos, marker="o", markersize=4,
                            color=color, linestyle=ls, linewidth=1.5,
                            label=eval_type.replace("_", " "))
                except ValueError:
                    pass
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel("Mean predicted P(patient)")
            ax.set_title(model, fontsize=9)
            ax.legend(fontsize=7)
            if ax is axes[0]:
                ax.set_ylabel("Fraction of patients")
        fig.suptitle("Reliability diagram  (above diagonal = underconfident, below = overconfident)")
        fig.tight_layout()
        _wandb.log({"calibration/reliability_diagram": _fig_to_wandb(fig)})

    # ECE bar chart - all eval types as grouped bars per model
    ece_data = {}
    for r in rows:
        if r.get("regime") != "full" or r.get("subject_ece") is None:
            continue
        ece_data.setdefault(r["model"], {})[r["eval_type"]] = r["subject_ece"]
    if ece_data:
        ece_models = sorted(ece_data)
        ece_ets = [et for et in _all_eval_types if any(et in ece_data[m] for m in ece_models)]
        n_ets = len(ece_ets)
        if n_ets:
            x = np.arange(len(ece_models))
            width = 0.8 / max(n_ets, 1)
            fig, ax = plt.subplots(figsize=(max(5, len(ece_models) * 1.8 + n_ets), 4))
            ece_colors = plt.cm.tab10(np.linspace(0, 0.9, n_ets))
            for i, et in enumerate(ece_ets):
                offset = (i - n_ets / 2 + 0.5) * width
                vals = [ece_data[m].get(et) or 0.0 for m in ece_models]
                ax.bar(x + offset, vals, width, label=et.replace("_", " "),
                       color=ece_colors[i], alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(ece_models, rotation=30, ha="right")
            ax.set_ylabel("ECE  (lower = better calibrated)")
            ax.set_title("Expected Calibration Error - all eval types  (full-shot)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            _wandb.log({"calibration/ece_comparison": _fig_to_wandb(fig)})

    # 9. Epoch loss table (train + val metrics, best epoch flagged)
    if epoch_rows:
        ep_cols = ["model", "combo", "eval_type", "regime", "fold", "epoch",
                   "train_loss", "val_loss", "val_auc", "is_best"]
        ep_table = _wandb.Table(
            columns=ep_cols,
            data=[[r.get(c) for c in ep_cols] for r in epoch_rows],
        )
        _wandb.log({"epoch_loss_table": ep_table})

    # 10. Post-run epoch curve figure: train loss + val loss + val AUC per fold,
    #     best epoch marked with a vertical line per fold.
    if epoch_rows:
        has_val = any(r.get("val_loss") is not None for r in epoch_rows)
        # Group by (model, combo, eval_type, regime) -- eval_type must be
        # included, or ft_full/ft_head_only/ft_last_block epoch data (all
        # sharing the same regime) gets merged into the same "fold N" line,
        # interleaving three unrelated training runs' losses sorted purely
        # by epoch number -- producing a jagged, ever-climbing sawtooth
        # instead of each run's actual (decreasing) loss curve.
        groups: dict = {}
        for r in epoch_rows:
            key = (r["model"], r["combo"], r["eval_type"], r["regime"])
            groups.setdefault(key, []).append(r)

        for (model, combo, eval_type, regime), grp in groups.items():
            folds = sorted({r["fold"] for r in grp})
            n_rows = 2 if has_val else 1
            fig, axes = plt.subplots(n_rows, 1, figsize=(9, 4 * n_rows), sharex=True)
            if n_rows == 1:
                axes = [axes]
            colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(folds), 1)))
            for fold_i, color in zip(folds, colors):
                fold_rows = sorted(
                    [r for r in grp if r["fold"] == fold_i],
                    key=lambda r: r["epoch"],
                )
                eps = np.array([r["epoch"] + 1 for r in fold_rows])
                train_losses = np.array([r.get("train_loss") or float("nan")
                                         for r in fold_rows], dtype=float)
                axes[0].plot(eps, train_losses, color=color, lw=1.5,
                             label=f"fold {fold_i} train")
                if has_val:
                    vl = np.array([r.get("val_loss") or float("nan")
                                   for r in fold_rows], dtype=float)
                    if not np.all(np.isnan(vl)):
                        axes[0].plot(eps, vl, color=color, lw=1.5,
                                     linestyle="--", label=f"fold {fold_i} val")
                        if n_rows > 1:
                            va = np.array([r.get("val_auc") or float("nan")
                                           for r in fold_rows], dtype=float)
                            if not np.all(np.isnan(va)):
                                axes[1].plot(eps, va, color=color, lw=1.5,
                                             label=f"fold {fold_i}")
                        best_rows = [r for r in fold_rows if r.get("is_best")]
                        if best_rows:
                            best_ep = best_rows[0]["epoch"] + 1
                            for ax in axes:
                                ax.axvline(best_ep, color=color, linestyle=":",
                                           linewidth=0.9, alpha=0.7)

            axes[0].set_ylabel("Loss")
            axes[0].set_title(
                f"Epoch curves - {model} / {combo} / {eval_type} / {regime}\n"
                "(solid=train, dashed=val; dotted=best epoch per fold)")
            axes[0].legend(fontsize=6, ncol=2)
            if n_rows > 1:
                axes[1].set_ylabel("Val AUC")
                axes[1].set_ylim(0, 1.05)
                axes[1].legend(fontsize=6, ncol=2)
            axes[-1].set_xlabel("Epoch")
            fig.tight_layout()
            chart_key = f"epoch_curves/{model}/{combo}/{eval_type}/{regime}"
            _wandb.log({chart_key: _fig_to_wandb(fig)})

    # 11. Per-fold subject-AUC distribution - strip plot of fold-level AUC values
    #     per model per eval_type (shows CV stability).
    _fold_et_colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(_all_eval_types), 1)))
    _fold_et_color_map = dict(zip(_all_eval_types, _fold_et_colors))
    for regime in ("full",):
        for metric_key, ylabel in [("roc_auc", "Subject ROC-AUC"),
                                    ("pr_auc",  "Subject PR-AUC")]:
            # Collect (model, vals) per eval_type
            et_items: dict = {}
            for eval_type in _all_eval_types:
                et_items[eval_type] = sorted(
                    [(m, v[metric_key]) for (m, c, et, r, dt), v in _wb_fold_aucs.items()
                     if et == eval_type and r == regime and dt == "injury_vs_healthy"
                     and v.get(metric_key)],
                    key=lambda x: x[0],
                )
            all_mdls = sorted({m for items in et_items.values() for m, _ in items})
            if not all_mdls:
                continue
            n_ets = len(_all_eval_types)
            fig, ax = plt.subplots(figsize=(max(5, len(all_mdls) * (1.0 + 0.4 * n_ets)), 5))
            rng_jitter = np.random.default_rng(0)
            for mdl_i, mdl in enumerate(all_mdls):
                spacing = 0.7 / max(n_ets, 1)
                for et_i, eval_type in enumerate(_all_eval_types):
                    items = et_items[eval_type]
                    offset = (et_i - n_ets / 2 + 0.5) * spacing
                    color = _fold_et_color_map[eval_type]
                    vals = next((v for m, v in items if m == mdl), None)
                    if vals is None:
                        continue
                    xs = mdl_i + offset + rng_jitter.uniform(-0.04, 0.04, len(vals))
                    lbl = eval_type.replace("_", " ") if mdl_i == 0 else "_nolegend_"
                    ax.scatter(xs, vals, alpha=0.8, s=50, color=color, label=lbl)
                    ax.plot([mdl_i + offset - 0.08, mdl_i + offset + 0.08],
                            [np.mean(vals)] * 2, color=color, lw=2)
            ax.set_xticks(range(len(all_mdls)))
            ax.set_xticklabels(all_mdls, rotation=30, ha="right")
            ax.set_ylim(0, 1.05)
            ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
            ax.set_ylabel(ylabel)
            ax.set_title(f"Per-fold {ylabel} - {regime}  (each dot = 1 fold, bar = mean)")
            ax.legend(fontsize=7)
            fig.tight_layout()
            _wandb.log({f"fold_auc_dist/{regime}/{metric_key}": _fig_to_wandb(fig)})


def main():
    global _wandb
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__),
                                                     "config.yaml"))
    ap.add_argument("--models", nargs="+",
                    default=["unimts", "unimts_scratch",
                             "sslwearables", "sslwearables_scratch",
                             "moment", "moment_scratch",
                             "imagebind", "imagebind_scratch",
                             "handcrafted"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--unimts_repo", default="benchmarking/external/UniMTS")
    ap.add_argument("--unimts_ckpt",
                    default="benchmarking/external/UniMTS/checkpoint/UniMTS.pth")
    ap.add_argument("--output", default="benchmarking/results")
    ap.add_argument("--downstream_tasks", nargs="+", default=["injury_vs_healthy"],
                    choices=["injury_vs_healthy", "task_recognition"],
                    help="Downstream tasks to evaluate (default: injury_vs_healthy)")
    ap.add_argument("--eval_types", nargs="+",
                    default=["linear_probe", "ft_full", "ft_head_only", "ft_last_block"],
                    choices=["linear_probe", "ft_full", "ft_head_only", "ft_last_block"],
                    help="Eval types to run. 'ft_full' = all encoder weights; "
                         "'ft_last_block' = freeze all except last block; "
                         "'ft_head_only' = freeze encoder, only train linear head.")
    ap.add_argument("--few_shot_subjects", nargs="+", default=None,
                    help="Override config.yaml's few_shot_subjects list, e.g. "
                         "'--few_shot_subjects full' or '--few_shot_subjects 1 3 5 10'. "
                         "Lets full-shot (expensive) and few-shot (cheap) regimes run "
                         "as separate jobs -- use 'full' for the None/all-subjects regime.")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    ap.add_argument("--wandb_project", default="IMUBFM", help="W&B project name")
    ap.add_argument("--wandb_run", default=None, help="W&B run name (auto-generated if omitted)")
    args = ap.parse_args()

    _load_env_file(os.path.join(os.path.dirname(__file__), "..", ".env.local"))

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.few_shot_subjects is not None:
        cfg["few_shot_subjects"] = [
            None if tok.lower() in ("full", "none", "null") else int(tok)
            for tok in args.few_shot_subjects
        ]

    if args.wandb:
        import wandb
        _wandb = wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run,
            config={
                # run identity
                "models":            args.models,
                "eval_types":        getattr(args, "eval_types", ["linear_probe", "ft_full", "ft_head_only", "ft_last_block"]),
                "device":            args.device,
                # cross-validation
                "n_folds":           cfg["split"]["n_folds"],
                "cv_seed":           cfg["split"]["seed"],
                # finetune hyperparameters
                "ft_n_epochs":       cfg["finetune"]["n_epochs"],
                "ft_lr":             cfg["finetune"]["lr"],
                "ft_batch_size":     cfg["finetune"]["batch_size"],
                # few-shot
                "few_shot_ks":       cfg["few_shot_subjects"],
                "few_shot_n_seeds":  cfg.get("few_shot_n_seeds", 1),
                # signal / windowing
                "native_rate_hz":    cfg["signal"]["native_rate_hz"],
                "n_sensors":         cfg["signal"].get("n_sensors", 3),
                "window_length_s":   cfg["windowing"]["length_s"],
                "window_stride_s":   cfg["windowing"]["stride_s"],
                "normalize_method":  cfg["normalize"]["method"],
                # data
                "tasks":             cfg["data"]["tasks"],
                "data_dir":          cfg["data"]["processed_dir"],
            },
        )

    rows = run(cfg, args.models, args)
    write_results(rows, args.output)

    if _wandb is not None and _wandb.run is not None:
        _wandb.finish()


if __name__ == "__main__":
    main()