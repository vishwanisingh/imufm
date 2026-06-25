"""End-to-end benchmark runner.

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
        --models biobankssl moment \
        --device cpu --output benchmarking/results

UniMTS additionally needs --unimts_repo and --unimts_ckpt.
"""
from __future__ import annotations

import argparse
import csv
import os
import numpy as np

import yaml

from .data.io import load_records, Record
from .data.derive import derive, assemble
from .data.windows import make_windows
from .eval.probe import run_probe
from .eval.finetune import run_finetune

_wandb = None             # set to wandb module in main() when --wandb is passed
_wb_epoch_rows: list = [] # accumulates per-epoch loss for end-of-run table
_wb_curve_data: dict = {} # key: (model, combo, eval_type, regime) -> subject OOF predictions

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


def _log_row(row: dict):
    """Log key subject-level metrics per result row for live W&B monitoring."""
    if _wandb is None or _wandb.run is None:
        return
    auc = row.get("subject_roc_auc")
    f1  = row.get("subject_macro_f1")
    if auc is None and f1 is None:
        return
    prefix = f"{row['model']}/{row['eval_type']}/{row['regime']}"
    metrics = {}
    if auc is not None:
        metrics[f"{prefix}/subject_roc_auc"] = auc
    if f1 is not None:
        metrics[f"{prefix}/subject_macro_f1"] = f1
    _wandb.log(metrics)


def _make_epoch_log_fn(model: str, combo: str, regime: str):
    """Return a (fold_i, epoch, metrics_dict) callback that logs training curves live."""
    def _fn(fold_i: int, epoch: int, metrics: dict):
        row = {"model": model, "combo": combo, "regime": regime,
               "fold": fold_i, "epoch": epoch}
        row.update(metrics)
        _wb_epoch_rows.append(row)
        if _wandb is None or _wandb.run is None:
            return
        prefix = f"finetune/{model}/{combo}/{regime}/fold{fold_i}"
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


def _open_sink(output_dir: str):
    """Open (or append to) the results CSV. Returns (sink, close, path, done).

    sink(row) writes one row and flushes immediately so partial runs are
    recoverable if the process is killed mid-benchmark.
    done is a set of (model, combo, eval_type, regime) tuples already in the file.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "results.csv")
    write_header = not os.path.exists(path)

    done: set = set()
    if not write_header:
        with open(path, newline="") as _f:
            for r in csv.DictReader(_f):
                done.add((r.get("model"), r.get("combo"), r.get("eval_type"), r.get("regime")))
        print(f"[sink] found {len(done)} existing result(s), will skip duplicates")

    fh = open(path, "a", newline="")
    _writer: list = [None]   # mutable container so the closure can assign

    def sink(row: dict):
        if _writer[0] is None:
            front = ["model", "combo", "eval_type", "regime", "n_eval"]
            keys = front + [k for k in row if k not in front]
            _writer[0] = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            if write_header:
                _writer[0].writeheader()
        _writer[0].writerow(row)
        fh.flush()

    def close():
        fh.close()

    return sink, close, path, done


def _emit(row: dict, rows: list, sink, done: set):
    """Append to in-memory list, log to W&B, and flush to CSV immediately."""
    rows.append(row)
    _log_row(row)
    sink(row)
    done.add((row.get("model"), row.get("combo"), row.get("eval_type"), row.get("regime")))


def evaluate_model(name, adapter, records, cfg, sink=None, done: set | None = None) -> list[dict]:
    print(f"\n=== {name} ===")
    _sink = sink or (lambda r: None)
    _done = done if done is not None else set()
    adapter.load()
    n_folds = cfg["split"]["n_folds"]
    seed = cfg["split"]["seed"]
    ft_cfg = cfg.get("finetune", {})
    few_shot_ks = cfg.get("few_shot_subjects", [None, 1, 3, 5, 10])
    ft_epochs = ft_cfg.get("n_epochs", 20)
    ft_lr = ft_cfg.get("lr", 1e-4)
    ft_bs = ft_cfg.get("batch_size", 32)
    rows = []
    for combo in combos_from_cfg(cfg):
        recs = subset(records, combo)
        if not recs:
            continue
        ws = make_windows(recs, cfg)

        # --- linear probe (frozen features) ---
        feats = None
        n_few_seeds = cfg.get("few_shot_n_seeds", 5)
        for k in few_shot_ks:
            regime = "full" if k is None else f"few{k}"
            if (name, combo, "linear_probe", regime) in _done:
                print(f"  {combo:7s} [probe] {regime:<7s} skipped (already in results)")
                continue
            if feats is None:
                feats = adapter.extract_features(ws.X)
            if k is None:
                few = run_probe(feats, ws.y, ws.subject, n_folds, seed, few_shot_subjects=None)
                if few.get("subject_oof"):
                    _wb_curve_data[(name, combo, "linear_probe", regime)] = few["subject_oof"]
            else:
                seed_runs = [
                    run_probe(feats, ws.y, ws.subject, n_folds, seed + s, few_shot_subjects=k)
                    for s in range(n_few_seeds)
                ]
                few = _merge_seed_results(seed_runs)
                if seed_runs[0].get("subject_oof"):
                    _wb_curve_data[(name, combo, "linear_probe", regime)] = seed_runs[0]["subject_oof"]
            row = {"model": name, "combo": combo, "eval_type": "linear_probe", "regime": regime, **_flatten(few)}
            _emit(row, rows, _sink, _done)
            print(f"  {combo:7s} [probe] {regime:<7s} subj_auc={few.get('subject', {}).get('roc_auc'):.3f}  ±{row.get('subject_roc_auc_std', 0):.3f}")

        # --- fine-tune (encoder updated per fold) ---
        if adapter.supports_finetune:
            ran_ft = False
            for k in few_shot_ks:
                regime = "full" if k is None else f"few{k}"
                if (name, combo, "finetune", regime) in _done:
                    print(f"  {combo:7s} [ft]    {regime:<7s} skipped (already in results)")
                    continue
                epoch_cb = _make_epoch_log_fn(name, combo, regime)
                ft_few = run_finetune(adapter, ws.X, ws.y, ws.subject, n_folds, seed,
                                      few_shot_subjects=k, n_epochs=ft_epochs,
                                      lr=ft_lr, batch_size=ft_bs,
                                      epoch_log_fn=epoch_cb)
                if ft_few.get("subject_oof"):
                    _wb_curve_data[(name, combo, "finetune", regime)] = ft_few["subject_oof"]
                row = {"model": name, "combo": combo, "eval_type": "finetune", "regime": regime, **_flatten(ft_few)}
                _emit(row, rows, _sink, _done)
                print(f"  {combo:7s} [ft]    {regime:<7s} subj_auc={ft_few.get('subject', {}).get('roc_auc')}")
                ran_ft = True
            if ran_ft:
                adapter.reset()  # restore pretrained weights before next combo

    return rows


# ----------------------------------------------------------------- adapters

def build_adapters(cfg, models, args):
    rate = cfg["signal"]["native_rate_hz"]
    reg = {}
    if "unimts" in models:
        from .models.unimts_adapter import UniMTSAdapter
        reg["unimts"] = UniMTSAdapter(rate, repo_dir=args.unimts_repo,
                                      checkpoint=args.unimts_ckpt, device=args.device)
    if "sslwearables" in models:
        from .models.ssl_wearables_adapter import SSLWearablesAdapter
        for tracker in ("head", "left", "right"):
            adapter = SSLWearablesAdapter(rate, tracker=tracker, device=args.device)
            adapter.name = f"sslwearables_{tracker}"
            reg[f"sslwearables_{tracker}"] = adapter
    if "imagebind" in models:
        from .models.imagebind_adapter import ImageBindAdapter
        reg["imagebind"] = ImageBindAdapter(rate, device=args.device)
    if "moment" in models:
        from .models.moment_adapter import MomentAdapter
        reg["moment"] = MomentAdapter(rate, device=args.device)
    return reg


def best_discriminator(rows):
    """Per model, the task combo with the highest subject-level ROC-AUC (full)."""
    best = {}
    for r in rows:
        if r["regime"] != "full" or not r["combo"].startswith("task"):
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
    all_rows = []
    try:
        for name, adapter in adapters.items():
            all_rows += evaluate_model(name, adapter, records, cfg, sink=sink, done=done)
    finally:
        close()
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
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)
        return _wandb.Image(buf)

    models = sorted({r["model"] for r in rows})
    combos = sorted({r["combo"] for r in rows})
    colors = plt.cm.tab10.colors

    # 2. Model comparison bar charts with error bars (probe and finetune)
    for eval_type, chart_key, title in [
        ("linear_probe", "model_comparison_probe", "Full-shot linear probe"),
        ("finetune",     "model_comparison_finetune", "Full-shot finetune"),
    ]:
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

    # 3. Few-shot learning curves with shaded confidence bands (ROC-AUC + PR-AUC)
    few_regimes = [("few1", 1), ("few3", 3), ("few5", 5), ("few10", 10), ("full", 40)]
    for combo in combos:
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 5))
        plotted = False
        for i, model in enumerate(models):
            color = colors[i % len(colors)]
            for ax, metric, std_key, ylabel in [
                (ax_roc, "subject_roc_auc", "subject_roc_auc_std", "Subject ROC-AUC"),
                (ax_pr,  "subject_pr_auc",  "subject_pr_auc_std",  "Subject PR-AUC"),
            ]:
                xs, ys, errs = [], [], []
                for regime, k in few_regimes:
                    match = _filter("linear_probe", regime, model=model, combo=combo)
                    if match and match[0].get(metric) is not None:
                        xs.append(k)
                        ys.append(match[0][metric])
                        errs.append(match[0].get(std_key) or 0.0)
                if len(xs) < 2:
                    continue
                ax.plot(xs, ys, marker="o", label=model, color=color)
                ax.fill_between(xs,
                                [y - e for y, e in zip(ys, errs)],
                                [y + e for y, e in zip(ys, errs)],
                                alpha=0.15, color=color)
            plotted = True
        if plotted:
            for ax, ylabel in [(ax_roc, "Subject ROC-AUC"), (ax_pr, "Subject PR-AUC")]:
                ax.set_xscale("log")
                ax.set_xticks([1, 3, 5, 10, 40])
                ax.set_xticklabels(["1", "3", "5", "10", "full"])
                ax.set_xlabel("N labelled subjects per class")
                ax.set_ylabel(ylabel)
                ax.set_ylim(0, 1.05)
                ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
                ax.legend()
            fig.suptitle(f"Few-shot curve ({combo})  ±1 SD")
            fig.tight_layout()
            _wandb.log({f"few_shot_curve/{combo}": _fig_to_wandb(fig)})
        else:
            plt.close(fig)

    # 4. Probe vs finetune delta bar chart with error bars (ROC-AUC + PR-AUC)
    delta_entries = []
    for model in models:
        for combo in combos:
            probe = _filter("linear_probe", "full", model=model, combo=combo)
            ft    = _filter("finetune",     "full", model=model, combo=combo)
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
    if delta_entries:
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
            ax.set_title(f"Finetune − Probe: {title}  ±propagated SD")
        fig.tight_layout()
        _wandb.log({"probe_vs_finetune_delta": _fig_to_wandb(fig)})

    # 5. ROC and PR curves per model (full-shot, both eval types) with chance line
    from sklearn.metrics import roc_curve as _roc_sk
    from sklearn.metrics import precision_recall_curve as _prc_sk
    from sklearn.metrics import auc as _auc_fn
    for eval_type in ("linear_probe", "finetune"):
        items = sorted(
            [(m, oof) for (m, c, et, r), oof in _wb_curve_data.items()
             if et == eval_type and r == "full"],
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
        ax_roc.set_title(f"ROC Curves — {eval_type} (full-shot)")
        ax_roc.legend(fontsize=7, loc="lower right")
        ax_roc.set_aspect("equal")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"PR Curves — {eval_type} (full-shot)")
        ax_pr.legend(fontsize=7, loc="upper right")
        ax_pr.set_xlim(-0.02, 1.02)
        ax_pr.set_ylim(-0.02, 1.02)
        fig.tight_layout()
        _wandb.log({f"roc_pr_curves/{eval_type}": _fig_to_wandb(fig)})

    # 6. Per-subject score distribution — strip plot + filterable table
    for eval_type in ("linear_probe", "finetune"):
        items = sorted(
            [(m, oof) for (m, c, et, r), oof in _wb_curve_data.items()
             if et == eval_type and r == "full"],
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
            f"Per-subject score distribution — {eval_type}  (each dot = 1 subject, "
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

    # Reliability diagrams — one subplot per model, probe and finetune overlaid
    full_models = sorted({m for (m, c, et, r) in _wb_curve_data if r == "full"})
    if full_models:
        n = len(full_models)
        fig, axes = plt.subplots(1, n, figsize=(max(6, n * 3.5), 4), sharey=True)
        if n == 1:
            axes = [axes]
        for ax, model in zip(axes, full_models):
            ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect")
            for eval_type, color, ls in [
                ("linear_probe", "#4C72B0", "-"),
                ("finetune",     "#DD8452", "--"),
            ]:
                oof = _wb_curve_data.get((model, "all", eval_type, "full"))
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

    # ECE bar chart — probe vs finetune grouped bars per model
    ece_data = {}
    for r in rows:
        if r.get("regime") != "full" or r.get("subject_ece") is None:
            continue
        ece_data.setdefault(r["model"], {})[r["eval_type"]] = r["subject_ece"]
    if ece_data:
        ece_models = sorted(ece_data)
        x = np.arange(len(ece_models))
        width = 0.35
        fig, ax = plt.subplots(figsize=(max(5, len(ece_models) * 1.8), 4))
        for offset, (et, color, label) in enumerate([
            ("linear_probe", "#4C72B0", "linear probe"),
            ("finetune",     "#DD8452", "finetune"),
        ]):
            vals = [ece_data[m].get(et) or 0.0 for m in ece_models]
            ax.bar(x + (offset - 0.5) * width, vals, width,
                   label=label, color=color, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(ece_models, rotation=30, ha="right")
        ax.set_ylabel("ECE  (lower = better calibrated)")
        ax.set_title("Expected Calibration Error — probe vs finetune  (full-shot)")
        ax.legend()
        fig.tight_layout()
        _wandb.log({"calibration/ece_comparison": _fig_to_wandb(fig)})

    # 9. Epoch loss table (train + val metrics, best epoch flagged)
    if epoch_rows:
        ep_cols = ["model", "combo", "regime", "fold", "epoch",
                   "train_loss", "val_loss", "val_auc", "is_best"]
        ep_table = _wandb.Table(
            columns=ep_cols,
            data=[[r.get(c) for c in ep_cols] for r in epoch_rows],
        )
        _wandb.log({"epoch_loss_table": ep_table})

    # 10. Post-run epoch curve figure: train loss + val loss + val AUC per fold,
    #     best epoch marked with a vertical line per fold.
    if epoch_rows:
        import pandas as pd
        ep_df = pd.DataFrame(epoch_rows)
        has_val = "val_loss" in ep_df.columns and ep_df["val_loss"].notna().any()
        for (model, combo, regime), grp in ep_df.groupby(["model", "combo", "regime"]):
            folds = sorted(grp["fold"].unique())
            n_rows = 2 if has_val else 1
            fig, axes = plt.subplots(n_rows, 1, figsize=(9, 4 * n_rows), sharex=True)
            if n_rows == 1:
                axes = [axes]
            colors = plt.cm.tab10(np.linspace(0, 0.9, len(folds)))
            for fold_i, color in zip(folds, colors):
                fold_grp = grp[grp["fold"] == fold_i].sort_values("epoch")
                eps = fold_grp["epoch"].values + 1
                axes[0].plot(eps, fold_grp["train_loss"].values,
                             color=color, lw=1.5, label=f"fold {fold_i} train")
                if has_val and "val_loss" in fold_grp.columns:
                    vl = fold_grp["val_loss"].values
                    if not np.all(np.isnan(vl.astype(float))):
                        axes[0].plot(eps, vl, color=color, lw=1.5,
                                     linestyle="--", label=f"fold {fold_i} val")
                        if n_rows > 1 and "val_auc" in fold_grp.columns:
                            va = fold_grp["val_auc"].values
                            if not np.all(np.isnan(va.astype(float))):
                                axes[1].plot(eps, va, color=color, lw=1.5,
                                             label=f"fold {fold_i}")
                        # mark best epoch
                        best_mask = fold_grp["is_best"].values
                        if best_mask is not None and np.any(best_mask):
                            best_ep = int(fold_grp.loc[fold_grp["is_best"] == True, "epoch"].iloc[0]) + 1
                            for ax in axes:
                                ax.axvline(best_ep, color=color, linestyle=":",
                                           linewidth=0.9, alpha=0.7)

            axes[0].set_ylabel("Loss")
            axes[0].set_title(
                f"Epoch curves — {model} / {combo} / {regime}\n"
                "(solid=train, dashed=val; dotted=best epoch per fold)")
            axes[0].legend(fontsize=6, ncol=2)
            if n_rows > 1:
                axes[1].set_ylabel("Val AUC")
                axes[1].set_ylim(0, 1.05)
                axes[1].legend(fontsize=6, ncol=2)
            axes[-1].set_xlabel("Epoch")
            fig.tight_layout()
            chart_key = f"epoch_curves/{model}/{combo}/{regime}"
            _wandb.log({chart_key: _fig_to_wandb(fig)})


def main():
    global _wandb
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__),
                                                     "config.yaml"))
    ap.add_argument("--models", nargs="+",
                    default=["sslwearables", "moment", "unimts", "imagebind"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--unimts_repo", default="benchmarking/external/UniMTS")
    ap.add_argument("--unimts_ckpt",
                    default="benchmarking/external/UniMTS/checkpoint/UniMTS.pth")
    ap.add_argument("--output", default="benchmarking/results")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    ap.add_argument("--wandb_project", default="IMUBFM", help="W&B project name")
    ap.add_argument("--wandb_run", default=None, help="W&B run name (auto-generated if omitted)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.wandb:
        import wandb
        _wandb = wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run,
            config={
                # run identity
                "models":            args.models,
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