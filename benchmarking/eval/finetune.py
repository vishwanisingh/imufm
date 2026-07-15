"""Fine-tuning evaluation: same subject-grouped CV as the probe, but each
fold resets the encoder to pretrained weights, attaches a linear head, and
trains end-to-end before evaluating on the held-out fold.
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.metrics import roc_curve as sklearn_roc_curve

from .metrics import classification_metrics, aggregate_to_subject
from .probe import _ece, _few_shot_subset, _subject_stratified_folds


def _load_ft_checkpoint(ckpt_path):
    """Load per-fold progress for a (model, combo, eval_type, regime) run.

    Returns None if there's nothing to resume from (first attempt, or a
    write got cut short — a truncated/corrupt npz is treated as absent
    rather than crashing the run).
    """
    if ckpt_path is None or not os.path.exists(ckpt_path):
        return None
    try:
        with np.load(ckpt_path, allow_pickle=False) as data:
            state = {
                "completed_folds": set(data["completed_folds"].tolist()),
                "oof_pred": data["oof_pred"],
                "oof_prob": data["oof_prob"],
                "fold_subject_roc_aucs": data["fold_subject_roc_aucs"].tolist(),
                "fold_subject_pr_aucs": data["fold_subject_pr_aucs"].tolist(),
            }
            if "oof_feats" in data:
                state["oof_feats"] = data["oof_feats"]
        return state
    except Exception:
        return None


def _save_ft_checkpoint(ckpt_path, completed_folds, oof_pred, oof_prob,
                        fold_subject_roc_aucs, fold_subject_pr_aucs, oof_feats=None):
    """Persist fold progress so a killed job resumes instead of restarting.

    Written atomically (tmp file + rename) so a job killed mid-write leaves
    the previous checkpoint intact rather than a corrupt one.
    """
    if ckpt_path is None:
        return
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    payload = dict(
        completed_folds=np.array(sorted(completed_folds), dtype=np.int64),
        oof_pred=oof_pred, oof_prob=oof_prob,
        fold_subject_roc_aucs=np.array(fold_subject_roc_aucs, dtype=np.float64),
        fold_subject_pr_aucs=np.array(fold_subject_pr_aucs, dtype=np.float64),
    )
    if oof_feats is not None:
        payload["oof_feats"] = oof_feats
    tmp_path = ckpt_path + ".tmp.npz"
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, ckpt_path)


def _inner_val_split(train_idx, subject, y, val_frac=0.2, seed=42):
    """Carve a held-out inner validation set from training indices.

    Stratified by class so each class has representation in the val set.
    If any class has fewer than 2 subjects, returns (train_idx, empty) so
    the caller can skip inner-val monitoring (e.g. k=1 few-shot).
    """
    rng = np.random.default_rng(seed)
    subject = np.asarray(subject)
    train_subjs = sorted({subject[i] for i in train_idx})
    subj_label = {s: int(y[subject == s][0]) for s in train_subjs}
    by_cls: dict = {}
    for s, c in subj_label.items():
        by_cls.setdefault(c, []).append(s)
    if any(len(subs) < 2 for subs in by_cls.values()):
        return np.array(train_idx), np.array([], dtype=int)
    val_subjs: set = set()
    for c, subs in by_cls.items():
        subs = list(subs)
        rng.shuffle(subs)
        val_subjs.update(subs[: max(1, int(round(len(subs) * val_frac)))])
    tr_inner = np.array([i for i in train_idx if subject[i] not in val_subjs])
    val_inner = np.array([i for i in train_idx if subject[i] in val_subjs])
    return tr_inner, val_inner


def run_finetune(adapter, X, y, subject, n_folds=10, seed=42,
                 few_shot_subjects=None, subject_level=True,
                 n_epochs=20, lr=1e-4, batch_size=32,
                 epoch_log_fn=None,
                 group=None, few_shot_fr_group=None,
                 return_oof_feats=False,
                 finetune_mode="full", ckpt_path=None, patience=None):
    """Mirror of run_probe but fine-tunes the encoder per fold.

    For epoch monitoring an inner validation split (20 % of train subjects) is
    carved from the training fold so the val curves never touch the test fold.
    The best-epoch checkpoint (highest inner-val AUC) is restored before the
    final OOF prediction on the held-out test fold.

    ckpt_path: if set, each fold's OOF contribution is persisted here as it
        completes and reloaded on the next call — a full ft_full sweep on a
        large encoder can take many fold-lengths longer than one HPC walltime,
        and without this a killed job re-trains every fold from scratch.
    patience: forwarded to adapter.fit_finetune for early stopping.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    subject = np.asarray(subject)
    all_classes = np.unique(y)   # label value per oof_prob column, for retrieval_at_k
    n_classes = len(all_classes)

    oof_pred  = np.full(len(y), -1)
    oof_prob  = np.zeros((len(y), n_classes))
    oof_feats = None   # (N, D) lazily allocated when return_oof_feats=True
    fold_subject_roc_aucs = []
    fold_subject_pr_aucs  = []
    completed_folds = set()

    ckpt = _load_ft_checkpoint(ckpt_path)
    if ckpt is not None:
        completed_folds = ckpt["completed_folds"]
        oof_pred = ckpt["oof_pred"]
        oof_prob = ckpt["oof_prob"]
        fold_subject_roc_aucs = ckpt["fold_subject_roc_aucs"]
        fold_subject_pr_aucs = ckpt["fold_subject_pr_aucs"]
        if return_oof_feats and "oof_feats" in ckpt:
            oof_feats = ckpt["oof_feats"]
        print(f"  [finetune] resuming from checkpoint: "
              f"{len(completed_folds)}/{n_folds} fold(s) already done")

    for fold_i, (tr, te) in enumerate(_subject_stratified_folds(subject, y, n_folds, seed)):
        if fold_i in completed_folds:
            continue
        if few_shot_subjects is not None:
            tr = _few_shot_subset(tr, subject, y, few_shot_subjects, seed,
                                  group=group, from_group=few_shot_fr_group)
            if len(np.unique(y[tr])) < 2:
                continue

        # Carve inner val from training fold for honest epoch monitoring.
        # OOF eval always uses the full outer test fold (te).
        tr_inner, val_inner = _inner_val_split(tr, subject, y, val_frac=0.2, seed=seed)
        has_inner_val = (len(val_inner) >= 2 and len(np.unique(y[val_inner])) >= 2)
        if not has_inner_val:
            tr_inner = tr  # fall back to full training fold

        shot_label = f"few{few_shot_subjects}" if few_shot_subjects else "full"
        print(f"  [finetune {shot_label}] fold {fold_i+1}/{n_folds}  "
              f"train={len(tr_inner)}"
              + (f" val={len(val_inner)}" if has_inner_val else "")
              + f" test={len(te)}")
        fold_epoch_fn = (
            (lambda ep, metrics, fi=fold_i: epoch_log_fn(fi, ep, metrics))
            if epoch_log_fn is not None else None
        )
        adapter.fit_finetune(X[tr_inner], y[tr_inner], seed=seed,
                             n_epochs=n_epochs, lr=lr, batch_size=batch_size,
                             epoch_log_fn=fold_epoch_fn,
                             X_val=X[val_inner] if has_inner_val else None,
                             y_val=y[val_inner] if has_inner_val else None,
                             mode=finetune_mode, patience=patience)
        prob = adapter.predict_proba(X[te], batch_size=batch_size)
        oof_prob[te] = prob
        oof_pred[te] = adapter._classes[prob.argmax(1)]
        if return_oof_feats:
            te_feats = adapter.extract_features(X[te])
            if oof_feats is None:
                oof_feats = np.zeros((len(y), te_feats.shape[1]), dtype=np.float32)
            oof_feats[te] = te_feats
        if subject_level:
            _, yt_f, yp_f, pr_f = aggregate_to_subject(subject[te], y[te], prob)
            if len(np.unique(yt_f)) >= 2:
                m = classification_metrics(yt_f, yp_f, pr_f, classes=all_classes)
                if "roc_auc" in m:
                    fold_subject_roc_aucs.append(m["roc_auc"])
                if "pr_auc" in m:
                    fold_subject_pr_aucs.append(m["pr_auc"])
        completed_folds.add(fold_i)
        _save_ft_checkpoint(ckpt_path, completed_folds, oof_pred, oof_prob,
                            fold_subject_roc_aucs, fold_subject_pr_aucs,
                            oof_feats=oof_feats)

    done = oof_pred >= 0
    res = {"window": classification_metrics(y[done], oof_pred[done], oof_prob[done],
                                            classes=all_classes)}
    if subject_level:
        _, yt, yp, pr = aggregate_to_subject(subject[done], y[done], oof_prob[done])
        res["subject"] = classification_metrics(yt, yp, pr, classes=all_classes)
        if len(np.unique(yt)) == 2:
            fpr, tpr, thresh = sklearn_roc_curve(yt, pr[:, 1])
            j = int(np.argmax(tpr - fpr))
            sens = float(tpr[j])
            spec = float(1 - fpr[j])
            res["subject"]["sensitivity"]   = round(sens, 4)
            res["subject"]["specificity"]   = round(spec, 4)
            res["subject"]["balanced_acc"]  = round((sens + spec) / 2, 4)
            res["subject"]["opt_threshold"] = round(float(thresh[j]), 4)
            res["subject"]["ece"]           = _ece(yt, pr[:, 1])
            res["subject_oof"] = {"y_true": yt.tolist(), "y_prob": pr.tolist()}
    res["n_eval"] = int(done.sum())
    res["fold_subject_roc_aucs"] = fold_subject_roc_aucs
    res["fold_subject_pr_aucs"]  = fold_subject_pr_aucs
    if return_oof_feats and oof_feats is not None:
        res["oof_feats"] = oof_feats   # full array; caller uses done mask
        res["oof_done"]  = done
    return res
