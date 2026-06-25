"""Fine-tuning evaluation: same subject-grouped CV as the probe, but each
fold resets the encoder to pretrained weights, attaches a linear head, and
trains end-to-end before evaluating on the held-out fold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve as sklearn_roc_curve

from .metrics import classification_metrics, aggregate_to_subject
from .probe import _ece, _few_shot_subset, _subject_stratified_folds


def run_finetune(adapter, X, y, subject, n_folds=10, seed=42,
                 few_shot_subjects=None, subject_level=True,
                 n_epochs=20, lr=1e-4, batch_size=32,
                 epoch_log_fn=None):
    """Mirror of run_probe but fine-tunes the encoder per fold.

    adapter must implement _prep_numpy / _encode_tensor (and have _orig_state
    saved by load()). Each fold starts from the original pretrained weights.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    subject = np.asarray(subject)
    n_classes = len(np.unique(y))

    oof_pred = np.full(len(y), -1)
    oof_prob = np.zeros((len(y), n_classes))
    fold_subject_roc_aucs = []
    fold_subject_pr_aucs = []

    for fold_i, (tr, te) in enumerate(_subject_stratified_folds(subject, y, n_folds, seed)):
        if few_shot_subjects is not None:
            tr = _few_shot_subset(tr, subject, y, few_shot_subjects, seed)
            if len(np.unique(y[tr])) < 2:
                continue

        shot_label = f"few{few_shot_subjects}" if few_shot_subjects else "full"
        print(f"  [finetune {shot_label}] fold {fold_i+1}/{n_folds}  "
              f"train={len(tr)} test={len(te)}")
        fold_epoch_fn = (
            (lambda ep, metrics, fi=fold_i: epoch_log_fn(fi, ep, metrics))
            if epoch_log_fn is not None else None
        )
        adapter.fit_finetune(X[tr], y[tr], seed=seed,
                             n_epochs=n_epochs, lr=lr, batch_size=batch_size,
                             epoch_log_fn=fold_epoch_fn,
                             X_val=X[te], y_val=y[te])
        prob = adapter.predict_proba(X[te], batch_size=batch_size)
        oof_prob[te] = prob
        oof_pred[te] = prob.argmax(1)
        if subject_level:
            _, yt_f, yp_f, pr_f = aggregate_to_subject(subject[te], y[te], prob)
            if len(np.unique(yt_f)) >= 2:
                m = classification_metrics(yt_f, yp_f, pr_f)
                if "roc_auc" in m:
                    fold_subject_roc_aucs.append(m["roc_auc"])
                if "pr_auc" in m:
                    fold_subject_pr_aucs.append(m["pr_auc"])

    done = oof_pred >= 0
    res = {"window": classification_metrics(y[done], oof_pred[done], oof_prob[done])}
    if subject_level:
        _, yt, yp, pr = aggregate_to_subject(subject[done], y[done], oof_prob[done])
        res["subject"] = classification_metrics(yt, yp, pr)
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
    res["fold_subject_pr_aucs"] = fold_subject_pr_aucs
    return res
