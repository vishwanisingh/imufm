"""Evaluation metrics matching the UniMTS reporting (acc, macro-F1, R@2),
plus aggregation from window-level predictions to a subject-level decision.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             f1_score, roc_auc_score)


def classification_metrics(y_true, y_pred, y_prob=None, classes=None) -> dict:
    """classes: label value at each column of y_prob (e.g. clf.classes_ /
    adapter._classes). Required whenever y_prob has >2 columns -- the
    columns are positional, not label-valued, so top-k retrieval needs this
    mapping back to real label values (see retrieval_at_k)."""
    y_true = np.asarray(y_true)
    out = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        n_cls = y_prob.shape[1] if y_prob.ndim == 2 else 2
        if n_cls > 2:
            out["r_at_2"] = float(retrieval_at_k(y_true, y_prob, classes, k=2))
        elif len(np.unique(y_true)) == 2:
            # binary patient/control: discrimination strength (PR-AUC for imbalance)
            pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            try:
                out["roc_auc"] = float(roc_auc_score(y_true, pos))
                out["pr_auc"] = float(average_precision_score(y_true, pos))
            except ValueError:
                pass
    return out


def retrieval_at_k(y_true, y_prob, classes, k=2) -> float:
    """Fraction of samples whose true label is among the top-k predicted.

    y_prob's columns are positional (column j is the j-th class seen during
    fitting, not label value j) -- e.g. for task labels 1..6, column 0 is
    label 1. `classes` (clf.classes_ / adapter._classes) maps column index
    back to the real label value before comparing against y_true.
    """
    y_prob = np.asarray(y_prob)
    classes = np.asarray(classes)
    if y_prob.ndim == 1 or y_prob.shape[1] < k:
        return float("nan")
    topk_idx = np.argsort(-y_prob, axis=1)[:, :k]
    topk_labels = classes[topk_idx]
    return float(np.mean([yt in row for yt, row in zip(y_true, topk_labels)]))


def aggregate_to_subject(subject, y_true_win, y_prob_win):
    """Average per-window class probabilities within each subject -> one
    decision per subject. Use for the patient/control target (one label
    per subject). Returns (subjects, y_true_subj, y_pred_subj, prob_subj).
    """
    subject = np.asarray(subject)
    y_true_win = np.asarray(y_true_win)
    y_prob_win = np.asarray(y_prob_win)
    subs = np.unique(subject)
    yt, yp, probs = [], [], []
    for s in subs:
        m = subject == s
        p = y_prob_win[m].mean(axis=0)
        probs.append(p)
        yp.append(int(np.argmax(p)))
        yt.append(int(np.bincount(y_true_win[m]).argmax()))  # subject's label
    return subs, np.array(yt), np.array(yp), np.array(probs)