"""Frozen-feature evaluation: subject-grouped stratified CV with a balanced
logistic-regression probe. Handles the three regimes' shared machinery:

  full-shot probe  -> few_shot_subjects=None
  few-shot probe   -> few_shot_subjects=k  (k labelled SUBJECTS per class)

Fine-tune and zero-shot live in the adapters; this is the cheap frozen path.
Standardization is fit on the training fold only (no leakage). Class weights
are balanced to handle the 20:40 control:patient ratio.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve as sklearn_roc_curve
from sklearn.preprocessing import StandardScaler


def _ece(y_true, y_prob_pos, n_bins=10) -> float:
    """Expected Calibration Error (uniform bin width, binary positive class)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob_pos >= lo) & (y_prob_pos < hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob_pos[mask].mean()))
    return round(ece, 4)

from .metrics import classification_metrics, aggregate_to_subject


def _subject_stratified_folds(subject, y, n_folds, seed):
    """Group by subject, stratify folds by each subject's (single) class."""
    rng = np.random.default_rng(seed)
    subj_label = {}
    for s, yy in zip(subject, y):
        subj_label.setdefault(s, int(yy))   # assumes 1 label/subject
    by_cls = {}
    for s, c in subj_label.items():
        by_cls.setdefault(c, []).append(s)
    fold_of = {}
    for c, subs in by_cls.items():
        subs = list(subs); rng.shuffle(subs)
        for i, s in enumerate(subs):
            fold_of[s] = i % n_folds
    subject = np.asarray(subject)
    idx = np.arange(len(subject))
    for f in range(n_folds):
        test_subj = {s for s, fo in fold_of.items() if fo == f}
        mask = np.array([s in test_subj for s in subject])
        yield idx[~mask], idx[mask]


def _few_shot_subset(train_idx, subject, y, k, seed):
    rng = np.random.default_rng(seed)
    subject = np.asarray(subject)
    keep_subj = set()
    for c in np.unique(y[train_idx]):
        subs = sorted({subject[i] for i in train_idx if y[i] == c})
        rng.shuffle(subs)
        keep_subj.update(subs[:k])
    return np.array([i for i in train_idx if subject[i] in keep_subj])


def run_probe(feats, y, subject, n_folds=10, seed=42,
              few_shot_subjects=None, subject_level=True):
    """feats: (N, D) frozen embeddings. Returns pooled out-of-fold metrics
    at window level, and subject level if subject_level=True."""
    feats = np.asarray(feats); y = np.asarray(y); subject = np.asarray(subject)
    oof_pred = np.full(len(y), -1)
    oof_prob = np.zeros((len(y), len(np.unique(y))))
    fold_subject_roc_aucs = []
    fold_subject_pr_aucs = []

    for tr, te in _subject_stratified_folds(subject, y, n_folds, seed):
        if few_shot_subjects is not None:
            tr = _few_shot_subset(tr, subject, y, few_shot_subjects, seed)
            if len(np.unique(y[tr])) < 2:
                continue
        sc = StandardScaler().fit(feats[tr])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(feats[tr]), y[tr])
        p = clf.predict_proba(sc.transform(feats[te]))
        oof_prob[te] = p
        oof_pred[te] = clf.classes_[p.argmax(1)]
        if subject_level:
            _, yt_f, yp_f, pr_f = aggregate_to_subject(subject[te], y[te], p)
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
            j = int(np.argmax(tpr - fpr))   # Youden's index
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