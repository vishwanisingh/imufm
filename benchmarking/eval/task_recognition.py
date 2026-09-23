"""Task-recognition transfer probe (Phase 2).

Protocol
--------
1. Split healthy-control subjects randomly into a train half and a held-out
   test half (subject-disjoint by construction).
2. Fit a single linear probe on the train-half windows.
3. Evaluate on held-out-healthy windows  → baseline accuracy
   Evaluate on all-patient windows       → transfer accuracy
4. acc_gap = baseline − transfer, averaged over n_seeds random splits.

Interpretation
--------------
If the frozen representation is population-invariant, a probe trained purely
on healthy movement should classify patient movement about equally well.
A large positive gap is evidence that the representation does NOT transfer
cleanly to clinical movement - the frozen features carry a healthy-vs-patient
confound that the probe cannot overcome.

Using a linear probe (not a fine-tuned head) deliberately measures the quality
of the frozen representation, not the capacity of the downstream head.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .metrics import classification_metrics


def run_transfer_probe(
    feats:      np.ndarray,
    y_task:     np.ndarray,
    y_group:    np.ndarray,
    subject:    np.ndarray,
    train_frac: float = 0.5,
    seed:       int   = 42,
    n_seeds:    int   = 5,
) -> dict:
    """Train a linear probe on a random subset of healthy subjects, then
    evaluate on (a) the held-out healthy subjects and (b) all patients.

    Parameters
    ----------
    feats:      (N, D) frozen embeddings - same array you pass to run_probe.
    y_task:     (N,)  integer task labels (e.g. 1-6).
    y_group:    (N,)  group labels: 0 = healthy control, 1 = patient.
    subject:    (N,)  subject IDs (str or int).
    train_frac: fraction of healthy subjects used for training (default 0.5).
    seed:       base RNG seed; each of the n_seeds runs uses seed+s.
    n_seeds:    number of random healthy train/held-out splits to average.

    Returns
    -------
    Flat dict suitable for one CSV row:

      train_n_subjects, n_seeds_run,
      healthy_n_subjects, patient_n_subjects,
      healthy_acc,      healthy_acc_std,
      healthy_macro_f1, healthy_macro_f1_std,
      healthy_r_at_2,   healthy_r_at_2_std,      (if ≥2 classes)
      patient_acc,      patient_acc_std,
      patient_macro_f1, patient_macro_f1_std,
      patient_r_at_2,   patient_r_at_2_std,
      acc_gap,          acc_gap_std               (healthy_acc − patient_acc)

    Returns {} if there are not enough healthy subjects to split.
    """
    feats   = np.asarray(feats,   dtype=np.float32)
    y_task  = np.asarray(y_task)
    y_group = np.asarray(y_group)
    subject = np.asarray(subject)

    healthy_subjects = np.unique(subject[y_group == 0])
    patient_mask     = y_group == 1

    if len(healthy_subjects) < 2:
        return {}

    n_train = max(1, int(round(len(healthy_subjects) * train_frac)))
    # always keep at least one subject for the held-out healthy set
    n_train = min(n_train, len(healthy_subjects) - 1)

    per_seed: list[dict] = []

    for s in range(n_seeds):
        rng            = np.random.default_rng(seed + s)
        perm           = rng.permutation(len(healthy_subjects))
        train_subjs    = set(healthy_subjects[perm[:n_train]])
        held_out_subjs = set(healthy_subjects[perm[n_train:]])

        train_mask   = np.array([subject[i] in train_subjs    for i in range(len(subject))])
        heldout_mask = np.array([subject[i] in held_out_subjs for i in range(len(subject))])

        if train_mask.sum() == 0 or heldout_mask.sum() == 0:
            continue
        # need all task classes present in training data
        if len(np.unique(y_task[train_mask])) < 2:
            continue

        sc  = StandardScaler().fit(feats[train_mask])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(feats[train_mask]), y_task[train_mask])

        def _eval(mask: np.ndarray) -> dict:
            if mask.sum() == 0:
                return {}
            prob = clf.predict_proba(sc.transform(feats[mask]))
            pred = clf.classes_[prob.argmax(1)]
            m = classification_metrics(y_task[mask], pred, prob, classes=clf.classes_)
            m["n_subjects"] = int(len(np.unique(subject[mask])))
            m["n_windows"]  = int(mask.sum())
            return m

        h = _eval(heldout_mask)
        p = _eval(patient_mask)
        if h and p:
            per_seed.append({
                "train_n_subjects": len(train_subjs),
                "healthy": h,
                "patient": p,
            })

    if not per_seed:
        return {}

    def _agg(grp: str, metric: str) -> tuple[float | None, float | None]:
        vals = [r[grp][metric] for r in per_seed if metric in r[grp]]
        if not vals:
            return None, None
        mean = float(np.mean(vals))
        std  = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return round(mean, 4), round(std, 4)

    out: dict = {
        "n_seeds_run":        len(per_seed),
        "train_n_subjects":   per_seed[0]["train_n_subjects"],
        "healthy_n_subjects": per_seed[0]["healthy"].get("n_subjects"),
        "patient_n_subjects": per_seed[0]["patient"].get("n_subjects"),
    }

    for grp in ("healthy", "patient"):
        for metric in ("acc", "macro_f1", "r_at_2"):
            mean, std = _agg(grp, metric)
            if mean is not None:
                out[f"{grp}_{metric}"]     = mean
                out[f"{grp}_{metric}_std"] = std

    # acc_gap computed per seed then averaged (correct uncertainty propagation)
    gaps = [
        r["healthy"]["acc"] - r["patient"]["acc"]
        for r in per_seed
        if "acc" in r["healthy"] and "acc" in r["patient"]
    ]
    if gaps:
        out["acc_gap"]     = round(float(np.mean(gaps)), 4)
        out["acc_gap_std"] = round(float(np.std(gaps, ddof=1)), 4) if len(gaps) > 1 else 0.0

    return out
