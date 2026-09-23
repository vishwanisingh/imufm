"""Turn variable-length per-subject records into a windowed, splittable dataset.

Key guarantees:
  * Windows are cut at the native sampling rate; per-model resampling happens
    later inside each adapter.
  * Splits are grouped by SUBJECT and stratified by GROUP, so no subject's
    windows ever straddle the train/test boundary (prevents clinical leakage).
  * Normalization statistics are fit on TRAIN windows only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import Record


@dataclass
class WindowSet:
    X: np.ndarray            # (N, L, C) windows
    y: np.ndarray            # (N,) group label
    subject: np.ndarray      # (N,) subject id (str)
    task: np.ndarray         # (N,) task id (int)
    rate_hz: float
    channel_names: list | None = None


def make_windows(records: list[Record], cfg: dict) -> WindowSet:
    rate = float(cfg["signal"]["native_rate_hz"])
    w = cfg["windowing"]
    L = int(round(w["length_s"] * rate))
    S = int(round(w["stride_s"] * rate))
    drop_partial = w.get("drop_last_partial", True)

    Xs, ys, subs, tasks = [], [], [], []
    dropped = []
    per_subject_counts: dict[str, int] = {}

    for r in records:
        T = r.signals.shape[0]
        if T < L:
            if not drop_partial:
                pad = np.zeros((L - T, r.signals.shape[1]), dtype=r.signals.dtype)
                win = np.vstack([r.signals, pad])
                _append(Xs, ys, subs, tasks, win, r)
                per_subject_counts[r.subject] = per_subject_counts.get(r.subject, 0) + 1
            else:
                dropped.append((r.subject, r.task, T))
            continue
        for start in range(0, T - L + 1, S):
            win = r.signals[start:start + L]
            _append(Xs, ys, subs, tasks, win, r)
            per_subject_counts[r.subject] = per_subject_counts.get(r.subject, 0) + 1

    X = np.asarray(Xs, dtype=np.float32)
    ws = WindowSet(
        X=X,
        y=np.asarray(ys, dtype=np.int64),
        subject=np.asarray(subs),
        task=np.asarray(tasks, dtype=np.int64),
        rate_hz=rate,
        channel_names=cfg["signal"].get("channel_names"),
    )
    minw = cfg["windowing"].get("min_windows_per_subject", 1)
    thin = [s for s, n in per_subject_counts.items() if n < minw]
    print(f"[windows] X={X.shape}  (L={L}, stride={S})  "
          f"pos={int(ws.y.sum())} neg={int((ws.y == 0).sum())}")
    if dropped:
        print(f"[windows] dropped {len(dropped)} short records "
              f"(len < {L}); first few: {dropped[:3]}")
    if thin:
        print(f"[windows] subjects below min_windows_per_subject: {thin}")
    return ws


def _append(Xs, ys, subs, tasks, win, r: Record):
    Xs.append(win)
    ys.append(r.group)
    subs.append(r.subject)
    tasks.append(r.task)


# ---------------------------------------------------------------- splitting

def subject_group_folds(ws: WindowSet, n_folds: int, seed: int):
    """Yield (train_idx, test_idx) folds. Subjects (not windows) are the unit;
    folds are stratified so each holds a similar control:patient subject ratio.
    """
    rng = np.random.default_rng(seed)
    # one (subject -> group) mapping
    subj_to_grp: dict[str, int] = {}
    for s, g in zip(ws.subject, ws.y):
        subj_to_grp[s] = int(g)

    by_grp: dict[int, list[str]] = {}
    for s, g in subj_to_grp.items():
        by_grp.setdefault(g, []).append(s)

    # assign each group's subjects round-robin into folds after shuffling
    fold_of: dict[str, int] = {}
    for g, subs in by_grp.items():
        subs = list(subs)
        rng.shuffle(subs)
        for i, s in enumerate(subs):
            fold_of[s] = i % n_folds

    all_idx = np.arange(len(ws.subject))
    for f in range(n_folds):
        test_subj = {s for s, fo in fold_of.items() if fo == f}
        test_mask = np.array([s in test_subj for s in ws.subject])
        yield all_idx[~test_mask], all_idx[test_mask]


def subject_group_holdout(ws: WindowSet, test_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    subj_to_grp = {s: int(g) for s, g in zip(ws.subject, ws.y)}
    test_subj = set()
    for g in set(subj_to_grp.values()):
        subs = [s for s, gg in subj_to_grp.items() if gg == g]
        rng.shuffle(subs)
        k = max(1, int(round(len(subs) * test_frac)))
        test_subj.update(subs[:k])
    test_mask = np.array([s in test_subj for s in ws.subject])
    idx = np.arange(len(ws.subject))
    return idx[~test_mask], idx[test_mask]


# ---------------------------------------------------------------- normalize

def fit_normalizer(X_train: np.ndarray, per_channel: bool = True):
    """Fit z-score stats on training windows only. X: (N, L, C)."""
    if per_channel:
        mu = X_train.mean(axis=(0, 1), keepdims=True)
        sd = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
    else:
        mu = X_train.mean(keepdims=True)
        sd = X_train.std(keepdims=True) + 1e-8
    return mu, sd


def apply_normalizer(X: np.ndarray, stats):
    mu, sd = stats
    return (X - mu) / sd