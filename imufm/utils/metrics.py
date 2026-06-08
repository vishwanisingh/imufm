"""Evaluation metrics (Section 4.1): accuracy, macro-F1, and R@2.

All functions take integer-labeled tensors and return Python floats so they can
be logged directly. ``r_at_k`` works on the per-class similarity / score matrix
used in zero-shot retrieval.
"""

from __future__ import annotations

import torch


def accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    return (preds == labels).float().mean().item()


def macro_f1(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """Unweighted mean of per-class F1 scores."""
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum().item()
        fp = ((preds == c) & (labels != c)).sum().item()
        fn = ((preds != c) & (labels == c)).sum().item()
        if tp + fp == 0 or tp + fn == 0:
            f1s.append(0.0)
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        if precision + recall == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * precision * recall / (precision + recall))
    return sum(f1s) / max(len(f1s), 1)


def r_at_k(scores: torch.Tensor, labels: torch.Tensor, k: int = 2) -> float:
    """Top-k retrieval: fraction of samples whose true class is in the top k."""
    topk = scores.topk(k, dim=-1).indices                 # (N, k)
    hits = (topk == labels.unsqueeze(-1)).any(dim=-1)
    return hits.float().mean().item()


def evaluate_scores(
    scores: torch.Tensor, labels: torch.Tensor, num_classes: int
) -> dict[str, float]:
    """Compute all three reported metrics from a score matrix."""
    preds = scores.argmax(dim=-1)
    return {
        "accuracy": accuracy(preds, labels),
        "macro_f1": macro_f1(preds, labels, num_classes),
        "r@2": r_at_k(scores, labels, k=2),
    }
