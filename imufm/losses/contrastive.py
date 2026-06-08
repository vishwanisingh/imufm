"""Contrastive objective (Section 3.3.3, Eq. 10).

The InfoNCE loss aligns each simulated motion sequence with its paired text
description while pushing apart non-matching pairs in the batch. We use the
symmetric CLIP formulation: the signal->text and text->signal cross-entropies
are averaged. The temperature ``gamma`` is folded into the model's learnable
``logit_scale`` (see ``IMUBFM.forward``), so the loss here just consumes logits.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def clip_contrastive_loss(
    logits_per_signal: torch.Tensor,
    logits_per_text: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric InfoNCE over a batch.

    Args:
        logits_per_signal: ``(B, B)`` similarity logits (already temperature
            scaled). Row ``i`` scores signal ``i`` against every text.
        logits_per_text: ``(B, B)``; defaults to the transpose.
    """
    if logits_per_text is None:
        logits_per_text = logits_per_signal.t()
    B = logits_per_signal.shape[0]
    targets = torch.arange(B, device=logits_per_signal.device)
    loss_s = F.cross_entropy(logits_per_signal, targets)
    loss_t = F.cross_entropy(logits_per_text, targets)
    return 0.5 * (loss_s + loss_t)
