"""IMUBFM model: aligns motion-graph and text embeddings (Section 3.3).

Bundles the graph encoder and the text encoder, exposes the CLIP-style logit
computation used for contrastive pre-training (Eqs. 10-11), and provides the two
downstream interfaces from Fig. 3:

  * ``zero_shot`` — score a batch of signals against a set of label prompts and
    return per-class similarities (no training).
  * ``FineTuneModel`` — freeze the text encoder, keep the graph encoder, and add
    a linear classifier trained with cross-entropy (Eq. 12).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_encoder import GraphEncoder
from .text_encoder import TextEncoder


class IMUBFM(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        embed_dim: int = 512,
        graph_kwargs: dict | None = None,
        text_kwargs: dict | None = None,
        init_logit_scale: float = 1 / 0.07,
    ):
        super().__init__()
        self.graph_encoder = GraphEncoder(
            in_channels=in_channels, embed_dim=embed_dim, **(graph_kwargs or {})
        )
        self.text_encoder = TextEncoder(embed_dim=embed_dim, **(text_kwargs or {}))
        # learnable temperature, initialized like CLIP (Section 4.1)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(init_logit_scale)))

    # ---- embeddings ----------------------------------------------------
    def encode_signal(self, signal: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.graph_encoder(signal), dim=-1)

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        return F.normalize(self.text_encoder(texts), dim=-1)

    # ---- contrastive logits (Eqs. 10-11) -------------------------------
    def forward(self, signal: torch.Tensor, texts: list[str]) -> dict:
        g = self.encode_signal(signal)
        t = self.encode_text(texts)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits_per_signal = scale * g @ t.t()
        return {
            "logits_per_signal": logits_per_signal,
            "logits_per_text": logits_per_signal.t(),
            "signal_embed": g,
            "text_embed": t,
        }

    # ---- zero-shot inference (Fig. 3 left) -----------------------------
    @torch.no_grad()
    def zero_shot(self, signal: torch.Tensor, label_prompts: list[str]) -> torch.Tensor:
        """Return ``(N, num_classes)`` similarity scores for label prompts."""
        g = self.encode_signal(signal)
        t = self.encode_text(label_prompts)
        return g @ t.t()


class FineTuneModel(nn.Module):
    """Frozen text encoder is dropped; graph encoder + linear head (Eq. 12)."""

    def __init__(self, pretrained: IMUBFM, num_classes: int, embed_dim: int = 512):
        super().__init__()
        self.graph_encoder = pretrained.graph_encoder
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        feats = self.graph_encoder(signal)
        return self.classifier(feats)
