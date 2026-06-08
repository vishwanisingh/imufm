"""Text encoder (Section 3.3.2).

Activity descriptions are encoded with the CLIP text tower, initialized from its
pre-trained weights, and projected into the shared embedding space. We wrap the
``open_clip`` / OpenAI CLIP API behind a thin interface so the rest of the code
only needs ``encode(list_of_strings) -> (N, embed_dim)``.

If CLIP is unavailable (e.g. offline unit tests), pass ``backbone=None`` to fall
back to a small hashing-based bag-of-tokens encoder that has the right output
shape but no pretrained semantics — useful only for smoke tests.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int = 512,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "openai",
        freeze: bool = False,
        backbone: str | None = "clip",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self._mode = backbone

        if backbone == "clip":
            self._init_clip(clip_model_name, clip_pretrained)
        else:
            self._init_fallback()

        if freeze:
            self.freeze()

    # ---- CLIP backbone -------------------------------------------------
    def _init_clip(self, model_name: str, pretrained: str) -> None:
        try:
            import open_clip
        except ImportError as exc:  # pragma: no cover - exercised only offline
            raise ImportError(
                "open_clip is required for the CLIP text backbone. "
                "Install via `pip install open_clip_torch`, or construct "
                "TextEncoder(backbone=None) for the fallback encoder."
            ) from exc

        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.clip = model
        clip_dim = model.text_projection.shape[1]
        self.proj = (
            nn.Identity() if clip_dim == self.embed_dim
            else nn.Linear(clip_dim, self.embed_dim)
        )

    # ---- offline fallback ---------------------------------------------
    def _init_fallback(self, vocab: int = 4096) -> None:
        self.tokenizer = None
        self.clip = None
        self._vocab = vocab
        self.embedding = nn.EmbeddingBag(vocab, self.embed_dim, mode="mean")
        self.proj = nn.Identity()

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, texts: list[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        if self._mode == "clip":
            tokens = self.tokenizer(texts).to(device)
            feats = self.clip.encode_text(tokens)
            return self.proj(feats)
        return self._fallback_encode(texts, device)

    def _fallback_encode(self, texts: list[str], device) -> torch.Tensor:
        idx, offsets, cursor = [], [], 0
        for t in texts:
            offsets.append(cursor)
            toks = [hash(w) % self._vocab for w in t.lower().split()] or [0]
            idx.extend(toks)
            cursor += len(toks)
        idx_t = torch.tensor(idx, dtype=torch.long, device=device)
        off_t = torch.tensor(offsets, dtype=torch.long, device=device)
        return self.embedding(idx_t, off_t)
