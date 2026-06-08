"""Zero-shot evaluation (Section 4.2, Fig. 3 left).

Encodes every label name once, then scores each test window against the label
embeddings and predicts the argmax. No gradient updates are involved.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from ..data import DownstreamHARDataset
from ..models import IMUBFM
from ..utils import evaluate_scores


@torch.no_grad()
def zero_shot_eval(
    model: IMUBFM,
    dataset: DownstreamHARDataset,
    loader: DataLoader,
    device: torch.device,
    prompt_template: str = "a person is {}",
) -> dict[str, float]:
    model.to(device).eval()

    prompts = dataset.label_prompts(prompt_template)
    text_embed = model.encode_text(prompts)                  # (num_classes, D)

    all_scores, all_labels = [], []
    for batch in loader:
        signal = batch["signal"].to(device)
        g = model.encode_signal(signal)                      # (N, D)
        scores = g @ text_embed.t()                          # (N, num_classes)
        all_scores.append(scores.cpu())
        all_labels.append(batch["label"])

    scores = torch.cat(all_scores)
    labels = torch.cat(all_labels)
    return evaluate_scores(scores, labels, dataset.num_classes)
