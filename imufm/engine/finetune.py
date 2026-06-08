"""Fine-tuning engine (Section 3.3.3, Eq. 12; Sections 4.3-4.4).

Used for both few-shot and full-shot settings. The text encoder is discarded;
the graph encoder is kept (optionally from a pre-trained checkpoint) and a linear
classifier is trained on top with cross-entropy. The same code path covers the
"Random" baseline by simply passing a freshly-initialized IMUBFM.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data import DownstreamHARDataset
from ..models import IMUBFM, FineTuneModel
from ..utils import AverageMeter, evaluate_scores


@dataclass
class FineTuneConfig:
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-4
    freeze_encoder: bool = False
    log_every: int = 20


def finetune(
    pretrained: IMUBFM,
    train_dataset: DownstreamHARDataset,
    train_loader: DataLoader,
    config: FineTuneConfig,
    device: torch.device,
    embed_dim: int = 512,
) -> FineTuneModel:
    model = FineTuneModel(pretrained, train_dataset.num_classes, embed_dim).to(device)

    if config.freeze_encoder:
        for p in model.graph_encoder.parameters():
            p.requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.Adam(params, lr=config.lr, weight_decay=config.weight_decay)

    model.train()
    for epoch in range(config.epochs):
        meter = AverageMeter()
        for step, batch in enumerate(train_loader):
            signal = batch["signal"].to(device)
            labels = batch["label"].to(device)

            logits = model(signal)
            loss = F.cross_entropy(logits, labels)

            optim.zero_grad()
            loss.backward()
            optim.step()

            meter.update(loss.item(), n=signal.size(0))
            if step % config.log_every == 0:
                print(f"[finetune] epoch {epoch} step {step} loss {loss.item():.4f}")
    return model


@torch.no_grad()
def evaluate_finetuned(
    model: FineTuneModel,
    dataset: DownstreamHARDataset,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.to(device).eval()
    all_logits, all_labels = [], []
    for batch in loader:
        signal = batch["signal"].to(device)
        all_logits.append(model(signal).cpu())
        all_labels.append(batch["label"])
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    return evaluate_scores(logits, labels, dataset.num_classes)
