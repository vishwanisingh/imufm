"""Pre-training engine (Section 3.3.3).

Drives the contrastive alignment of simulated motion graphs and augmented text.
The DataLoader yields already-simulated, already-augmented signals (the heavy
lifting happens in ``HumanML3DDataset.__getitem__``), so this loop only handles
the forward/backward pass, optimization and logging.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from ..losses import clip_contrastive_loss
from ..models import IMUBFM
from ..utils import AverageMeter, save_checkpoint


@dataclass
class PretrainConfig:
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    log_every: int = 50
    ckpt_path: str = "checkpoints/IMUBFM_pretrained.pt"


def pretrain(
    model: IMUBFM,
    loader: DataLoader,
    config: PretrainConfig,
    device: torch.device,
) -> IMUBFM:
    model.to(device).train()
    optim = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    for epoch in range(config.epochs):
        meter = AverageMeter()
        for step, batch in enumerate(loader):
            signal = batch["signal"].to(device)
            texts = batch["text"]

            out = model(signal, texts)
            loss = clip_contrastive_loss(
                out["logits_per_signal"], out["logits_per_text"]
            )

            optim.zero_grad()
            loss.backward()
            if config.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optim.step()

            meter.update(loss.item(), n=signal.size(0))
            if step % config.log_every == 0:
                print(
                    f"[pretrain] epoch {epoch} step {step} "
                    f"loss {loss.item():.4f} (avg {meter.avg:.4f})"
                )

        save_checkpoint(
            {"model": model.state_dict(), "epoch": epoch}, config.ckpt_path
        )
        print(f"[pretrain] epoch {epoch} done | avg loss {meter.avg:.4f}")

    return model
