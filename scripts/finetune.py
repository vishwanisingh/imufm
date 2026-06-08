#!/usr/bin/env python
"""Fine-tune a pre-trained IMUBFM on a downstream benchmark.

Supports both few-shot (pass --shots K to subsample K windows per class) and
full-shot (omit --shots). Pass --random to skip loading pre-trained weights and
reproduce the "Random" baseline.

Example (few-shot, 5 samples/class):
    python scripts/finetune.py --ckpt checkpoints/IMUBFM_pretrained.pt \
        --train data/pamap2_train.pt --test data/pamap2_test.pt --shots 5
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from IMUBFM.data import DownstreamHARDataset, collate_downstream
from IMUBFM.engine import finetune, evaluate_finetuned, FineTuneConfig
from IMUBFM.models import IMUBFM
from IMUBFM.utils import get_device, load_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--shots", type=int, default=None, help="samples/class (few-shot)")
    p.add_argument("--random", action="store_true", help="Random baseline")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--embed-dim", type=int, default=512)
    p.add_argument("--in-channels", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--no-clip", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def subsample_few_shot(windows: list[dict], shots: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_class: dict[int, list[dict]] = defaultdict(list)
    for w in windows:
        by_class[int(w["label"])].append(w)
    selected = []
    for cls, items in by_class.items():
        rng.shuffle(items)
        selected.extend(items[:shots])
    return selected


def build_dataset(path: str, in_channels: int, shots, seed) -> DownstreamHARDataset:
    blob = torch.load(path, map_location="cpu")
    windows = blob["windows"]
    if shots is not None:
        windows = subsample_few_shot(windows, shots, seed)
    return DownstreamHARDataset(
        windows=windows,
        label_names=blob["label_names"],
        src_hz=blob["src_hz"],
        num_channels=in_channels,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    train_ds = build_dataset(args.train, args.in_channels, args.shots, args.seed)
    test_ds = build_dataset(args.test, args.in_channels, None, args.seed)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_downstream,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, collate_fn=collate_downstream
    )

    model = IMUBFM(
        in_channels=args.in_channels,
        embed_dim=args.embed_dim,
        text_kwargs={"backbone": None if args.no_clip else "clip"},
    )
    if not args.random and args.ckpt:
        state = load_checkpoint(args.ckpt)
        model.load_state_dict(state["model"])

    cfg = FineTuneConfig(epochs=args.epochs, lr=args.lr)
    ft_model = finetune(model, train_ds, train_loader, cfg, device, args.embed_dim)

    metrics = evaluate_finetuned(ft_model, test_ds, test_loader, device)
    tag = "Random" if args.random else "IMUBFM"
    shots = "full" if args.shots is None else f"{args.shots}-shot"
    print(f"{tag} ({shots}) results:")
    for k, v in metrics.items():
        print(f"  {k}: {v*100:.1f}")


if __name__ == "__main__":
    main()
