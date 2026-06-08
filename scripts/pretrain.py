#!/usr/bin/env python
"""Pre-train IMUBFM on simulated HumanML3D motion time series.

Example:
    python scripts/pretrain.py --root data/humanml3d --epochs 50 --batch-size 64
"""

from __future__ import annotations

import argparse

from torch.utils.data import DataLoader

from imufm.augment import TextAugmenter
from imufm.data import HumanML3DDataset, collate_pretrain
from imufm.engine import pretrain, PretrainConfig
from imufm.models import IMUBFM
from imufm.physics import PhysicsConfig
from imufm.utils import set_seed, get_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/humanml3d", help="prepared HumanML3D dir")
    p.add_argument("--paraphrase-cache", default=None)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--embed-dim", type=int, default=512)
    p.add_argument("--in-channels", type=int, default=6)
    p.add_argument("--no-clip", action="store_true", help="use fallback text encoder")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--ckpt", default="checkpoints/IMUBFM_pretrained.pt")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    augmenter = (
        TextAugmenter(cache_path=args.paraphrase_cache, k=3)
        if args.paraphrase_cache
        else None
    )

    dataset = HumanML3DDataset(
        root=args.root,
        physics_config=PhysicsConfig(fps=20.0),
        rotation_augment=True,
        text_augmenter=augmenter,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_pretrain,
        drop_last=True,
    )

    model = IMUBFM(
        in_channels=args.in_channels,
        embed_dim=args.embed_dim,
        text_kwargs={"backbone": None if args.no_clip else "clip"},
    )
    print(f"graph encoder params: {model.graph_encoder.num_parameters()/1e6:.2f}M")

    cfg = PretrainConfig(epochs=args.epochs, lr=args.lr, ckpt_path=args.ckpt)
    pretrain(model, loader, cfg, device)


if __name__ == "__main__":
    main()
