#!/usr/bin/env python
"""Zero-shot evaluation of a pre-trained IMUBFM on a downstream benchmark.

This script is data-format agnostic: it expects a prepared benchmark saved as a
torch file containing ``{"windows": [...], "label_names": [...], "src_hz": float}``.
See ``IMUBFM.data.DownstreamHARDataset`` for the ``windows`` schema.

Example:
    python scripts/zero_shot_eval.py --ckpt checkpoints/IMUBFM_pretrained.pt \
        --benchmark data/pamap2.pt
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from IMUBFM.data import DownstreamHARDataset, collate_downstream
from IMUBFM.engine import zero_shot_eval
from IMUBFM.models import IMUBFM
from IMUBFM.utils import get_device, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--benchmark", required=True, help="prepared benchmark .pt file")
    p.add_argument("--embed-dim", type=int, default=512)
    p.add_argument("--in-channels", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--prompt", default="a person is {}")
    p.add_argument("--no-clip", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()

    blob = torch.load(args.benchmark, map_location="cpu")
    dataset = DownstreamHARDataset(
        windows=blob["windows"],
        label_names=blob["label_names"],
        src_hz=blob["src_hz"],
        num_channels=args.in_channels,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, collate_fn=collate_downstream
    )

    model = IMUBFM(
        in_channels=args.in_channels,
        embed_dim=args.embed_dim,
        text_kwargs={"backbone": None if args.no_clip else "clip"},
    )
    state = load_checkpoint(args.ckpt)
    model.load_state_dict(state["model"])

    metrics = zero_shot_eval(model, dataset, loader, device, args.prompt)
    print("Zero-shot results:")
    for k, v in metrics.items():
        print(f"  {k}: {v*100:.1f}")


if __name__ == "__main__":
    main()
