"""HumanML3D-based pre-training dataset (Appendix A.1).

HumanML3D provides ~14.6k SMPL motion-skeleton sequences, each paired with ~3
free-text descriptions. We do **not** redistribute it here; this module expects
the data already on disk in a simple layout and turns each sequence into a
(simulated IMU tensor, text) training pair by running the physics engine and the
rotation-invariant augmentation.

Expected layout (one option; override ``load_sequence`` for other formats)::

    root/
      index.json          # list of {"id": str, "texts": [str, ...]}
      motions/<id>.npz     # arrays: positions (T,V,3), orientations (T,V,4)

Because the physics simulation and rotation augmentation are cheap relative to
the encoders, both run lazily inside ``__getitem__`` so every epoch sees fresh
random orientations.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..physics import PhysicsEngine, PhysicsConfig, RotationInvariantAugment
from .skeleton import NUM_JOINTS
from .transforms import sample_joint_mask


class HumanML3DDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        physics_config: PhysicsConfig | None = None,
        rotation_augment: bool = True,
        min_active_joints: int = 1,
        max_active_joints: int = 5,
        text_augmenter=None,
        seed: int | None = None,
    ):
        self.root = Path(root)
        self.engine = PhysicsEngine(physics_config)
        self.rot = RotationInvariantAugment() if rotation_augment else None
        self.min_active = min_active_joints
        self.max_active = max_active_joints
        self.text_augmenter = text_augmenter
        self._rng = random.Random(seed)

        index_path = self.root / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(
                f"{index_path} not found. Point `root` at a prepared HumanML3D "
                "directory (see module docstring for the expected layout)."
            )
        with open(index_path) as f:
            self.index = json.load(f)

    def __len__(self) -> int:
        return len(self.index)

    def load_sequence(self, entry: dict) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Load (positions, orientations, texts) for one motion. Override for
        custom on-disk formats."""
        data = np.load(self.root / "motions" / f"{entry['id']}.npz")
        positions = torch.from_numpy(data["positions"]).float()       # (T, V, 3)
        orientations = torch.from_numpy(data["orientations"]).float() # (T, V, 4)
        return positions, orientations, list(entry["texts"])

    def __getitem__(self, idx: int) -> dict:
        entry = self.index[idx]
        positions, orientations, texts = self.load_sequence(entry)

        sim = self.engine.simulate(positions, orientations)           # acc/gyro (T,V,3)
        channels = [sim["acc"]]
        if "gyro" in sim:
            channels.append(sim["gyro"])
        signal = torch.cat(channels, dim=-1)                          # (T, V, C)

        if self.rot is not None:
            # rotation acts on each 3-channel block (acc, gyro) independently
            blocks = signal.split(3, dim=-1)
            signal = torch.cat([self.rot(b) for b in blocks], dim=-1)

        mask = sample_joint_mask(NUM_JOINTS, self.min_active, self.max_active)
        X = signal.permute(2, 0, 1).contiguous()                      # (C, T, V)
        X = X * mask.view(1, 1, -1)

        text = self._choose_text(texts)
        return {"signal": X, "text": text, "mask": mask}

    def _choose_text(self, texts: list[str]) -> str:
        base = self._rng.choice(texts) if texts else ""
        if self.text_augmenter is not None:
            return self.text_augmenter.maybe_augment(base, texts)
        return base


def collate_pretrain(batch: list[dict]) -> dict:
    """Pad variable-length signals on the time axis and stack a batch."""
    max_T = max(item["signal"].shape[1] for item in batch)
    C = batch[0]["signal"].shape[0]
    V = batch[0]["signal"].shape[2]
    signals = torch.zeros(len(batch), C, max_T, V)
    for i, item in enumerate(batch):
        T = item["signal"].shape[1]
        signals[i, :, :T, :] = item["signal"]
    return {
        "signal": signals,
        "text": [item["text"] for item in batch],
        "mask": torch.stack([item["mask"] for item in batch]),
    }
