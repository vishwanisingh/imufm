"""Downstream real-world HAR dataset wrapper (Section 4.1, Appendix A.2).

The 18 evaluation benchmarks (Opportunity, UCI-HAR, PAMAP2, ...) all share the
same shape of problem: windows of multi-axis IMU signal from one or more body
locations, each with an activity label drawn from a dataset-specific label set.

This class adapts any of them into the format the graph encoder expects:
  * resample every window to the pre-training rate (20 Hz),
  * standardize units,
  * scatter each device's signal onto its nearest skeleton joint and zero-fill
    the rest (so zero-shot inference matches the pre-training masking).

It is format-agnostic: supply ``windows`` (list of dicts) directly, or subclass
and override ``load_windows`` for a specific benchmark's on-disk format.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from .skeleton import NUM_JOINTS, location_to_joint_index
from .transforms import resample, normalize_channels


class DownstreamHARDataset(Dataset):
    def __init__(
        self,
        windows: list[dict],
        label_names: list[str],
        src_hz: float,
        dst_hz: float = 20.0,
        normalize: bool = True,
        num_channels: int = 6,
    ):
        """
        Args:
            windows: list of ``{"signals": {location: (T, C) tensor}, "label": int}``.
            label_names: ordered class names; index = label id. Used to build the
                text prompts for zero-shot inference.
            src_hz / dst_hz: source and target sampling rates.
            num_channels: per-joint channel count (3 acc, or 6 acc+gyro).
        """
        self.windows = windows
        self.label_names = label_names
        self.src_hz = src_hz
        self.dst_hz = dst_hz
        self.normalize = normalize
        self.num_channels = num_channels

    @property
    def num_classes(self) -> int:
        return len(self.label_names)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        w = self.windows[idx]
        # determine resampled length from any one location
        any_sig = next(iter(w["signals"].values()))
        T = resample(any_sig, self.src_hz, self.dst_hz).shape[0]
        X = torch.zeros(self.num_channels, T, NUM_JOINTS)

        for location, sig in w["signals"].items():
            sig = resample(sig, self.src_hz, self.dst_hz)        # (T, C)
            if self.normalize:
                sig = normalize_channels(sig)
            C = min(sig.shape[1], self.num_channels)
            j = location_to_joint_index(location)
            X[:C, :, j] = sig[:, :C].transpose(0, 1)

        return {"signal": X, "label": int(w["label"])}

    def label_prompts(self, template: str = "{}") -> list[str]:
        """Text prompts for each class label, fed to the text encoder."""
        return [template.format(name) for name in self.label_names]


def collate_downstream(batch: list[dict]) -> dict:
    max_T = max(item["signal"].shape[1] for item in batch)
    C, _, V = batch[0]["signal"].shape
    signals = torch.zeros(len(batch), C, max_T, V)
    for i, item in enumerate(batch):
        T = item["signal"].shape[1]
        signals[i, :, :T, :] = item["signal"]
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    return {"signal": signals, "label": labels}
