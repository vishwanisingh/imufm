"""Signal transforms shared across pre-training and downstream pipelines.

Covers the preprocessing described in Section 4.1 (resample to 20 Hz, normalize
units) and the random joint masking used to emulate sparse device coverage
(Eq. 8, Section 3.3.1).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .skeleton import NUM_JOINTS


def resample(signal: torch.Tensor, src_hz: float, dst_hz: float) -> torch.Tensor:
    """Linearly resample a ``(T, ...)`` signal from ``src_hz`` to ``dst_hz``."""
    if abs(src_hz - dst_hz) < 1e-6:
        return signal
    T = signal.shape[0]
    new_T = max(1, int(round(T * dst_hz / src_hz)))
    flat = signal.reshape(T, -1).transpose(0, 1).unsqueeze(0)   # (1, C, T)
    out = F.interpolate(flat, size=new_T, mode="linear", align_corners=False)
    out = out.squeeze(0).transpose(0, 1)                        # (new_T, C)
    return out.reshape(new_T, *signal.shape[1:])


def normalize_channels(signal: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-channel standardization over the time axis (dim=0)."""
    mean = signal.mean(dim=0, keepdim=True)
    std = signal.std(dim=0, keepdim=True)
    return (signal - mean) / (std + eps)


def sample_joint_mask(
    num_joints: int = NUM_JOINTS,
    min_active: int = 1,
    max_active: int = 5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Randomly keep ``[min_active, max_active]`` joints, zero the rest (Eq. 8).

    Returns a ``(V,)`` float mask. Used during pre-training so the encoder learns
    to operate on arbitrary subsets of joints (real devices rarely cover them all).
    """
    k = int(torch.randint(min_active, max_active + 1, (1,), generator=generator).item())
    perm = torch.randperm(num_joints, generator=generator)
    mask = torch.zeros(num_joints)
    mask[perm[:k]] = 1.0
    return mask


def assemble_graph_input(
    per_joint_signal: torch.Tensor,
    active_joints: list[int] | None = None,
    num_joints: int = NUM_JOINTS,
) -> torch.Tensor:
    """Build the ST-GCN input tensor ``X`` of shape ``(C, T, V)``.

    Real downstream data only populate a few joints; the remaining joints are
    zero-filled, exactly mirroring the pre-training masking (Section 3.3.3).

    Args:
        per_joint_signal: ``(T, C)`` if ``active_joints`` is given, else already
            ``(T, V, C)``.
        active_joints: indices to place ``per_joint_signal`` onto. If ``None``
            the input is assumed to already span all joints.
    """
    if active_joints is None:
        # per_joint_signal: (T, V, C)
        T, V, C = per_joint_signal.shape
        return per_joint_signal.permute(2, 0, 1).contiguous()   # (C, T, V)

    T, C = per_joint_signal.shape
    X = torch.zeros(C, T, num_joints, dtype=per_joint_signal.dtype)
    for j in active_joints:
        X[:, :, j] = per_joint_signal.transpose(0, 1)
    return X


def apply_mask(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Zero out joints of ``X`` (C, T, V) according to a ``(V,)`` mask."""
    return X * mask.view(1, 1, -1)
