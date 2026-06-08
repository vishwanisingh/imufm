"""Rotation-invariant augmentation (Section 3.2, Eqs. 5-6).

End users mount devices in arbitrary orientations, and SDK axis conventions
differ (e.g. iOS vs Android). To make the encoder agnostic to this, every
training iteration samples an independent random rotation ``R ~ Uniform(SO(3))``
*per joint* and applies the same rotation to every channel and timestep of that
joint::

    x_hat^t = R . x~^t                                    (Eq. 6)

The same ``R`` is reused across the acceleration and gyroscope channels of a
joint within one iteration, mirroring a single physical mounting.
"""

from __future__ import annotations

import torch


def random_rotation_matrices(
    n: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample ``n`` rotation matrices uniformly (Haar) from SO(3).

    Uses Shoemake's method: draw a uniformly random unit quaternion on S^3 and
    convert it to a rotation matrix. This is numerically simple and guarantees a
    *proper* rotation (orthonormal with determinant +1), unlike the Householder
    construction which yields reflections. Returns ``(n, 3, 3)``.
    """
    u = torch.rand(n, 3, device=device, dtype=dtype, generator=generator)
    two_pi = 2.0 * torch.pi

    r1 = torch.sqrt(1.0 - u[:, 0])
    r2 = torch.sqrt(u[:, 0])
    t1 = two_pi * u[:, 1]
    t2 = two_pi * u[:, 2]

    w = r1 * torch.sin(t1)
    x = r1 * torch.cos(t1)
    y = r2 * torch.sin(t2)
    z = r2 * torch.cos(t2)                  # unit quaternion (w, x, y, z)

    return _quaternion_to_matrix(w, x, y, z)


def _quaternion_to_matrix(w, x, y, z) -> torch.Tensor:
    """Convert unit quaternions to ``(n, 3, 3)`` rotation matrices."""
    n = w.shape[0]
    R = torch.empty(n, 3, 3, device=w.device, dtype=w.dtype)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


class RotationInvariantAugment:
    """Apply per-joint random SO(3) rotations to IMU time series."""

    def __init__(self, generator: torch.Generator | None = None):
        self.generator = generator

    def __call__(self, signals: torch.Tensor) -> torch.Tensor:
        """Rotate signals shaped ``(..., T, V, 3)`` with one R per joint.

        A fresh set of rotations is drawn on every call (every iteration), one
        rotation per joint ``V``, broadcast over batch and time.
        """
        *lead, T, V, C = signals.shape
        if C != 3:
            raise ValueError("expected 3 spatial channels in the last dim")
        R = random_rotation_matrices(
            V, device=signals.device, dtype=signals.dtype, generator=self.generator
        )                                                 # (V, 3, 3)
        # x_hat = R @ x  -> einsum over the channel axis, shared across (...,T).
        return torch.einsum("vij,...tvj->...tvi", R, signals)
