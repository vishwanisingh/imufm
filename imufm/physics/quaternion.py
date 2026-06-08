"""Quaternion algebra in the Hamilton convention.

All quaternions are stored as ``[w, x, y, z]`` with the real part first, matching
the convention used throughout the physics engine (Section 3.1 of the paper).

A quaternion sequence has shape ``(..., T, 4)`` where ``T`` is the number of
timesteps. Pure (vector) quantities such as positions, velocities and
accelerations are stored as ``(..., T, 3)`` and are promoted to pure quaternions
``(0, v)`` whenever a rotation needs to be applied.
"""

from __future__ import annotations

import torch


def normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Return unit quaternions, guarding against zero-norm inputs."""
    return q / (q.norm(dim=-1, keepdim=True) + eps)


def conjugate(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate ``q* = (w, -x, -y, -z)``."""
    w, xyz = q[..., :1], q[..., 1:]
    return torch.cat([w, -xyz], dim=-1)


def multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product ``q1 ⊗ q2`` (broadcasts over leading dims)."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack([w, x, y, z], dim=-1)


def to_pure(v: torch.Tensor) -> torch.Tensor:
    """Promote a 3-vector ``(..., 3)`` to a pure quaternion ``(0, v)``."""
    zeros = torch.zeros_like(v[..., :1])
    return torch.cat([zeros, v], dim=-1)


def vector_part(q: torch.Tensor) -> torch.Tensor:
    """Drop the real component, returning ``(..., 3)``."""
    return q[..., 1:]


def rotate_vector(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors ``v`` by the *frame rotation* encoded in ``q``.

    Computes the vector part of ``q* ⊗ (0, v) ⊗ q``, i.e. expresses a
    global-frame vector in the local frame defined by ``q`` (Eqs. 1-2).
    """
    pv = to_pure(v)
    rotated = multiply(multiply(conjugate(q), pv), q)
    return vector_part(rotated)


def finite_difference(
    x: torch.Tensor, dt: float, order: int = 1, dim: int = -2
) -> torch.Tensor:
    """Numerical derivative along ``dim`` (the time axis).

    Uses second-order central differences in the interior and first-order
    one-sided differences at the boundaries. Output keeps the same length along
    ``dim``. Works for any tensor layout as long as the correct ``dim`` is given
    (e.g. ``dim=-3`` for ``(..., T, V, C)`` sequences).
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    out = x
    for _ in range(order):
        out = _first_derivative(out, dt, dim)
    return out


def _first_derivative(x: torch.Tensor, dt: float, dim: int) -> torch.Tensor:
    n = x.size(dim)
    if n < 2:
        return torch.zeros_like(x)
    # central differences for the interior: (x[i+1] - x[i-1]) / 2dt
    central = (x.narrow(dim, 2, n - 2) - x.narrow(dim, 0, n - 2)) / (2.0 * dt)
    # one-sided differences at the two boundaries
    start = (x.narrow(dim, 1, 1) - x.narrow(dim, 0, 1)) / dt
    end = (x.narrow(dim, n - 1, 1) - x.narrow(dim, n - 2, 1)) / dt
    return torch.cat([start, central, end], dim=dim)
