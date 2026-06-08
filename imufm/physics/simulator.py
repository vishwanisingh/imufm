"""Physics engine: synthesize IMU motion time series from skeleton motion.

Implements Section 3.1 of IMUBFM. Motion-skeleton data give, per joint, the
global-frame position ``p`` and the local→global orientation quaternion ``q``.
Physical IMUs instead measure higher-order quantities (linear acceleration and
angular velocity) *in the sensor's local frame*. We recover those via:

    v(t) = q*(t) ⊗ p'(t)  ⊗ q(t)            (Eq. 1)
    a(t) = q*(t) ⊗ p''(t) ⊗ q(t)            (Eq. 2)
    w(t) = 2 q*(t) ⊗ q'(t)                   (Eq. 3)
    x~(t) = x(t) + n(t),  n ~ N(0, sigma)    (Eq. 4)

Optionally a gravity vector is added to the acceleration channel, since real
accelerometers measure specific force (a - g) expressed in the body frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import quaternion as Q


@dataclass
class PhysicsConfig:
    fps: float = 20.0               # simulation sampling frequency (Hz)
    noise_std: float = 0.05         # sigma of additive Gaussian sensor noise
    add_gravity: bool = True        # include the g term in acceleration
    gravity: float = 9.81           # m/s^2, applied along global +z
    include_angular_velocity: bool = True

    @property
    def dt(self) -> float:
        return 1.0 / self.fps


class PhysicsEngine:
    """Turn (positions, orientations) sequences into noisy IMU readings."""

    def __init__(self, config: PhysicsConfig | None = None):
        self.cfg = config or PhysicsConfig()

    def simulate(
        self,
        positions: torch.Tensor,
        orientations: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute per-joint accelerations (and angular velocities).

        Args:
            positions: ``(..., T, V, 3)`` global-frame joint positions.
            orientations: ``(..., T, V, 4)`` local→global unit quaternions.
            generator: optional RNG for reproducible noise.

        Returns:
            dict with ``acc`` of shape ``(..., T, V, 3)`` and, if enabled,
            ``gyro`` of the same shape.
        """
        if positions.shape[:-1] != orientations.shape[:-1]:
            raise ValueError("positions and orientations must align on (...,T,V)")
        q = Q.normalize(orientations)
        dt = self.cfg.dt

        # First and second derivatives of position along the TIME axis.
        # positions: (..., T, V, 3) -> time is dim -3.
        vel = Q.finite_difference(positions, dt, order=1, dim=-3)
        acc = Q.finite_difference(positions, dt, order=2, dim=-3)

        if self.cfg.add_gravity:
            g = torch.zeros_like(acc)
            g[..., 2] = self.cfg.gravity          # global +z
            acc = acc - g                          # specific force a - g

        # Express the global-frame acceleration in each joint's local frame.
        acc_local = Q.rotate_vector(q, acc)

        out = {"acc": self._add_noise(acc_local, generator)}

        if self.cfg.include_angular_velocity:
            # q: (..., T, V, 4) -> time is dim -3.
            qdot = Q.finite_difference(q, dt, order=1, dim=-3)
            # w = 2 q* ⊗ q'  -> take the vector part as body-frame angular vel.
            omega = 2.0 * Q.vector_part(Q.multiply(Q.conjugate(q), qdot))
            out["gyro"] = self._add_noise(omega, generator)

        out["vel"] = Q.rotate_vector(q, vel)
        return out

    def _add_noise(
        self, x: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        if self.cfg.noise_std <= 0:
            return x
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        return x + self.cfg.noise_std * noise
