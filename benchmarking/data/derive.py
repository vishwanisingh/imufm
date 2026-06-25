"""Derive IMU-like kinematics from 6-DoF tracker pose.

Layout assumption (from the diagnostic): the kept signal block is
n_sensors consecutive groups of [pos_x, pos_y, pos_z, rot_x, rot_y, rot_z],
position in metres, rotation in DEGREES. Operate on the continuous
per-subject sequence BEFORE windowing so derivatives don't see window edges.

Returned groups (all shape (T, 3 * n_sensors), channel order = sensor-major):
  pos     raw position
  rot     raw rotation (degrees)
  accel   d^2(pos)/dt^2  -> m/s^2   (Savitzky-Golay smoothed)
  angvel  d(unwrapped rot)/dt -> rad/s  (Euler-rate approximation; see note)

Note: angvel is the Euler-angle rate, not true body-frame angular velocity.
For a benchmark feed it's an adequate gyro surrogate; if it matters later,
convert rot -> rotation matrices and use R_dot R^T.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def _smooth_deriv(x: np.ndarray, dt: float, deriv: int, window: int, poly: int):
    """Savitzky-Golay derivative along axis 0. Falls back to np.gradient for
    sequences too short for the requested window."""
    T = x.shape[0]
    w = min(window, T if T % 2 == 1 else T - 1)
    if w < poly + 2 or w < 3:
        out = x
        for _ in range(deriv):
            out = np.gradient(out, dt, axis=0)
        return out
    if w % 2 == 0:
        w -= 1
    return savgol_filter(x, window_length=w, polyorder=poly,
                         deriv=deriv, delta=dt, axis=0)


def derive(signals: np.ndarray, rate_hz: float, n_sensors: int = 3,
           savgol_window: int = 11, savgol_poly: int = 3) -> dict:
    """signals: (T, 6 * n_sensors) in [pos3, rot3] per-sensor blocks."""
    dt = 1.0 / rate_hz
    T, C = signals.shape
    assert C == 6 * n_sensors, f"expected {6*n_sensors} channels, got {C}"

    pos_cols, rot_cols = [], []
    for s in range(n_sensors):
        base = 6 * s
        pos_cols += [base, base + 1, base + 2]
        rot_cols += [base + 3, base + 4, base + 5]

    pos = signals[:, pos_cols]
    rot_deg = signals[:, rot_cols]

    # translation derivatives of position (m/s, m/s^2, m/s^3)
    vel = _smooth_deriv(pos, dt, deriv=1, window=savgol_window, poly=savgol_poly)
    accel = _smooth_deriv(pos, dt, deriv=2, window=savgol_window, poly=savgol_poly)
    jerk = _smooth_deriv(pos, dt, deriv=3, window=savgol_window, poly=savgol_poly)

    # rotation: deg -> rad, unwrap each channel, then 1st/2nd derivative
    rot_rad = np.deg2rad(rot_deg)
    rot_unwrapped = np.unwrap(rot_rad, axis=0)
    angvel = _smooth_deriv(rot_unwrapped, dt, deriv=1,
                           window=savgol_window, poly=savgol_poly)
    angacc = _smooth_deriv(rot_unwrapped, dt, deriv=2,
                           window=savgol_window, poly=savgol_poly)

    # accel + angvel are the IMU-native pair (feed these to the pretrained FMs).
    # vel / jerk / angacc are extra kinematics for your own models / MOMENT.
    return {"pos": pos, "rot": rot_deg, "vel": vel, "accel": accel,
            "jerk": jerk, "angvel": angvel, "angacc": angacc}


def assemble(derived: dict, groups: list[str]) -> np.ndarray:
    """Concatenate requested channel groups along the channel axis.
      ['accel']                       -> ssl-wearables style (1 sensor downstream)
      ['accel', 'angvel']             -> UniMTS / ImageBind 6-DoF IMU surrogate
      ['pos', 'rot']                  -> raw pose for models you train yourself
      ['vel','accel','jerk','angvel','angacc'] -> rich kinematics for the baby FM
    """
    return np.concatenate([derived[g] for g in groups], axis=1)