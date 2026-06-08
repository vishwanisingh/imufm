"""IMUBFM — Unified Pre-training for Motion Time Series.

A from-the-paper reimplementation: physics-based IMU simulation from skeleton
motion, rotation-invariant augmentation, a spatio-temporal graph encoder, a CLIP
text encoder, and contrastive pre-training, with zero-shot / few-shot / full-shot
evaluation on real-world HAR benchmarks.
"""

from . import physics, data, models, losses, augment, engine, utils

__version__ = "0.1.0"

__all__ = ["physics", "data", "models", "losses", "augment", "engine", "utils"]
