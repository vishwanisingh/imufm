"""Central configuration mirroring the paper's experimental setup (Section 4.1).

Defaults follow the paper where stated: 20 Hz sampling, Adam with lr 1e-4,
batch size 64, k=3 paraphrases, 1-5 active joints per masking iteration, and a
CLIP-initialized learnable temperature.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DataConfig:
    humanml3d_root: str = "data/humanml3d"
    paraphrase_cache: str | None = "data/paraphrases.json"
    sample_rate_hz: float = 20.0
    min_active_joints: int = 1
    max_active_joints: int = 5


@dataclass
class PhysicsCfg:
    fps: float = 20.0
    noise_std: float = 0.05
    add_gravity: bool = True
    include_angular_velocity: bool = True


@dataclass
class ModelConfig:
    in_channels: int = 6                 # 3 acc + 3 gyro
    embed_dim: int = 512
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"
    freeze_text_encoder: bool = False


@dataclass
class OptimConfig:
    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0


@dataclass
class Config:
    seed: int = 42
    device: str = "cuda"
    text_paraphrases: int = 3
    data: DataConfig = field(default_factory=DataConfig)
    physics: PhysicsCfg = field(default_factory=PhysicsCfg)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
