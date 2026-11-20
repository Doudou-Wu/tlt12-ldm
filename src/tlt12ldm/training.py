"""Training configuration and schedules."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class FrameTrainConfig:
    """Hyperparameters of stage 1 (frame model). Defaults follow the guide."""

    codes: str = "data/codes/train.pt"
    stats: str = "data/codes/code_stats.pt"
    val_codes: str = "data/codes/val.pt"
    out_dir: str = "outputs/frame"
    batch_size: int = 512
    lr: float = 2.0e-4
    warmup_steps: int = 1000
    steps: int = 80_000
    grad_clip: float = 1.0
    seed: int = 0
    log_every: int = 100
    sample_every: int = 5000
    ckpt_every: int = 5000

    @classmethod
    def from_yaml(cls, path: Path) -> "FrameTrainConfig":
        """Load a config, rejecting keys that are not fields (catches typos)."""
        with open(path) as f:
            values = yaml.safe_load(f) or {}
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        return cls(**values)


def learning_rate(step: int, base_lr: float, warmup_steps: int) -> float:
    """Linear warm-up over `warmup_steps`, then constant."""
    return base_lr * min(1.0, (step + 1) / warmup_steps)