"""Training configurations, schedules and checkpoints."""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import yaml

from tlt12ldm.conditioning import RepresentationEmbedding, ConditionEmbedding, NUM_OBJECTS
from tlt12ldm.unet import UNet


class YamlConfig:
    """Mixin for dataclass configs: load from YAML and reject unknown keys."""

    @classmethod
    def from_yaml(cls, path: Path):
        with open(path) as f:
            values = yaml.safe_load(f) or {}
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        return cls(**values)


@dataclass
class FrameTrainConfig(YamlConfig):
    """Stage 1 (frame model). Defaults follow the guide."""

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
    # Representation conditioning (R4). rpl_codes = None: class + factor conditioning.
    rpl_codes: str | None = None         # e.g. data/codes_rpl/train_rpl.pt, aligned with `codes`
    val_rpl: str | None = None           # e.g. data/codes_rpl/val_rpl.pt, for previews
    representation: str = "c"            # "z", "c" or "pred"
    object_condition: bool = False       # class + factor + object id conditioning


@dataclass
class ClipTrainConfig(YamlConfig):
    """Stage 2 (clip model, joint with the frame loss). Defaults follow the guide."""

    init_from: str = "outputs/frame/step_080000.pt"
    codes: str = "data/codes/train.pt"
    stats: str = "data/codes/code_stats.pt"
    val_codes: str = "data/codes/val.pt"
    out_dir: str = "outputs/clip"
    clips_per_step: int = 32
    clip_len: int = 16
    p_context: float = 0.5
    frames_per_step: int = 128
    frames_per_step_late: int = 256
    frame_switch_step: int = 80_000
    frame_loss_weight: float = 0.5
    lr: float = 1.0e-4
    warmup_steps: int = 1000
    steps: int = 160_000
    grad_clip: float = 1.0
    seed: int = 0
    log_every: int = 100
    sample_every: int = 5000
    ckpt_every: int = 5000
    keep_every: int = 40_000


def learning_rate(step: int, base_lr: float, warmup_steps: int) -> float:
    """Linear warm-up over `warmup_steps`, then constant."""
    return base_lr * min(1.0, (step + 1) / warmup_steps)


def save_checkpoint(path: Path, step: int, model, ema, optimizer, scaler, config) -> None:
    """Write the full training state atomically (temp file, then rename)."""
    state = {
        "step": step,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": asdict(config),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, model, ema, optimizer, scaler, device) -> int:
    """Restore the training state; returns the step to continue from."""
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    if ema is not None:
        ema.load_state_dict(state["ema"])
    return state["step"]


def load_ema_frame_model(path: Path, device: torch.device | str) -> tuple[UNet, dict]:
    """Frame UNet with the EMA weights of a checkpoint, built for the condition it was trained with.

    Checkpoints without `rpl_codes` in their config (all class + factor models) get the default
    UNet; representation checkpoints get a RepresentationEmbedding, whose statistics come with
    the weights.

    Returns:
        (model in eval mode, training config as a dict).
    """
    state = torch.load(path, map_location=device)
    config = state["config"]
    if config.get("rpl_codes") is not None:
        model = UNet(cond_embedding=RepresentationEmbedding())
    elif config.get("object_condition", False):
        model = UNet(cond_embedding=ConditionEmbedding(num_objects=NUM_OBJECTS))
    else:
        model = UNet()
    model.load_state_dict(state["ema"]["model"])
    return model.to(device).eval(), config