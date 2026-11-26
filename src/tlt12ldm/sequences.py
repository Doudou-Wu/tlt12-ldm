"""Long sequences: velocity requests to trajectories, and sliding-window generation."""

import torch

from tlt12ldm.conditioning import CIRCULAR, FACTOR_HIGH, FACTOR_LOW, clip_condition_with_mask, null_condition
from tlt12ldm.diffusion import ddim_sample


def trajectory_from_velocity(u0: torch.Tensor, velocity: torch.Tensor, num_frames: int = 32) -> torch.Tensor:
    """Constant-velocity trajectories; circular factors wrap, bounded factors reflect.

    Args:
        u0: start state in normalised units [B, 10], each in [0, 1].
        velocity: fraction of each factor's range covered per 32 frames [B, 10].

    Returns:
        Raw factor values [B, num_frames, 10].
    """
    device = u0.device
    step = torch.arange(num_frames, device=device)[None, :, None] / (num_frames - 1)
    u = u0[:, None, :] + velocity[:, None, :] * step                          # [B, T, 10]
    u = torch.where(CIRCULAR.to(device), u % 1, 1 - ((u % 2) - 1).abs())
    low, high = FACTOR_LOW.to(device), FACTOR_HIGH.to(device)
    return low + u * (high - low)


@torch.no_grad()
def generate_sequences(
    model,
    class_id: torch.Tensor,
    factors: torch.Tensor,
    mask: torch.Tensor,
    num_frames: int = 32,
    window: int = 16,
    overlap: int = 8,
    num_steps: int = 50,
    guidance: float = 2.0,
    generator: torch.Generator | None = None,
    prefix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sliding-window generation: each window after the first uses the previous `overlap`
    generated frames as clean context.

    Args:
        model: temporal UNet in eval mode.
        class_id: [B]; factors: raw trajectories [B, num_frames, 10]; mask: per-sequence factor mask [B, 10].
        prefix: optional given first frames [B, k, 4, 16, 16] (normalised, k < window), used as
            clean context of the first window and kept unchanged in the output.

    Returns:
        Generated normalised codes [B, num_frames, 4, 16, 16].
    """
    hop = window - overlap
    if (num_frames - window) % hop != 0:
        raise ValueError(f"windows of {window} with overlap {overlap} do not tile {num_frames} frames")
    device = class_id.device
    b = len(class_id)
    out = torch.zeros(b, num_frames, 4, 16, 16, device=device)
    num_prefix = 0
    if prefix is not None:
        num_prefix = prefix.shape[1]
        if not 0 < num_prefix < window:
            raise ValueError(f"prefix length {num_prefix} must be between 1 and {window - 1}")
        out[:, :num_prefix] = prefix

    for start in range(0, num_frames - window + 1, hop):
        frames = slice(start, start + window)
        num_context = overlap if start > 0 else num_prefix
        context = {}
        if num_context > 0:
            context = {
                "context_codes": out[:, frames].flatten(0, 1),
                "context_mask": (torch.arange(window, device=device) < num_context).repeat(b),
            }
        codes = ddim_sample(
            model, clip_condition_with_mask(class_id, factors[:, frames], mask),
            null_condition(b * window, device), shape=(b * window, 4, 16, 16),
            num_steps=num_steps, guidance=guidance, generator=generator, device=device,
            num_frames=window, **context,
        )
        out[:, frames] = codes.view(b, window, 4, 16, 16)
    return out


def sequence_noise(
    num_sequences: int, num_frames: int, shared: bool, generator: torch.Generator,
    frame_shape: tuple[int, ...] = (4, 16, 16),
) -> torch.Tensor:
    """Initial DDIM noise [B, T, *frame_shape]: one draw per frame, or one per sequence repeated T times."""
    if shared:
        noise = torch.randn(num_sequences, 1, *frame_shape, generator=generator)
        return noise.expand(-1, num_frames, *frame_shape).contiguous()
    return torch.randn(num_sequences, num_frames, *frame_shape, generator=generator)


def _split_cond(cond: dict[str, torch.Tensor], size: int) -> list[dict[str, torch.Tensor]]:
    """Split every tensor of a condition dict into chunks of `size` along dim 0."""
    keys = list(cond)
    return [dict(zip(keys, chunk)) for chunk in zip(*(cond[k].split(size) for k in keys))]


@torch.no_grad()
def generate_frame_by_frame(
    model, cond: dict[str, torch.Tensor], null_cond: dict[str, torch.Tensor], noise: torch.Tensor,
    num_steps: int = 50, guidance: float = 2.0, chunk_size: int = 512,
) -> torch.Tensor:
    """Sample every frame of every sequence independently with a frame model.

    Args:
        cond, null_cond: per-frame conditions [B*T, ...], frames of a sequence contiguous.
        noise: initial noise [B, T, 4, H, W]; it alone ties frames of a sequence together.
        chunk_size: frames sampled at once.

    Returns:
        Generated normalised codes [B, T, 4, H, W].
    """
    b, t = noise.shape[:2]
    flat_noise = noise.flatten(0, 1)
    device = next(model.parameters()).device
    codes = [
        ddim_sample(model, c, u, shape=tuple(z.shape), num_steps=num_steps,
                    guidance=guidance, device=device, noise=z)
        for c, u, z in zip(_split_cond(cond, chunk_size), _split_cond(null_cond, chunk_size),
                           flat_noise.split(chunk_size))
    ]
    return torch.cat(codes).view(b, t, *noise.shape[2:])