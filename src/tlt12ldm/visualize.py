"""Saving image sequences."""

from pathlib import Path

import torch
from PIL import Image


def save_gif(frames: torch.Tensor, path: Path, fps: int = 8) -> None:
    """Save frames [T, 3, H, W] with values in [0, 1] as a looping GIF."""
    array = (frames.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()   # [T, H, W, 3]
    images = [Image.fromarray(a) for a in array]
    images[0].save(path, save_all=True, append_images=images[1:],
                   duration=int(1000 / fps), loop=0)