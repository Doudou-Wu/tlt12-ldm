"""Image-quality metrics: PSNR and FID (Inception-v3 features)."""

import numpy as np
import torch
from pytorch_fid.fid_score import calculate_frechet_distance
from pytorch_fid.inception import InceptionV3


def psnr(images: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-image PSNR in dB for images with values in [0, 1].

    Args:
        images, targets: tensors of shape [B, 3, H, W].

    Returns:
        Tensor of shape [B].
    """
    mse = (images.float() - targets.float()).square().mean(dim=(1, 2, 3))
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def load_inception(device: torch.device | str) -> InceptionV3:
    """Inception-v3 returning 2048-d pool features, as used by pytorch-fid."""
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]])
    model.eval()
    model.requires_grad_(False)
    return model.to(device)


@torch.no_grad()
def inception_features(
    model: InceptionV3, images: torch.Tensor, device: torch.device | str
) -> torch.Tensor:
    """Inception pool features for images with values in [0, 1].

    Args:
        images: tensor of shape [B, 3, H, W]; resized to 299 internally.

    Returns:
        float64 tensor of shape [B, 2048] on the CPU.
    """
    features = model(images.to(device))[0]  # [B, 2048, 1, 1]
    return features.flatten(1).double().cpu()


def fid_from_features(features_a: torch.Tensor, features_b: torch.Tensor) -> float:
    """Fréchet distance between Gaussians fitted to two feature sets [N, 2048]."""
    a, b = features_a.numpy(), features_b.numpy()
    return float(
        calculate_frechet_distance(
            a.mean(axis=0), np.cov(a, rowvar=False), b.mean(axis=0), np.cov(b, rowvar=False)
        )
    )