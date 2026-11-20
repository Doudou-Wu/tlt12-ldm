"""
For VAE encoding, decoding and normalisation
"""

import torch
from diffusers import AutoencoderKL

VAE_NAME = "stabilityai/sd-vae-ft-mse"


def to_vae_range(images: torch.Tensor) -> torch.Tensor:
    """
    Map the RGB value from [0, 1] to [-1, 1] before encoding.

    Args:
        images: tensor of shape [..., 3, H, W] with values in [0, 1].

    Returns:
        tensor of the same shape with values in [-1, 1].
    """
    return images * 2 - 1


def from_vae_range(images: torch.Tensor) -> torch.Tensor:
    """
    Map the RGB value from [-1, 1] to [0, 1] after decoding.

    Args:
        images: tensor of shape [..., 3, H, W] with values in [-1, 1].
    
    Returns:
        tensor of the same shape with values in [0, 1].
    """
    return ((images + 1) / 2).clamp(0, 1)


def compute_channel_stats(
    codes: torch.Tensor, chunk_size: int = 4096
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean and std over all samples and spatial positions.

    Processes the data in chunks and accumulates in float64, so it works on
    the full fp16 training set without materialising a float32 copy.

    Args:
        codes: tensor of shape [..., C, H, W], any float dtype.
        chunk_size: number of [C, H, W] items processed at once.

    Returns:
        (mean, std), each of shape [C], float32, on the same device as codes.
    """
    if codes.ndim < 3:
        raise ValueError(f"expected shape [..., C, H, W], got {tuple(codes.shape)}")

    flat = codes.reshape(-1, *codes.shape[-3:])  # [M, C, H, W]
    num_channels = flat.shape[1]

    total = torch.zeros(num_channels, dtype=torch.float64, device=codes.device)
    total_sq = torch.zeros_like(total)
    count = 0

    for start in range(0, flat.shape[0], chunk_size):
        chunk = flat[start : start + chunk_size].double()  # [m, C, H, W]
        total += chunk.sum(dim=(0, 2, 3))
        total_sq += chunk.square().sum(dim=(0, 2, 3))
        count += chunk.shape[0] * chunk.shape[2] * chunk.shape[3]

    mean = total / count
    var = (total_sq / count - mean.square()).clamp_min(0)
    return mean.float(), var.sqrt().float()


def _as_channel_stat(stat: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape a per-channel stat [C] to [C, 1, 1] on the device of `like`."""
    return stat.to(device=like.device, dtype=torch.float32).view(-1, 1, 1)


def normalize_codes(
    codes: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Standardise each channel to zero mean and unit variance.

    Args:
        codes: raw VAE codes of shape [..., C, H, W].
        mean, std: per-channel statistics of shape [C].

    Returns:
        float32 tensor of the same shape as codes.
    """
    m = _as_channel_stat(mean, codes)
    s = _as_channel_stat(std, codes)
    return (codes.float() - m) / s


def denormalize_codes(
    codes: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Inverse of `normalize_codes`: map standardised codes back to VAE scale.

    Args:
        codes: normalised codes of shape [..., C, H, W].
        mean, std: the same per-channel statistics used for normalisation, shape [C].

    Returns:
        float32 tensor of the same shape, ready for `decode_codes`.
    """
    m = _as_channel_stat(mean, codes)
    s = _as_channel_stat(std, codes)
    return codes.float() * s + m


def load_vae(device: torch.device | str = "cuda") -> AutoencoderKL:
    """Load the pretrained VAE, frozen and in eval mode."""
    vae = AutoencoderKL.from_pretrained(VAE_NAME)
    vae.eval()
    vae.requires_grad_(False)
    return vae.to(device)


@torch.no_grad()
def encode_images(
    vae: AutoencoderKL, images: torch.Tensor, chunk_size: int = 64
) -> torch.Tensor:
    """Encode images to raw VAE codes using the posterior mean (no sampling).

    Images are processed in chunks of `chunk_size` to bound GPU memory.

    Args:
        vae: frozen VAE from `load_vae`.
        images: tensor of shape [B, 3, H, W] with values in [0, 1].
        chunk_size: maximum number of images sent through the encoder at once.

    Returns:
        float32 codes of shape [B, 4, H/8, W/8] on the VAE's device.
    """
    if images.ndim != 4:
        raise ValueError(f"expected [B, 3, H, W], got {tuple(images.shape)}")
    codes = []
    for chunk in images.split(chunk_size):
        x = to_vae_range(chunk).to(device=vae.device, dtype=vae.dtype)
        codes.append(vae.encode(x).latent_dist.mean.float())
    return torch.cat(codes)


@torch.no_grad()
def decode_codes(
    vae: AutoencoderKL, codes: torch.Tensor, chunk_size: int = 32
) -> torch.Tensor:
    """Decode raw (un-normalised) VAE codes to images.

    Codes are processed in chunks of `chunk_size` to bound GPU memory.

    Args:
        vae: frozen VAE from `load_vae`.
        codes: tensor of shape [B, 4, h, w] on the VAE scale.
        chunk_size: maximum number of codes sent through the decoder at once.

    Returns:
        float32 images of shape [B, 3, 8h, 8w] with values in [0, 1].
    """
    images = []
    for chunk in codes.split(chunk_size):
        x = vae.decode(chunk.to(device=vae.device, dtype=vae.dtype)).sample
        images.append(from_vae_range(x.float()))
    return torch.cat(images)


def main():
    pass

if __name__ == "__main__":
    main()