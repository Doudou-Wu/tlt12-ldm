import pytest
import torch

from tlt12ldm.latents import (
    compute_channel_stats,
    denormalize_codes,
    from_vae_range,
    normalize_codes,
    to_vae_range,
)

TRUE_MEAN = torch.tensor([1.0, -2.0, 3.0, 0.5])
TRUE_STD = torch.tensor([0.5, 1.0, 2.0, 3.0])


def make_codes(n: int, seed: int = 0) -> torch.Tensor:
    """Fake codes [n, 4, 16, 16] with known, different per-channel mean and std."""
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(n, 4, 16, 16, generator=gen)
    return noise * TRUE_STD.view(-1, 1, 1) + TRUE_MEAN.view(-1, 1, 1)


def test_vae_range_roundtrip():
    x = torch.rand(4, 3, 128, 128)
    y = to_vae_range(x)
    assert y.shape == x.shape
    assert y.min() >= -1 and y.max() <= 1
    assert torch.allclose(from_vae_range(y), x, atol=1e-6)


def test_vae_range_does_not_modify_input():
    x = torch.rand(4, 3, 128, 128)
    x_before = x.clone()
    to_vae_range(x)
    from_vae_range(x)
    assert torch.equal(x, x_before)


def test_from_vae_range_clips_overshoot():
    y = torch.tensor([-1.5, 1.2])
    assert torch.equal(from_vae_range(y), torch.tensor([0.0, 1.0]))


def test_channel_stats_recovers_known_values():
    codes = make_codes(2000).half()
    mean, std = compute_channel_stats(codes, chunk_size=300)
    assert mean.shape == (4,) and std.shape == (4,)
    assert torch.allclose(mean, TRUE_MEAN, atol=0.02)
    assert torch.allclose(std, TRUE_STD, atol=0.02)


def test_channel_stats_accepts_sequence_layout():
    codes = make_codes(64)
    mean_4d, std_4d = compute_channel_stats(codes)
    mean_5d, std_5d = compute_channel_stats(codes.view(2, 32, 4, 16, 16))
    assert torch.allclose(mean_4d, mean_5d)
    assert torch.allclose(std_4d, std_5d)


def test_channel_stats_rejects_bad_shape():
    with pytest.raises(ValueError):
        compute_channel_stats(torch.zeros(4, 16))


def test_normalize_gives_zero_mean_unit_std():
    codes = make_codes(500)
    mean, std = compute_channel_stats(codes)
    z = normalize_codes(codes, mean, std)
    z_mean, z_std = compute_channel_stats(z)
    assert torch.allclose(z_mean, torch.zeros(4), atol=1e-4)
    assert torch.allclose(z_std, torch.ones(4), atol=1e-4)


def test_normalize_roundtrip():
    codes = make_codes(50)
    mean, std = compute_channel_stats(codes)
    back = denormalize_codes(normalize_codes(codes, mean, std), mean, std)
    assert torch.allclose(back, codes, atol=1e-5)