import torch

from tlt12ldm.conditioning import null_condition
from tlt12ldm.diffusion import ddim_sample, diffusion_loss
from tlt12ldm.unet import ResBlock, UNet, count_parameters


def tiny_unet() -> UNet:
    return UNet(base_channels=32, head_dim=32, emb_dim=128, dropout=0.0)


def random_batch(n: int):
    z = torch.randn(n, 4, 16, 16)
    t = torch.rand(n)
    cond = {"class_id": torch.randint(0, 12, (n,)), "features": torch.randn(n, 24)}
    return z, t, cond


def test_full_size_parameter_count_matches_guide():
    n = count_parameters(UNet())
    print(f"parameters: {n / 1e6:.2f}M")
    assert 65e6 < n < 67e6


def test_output_shape_matches_input():
    z, t, cond = random_batch(3)
    assert tiny_unet()(z, t, cond).shape == z.shape


def test_output_is_zero_at_initialisation():
    z, t, cond = random_batch(3)
    assert torch.equal(tiny_unet()(z, t, cond), torch.zeros_like(z))


def test_resblock_starts_as_identity():
    block = ResBlock(64, 64, emb_dim=128, dropout=0.0)
    h = torch.randn(2, 64, 8, 8)
    assert torch.allclose(block(h, torch.randn(2, 128)), h)


def test_initial_loss_is_about_one():
    torch.manual_seed(0)
    x = torch.randn(256, 4, 16, 16)
    _, _, cond = random_batch(256)
    loss = diffusion_loss(tiny_unet(), x, cond)
    assert abs(loss.item() - 1.0) < 0.05


def test_zero_initialised_output_layer_still_gets_gradient():
    model = tiny_unet()
    x = torch.randn(8, 4, 16, 16)
    _, _, cond = random_batch(8)
    diffusion_loss(model, x, cond).backward()
    assert model.out[-1].weight.grad.abs().sum() > 0


def test_ddim_sampling_runs_with_guidance():
    model = tiny_unet().eval()
    _, _, cond = random_batch(2)
    out = ddim_sample(model, cond, null_condition(2), shape=(2, 4, 16, 16), num_steps=3, guidance=2.0)
    assert out.shape == (2, 4, 16, 16)