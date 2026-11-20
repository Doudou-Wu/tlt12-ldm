import torch

from tlt12ldm.diffusion import (
    add_noise,
    alpha_sigma,
    ddim_sample,
    diffusion_loss,
    guided_v,
    predict_x_eps,
    v_target,
)


def test_schedule_is_variance_preserving_with_correct_endpoints():
    t = torch.linspace(0, 1, 11)
    alpha, sigma = alpha_sigma(t)
    assert torch.allclose(alpha.square() + sigma.square(), torch.ones(11))
    assert torch.isclose(alpha[0], torch.tensor(1.0)) and torch.isclose(sigma[0], torch.tensor(0.0))
    assert torch.isclose(alpha[-1], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(sigma[-1], torch.tensor(1.0))


def test_v_parameterisation_is_invertible():
    torch.manual_seed(0)
    x = torch.randn(8, 4, 16, 16)
    noise = torch.randn_like(x)
    t = torch.rand(8)
    z = add_noise(x, noise, t)
    v = v_target(x, noise, t)
    x_hat, eps_hat = predict_x_eps(z, v, t)
    assert torch.allclose(x_hat, x, atol=1e-5)
    assert torch.allclose(eps_hat, noise, atol=1e-5)


def test_worked_example_from_the_lesson():
    x = torch.full((1, 1, 1, 1), 0.80)
    noise = torch.full_like(x, -1.20)
    t = torch.tensor([0.5])
    assert torch.allclose(add_noise(x, noise, t), torch.tensor(-0.2828), atol=1e-3)
    assert torch.allclose(v_target(x, noise, t), torch.tensor(-1.4142), atol=1e-3)


def test_untrained_model_has_loss_about_one():
    torch.manual_seed(0)
    x = torch.randn(4096, 4, 4, 4)
    zero_model = lambda z, t, cond: torch.zeros_like(z)
    loss = diffusion_loss(zero_model, x, cond={})
    assert abs(loss.item() - 1.0) < 0.02


def test_ddim_with_oracle_model_recovers_the_target():
    torch.manual_seed(0)
    target = torch.randn(4, 4, 16, 16)

    def oracle(z, t, cond):
        alpha, sigma = alpha_sigma(t)
        alpha, sigma = alpha.view(-1, 1, 1, 1), sigma.view(-1, 1, 1, 1)
        return (alpha * z - target) / sigma       # the v that makes x_hat == target

    out = ddim_sample(oracle, cond={}, null_cond={}, shape=tuple(target.shape),
                      num_steps=10, guidance=1.0)
    assert torch.allclose(out, target, atol=1e-4)


def test_guidance_formula_and_batch_order():
    def constant_model(z, t, cond):
        return cond["value"].view(-1, 1, 1, 1).expand_as(z)

    z = torch.zeros(2, 4, 16, 16)
    t = torch.full((2,), 0.5)
    cond = {"value": torch.full((2,), 0.5)}
    null_cond = {"value": torch.full((2,), 0.3)}

    v = guided_v(constant_model, z, t, cond, null_cond, guidance=2.0)
    assert torch.allclose(v, torch.full_like(z, 0.7))       # 0.3 + 2 * (0.5 - 0.3)

    v = guided_v(constant_model, z, t, cond, null_cond, guidance=1.0)
    assert torch.allclose(v, torch.full_like(z, 0.5))