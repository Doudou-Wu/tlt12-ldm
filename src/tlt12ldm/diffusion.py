"""Continuous-time cosine diffusion with v-prediction, DDIM sampling and classifier-free guidance."""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F

Cond = dict[str, torch.Tensor]                                  # each tensor has batch dim 0
Model = Callable[[torch.Tensor, torch.Tensor, Cond], torch.Tensor]  # (z, t, cond) -> v_hat


def alpha_sigma(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine schedule: alpha_t = cos(pi t / 2), sigma_t = sin(pi t / 2).

    Args:
        t: noise levels in [0, 1], any shape.

    Returns:
        (alpha, sigma), each with the same shape as t.
    """
    angle = t * (math.pi / 2)
    return torch.cos(angle), torch.sin(angle)


def _per_sample(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape per-sample values [B] to [B, 1, 1, ...] so they broadcast against `like`."""
    return values.view(-1, *([1] * (like.ndim - 1)))


def add_noise(x: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """z_t = alpha_t * x + sigma_t * noise.

    Args:
        x, noise: tensors of shape [B, ...].
        t: noise levels of shape [B].
    """
    alpha, sigma = alpha_sigma(t)
    return _per_sample(alpha, x) * x + _per_sample(sigma, x) * noise


def v_target(x: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """v = alpha_t * noise - sigma_t * x, the regression target of the network."""
    alpha, sigma = alpha_sigma(t)
    return _per_sample(alpha, x) * noise - _per_sample(sigma, x) * x


def predict_x_eps(
    z: torch.Tensor, v: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate (z, v) back to estimates of the clean data and the noise.

    Returns:
        (x_hat, eps_hat) with x_hat = alpha z - sigma v and eps_hat = sigma z + alpha v.
    """
    alpha, sigma = alpha_sigma(t)
    alpha, sigma = _per_sample(alpha, z), _per_sample(sigma, z)
    return alpha * z - sigma * v, sigma * z + alpha * v


def diffusion_loss(model: Model, x: torch.Tensor, cond: Cond) -> torch.Tensor:
    """Plain MSE on v with t ~ U(0, 1) per sample and no loss weighting.

    Args:
        model: callable (z, t, cond) -> v_hat.
        x: normalised clean codes of shape [B, 4, H, W].
        cond: condition dict for the batch.

    Returns:
        Scalar loss.
    """
    t = torch.rand(x.shape[0], device=x.device)
    noise = torch.randn_like(x)
    z = add_noise(x, noise, t)
    v_pred = model(z, t, cond)
    return F.mse_loss(v_pred.float(), v_target(x, noise, t).float())


def _cat_cond(a: Cond, b: Cond) -> Cond:
    """Concatenate two condition dicts along the batch dimension."""
    return {key: torch.cat([a[key], b[key]]) for key in a}


def guided_v(
    model: Model, z: torch.Tensor, t: torch.Tensor, cond: Cond, null_cond: Cond,
    guidance: float, **model_kwargs,
) -> torch.Tensor:
    """Classifier-free guidance on v: v_null + w * (v_cond - v_null).

    The conditional and unconditional passes run as one doubled batch. Extra model
    arguments are passed through; tensors among them (e.g. context_mask) are doubled
    too, so context is never dropped by guidance.
    """
    if guidance == 1.0:
        return model(z, t, cond, **model_kwargs)
    doubled = {k: torch.cat([v, v]) if isinstance(v, torch.Tensor) else v for k, v in model_kwargs.items()}
    v = model(torch.cat([z, z]), torch.cat([t, t]), _cat_cond(cond, null_cond), **doubled)
    v_cond, v_null = v.chunk(2)
    return v_null + guidance * (v_cond - v_null)


@torch.no_grad()
def ddim_sample(
    model: Model,
    cond: Cond,
    null_cond: Cond,
    shape: tuple[int, ...],
    num_steps: int = 50,
    guidance: float = 2.0,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    num_frames: int = 1,
    context_codes: torch.Tensor | None = None,
    context_mask: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic DDIM from pure noise at t = 1 down to t = 0.

    Each step t -> s predicts v, converts it to (x_hat, eps_hat) and re-mixes
    them at the lower noise level: z_s = alpha_s * x_hat + sigma_s * eps_hat.

    For clips, shape is [B*T, 4, H, W] with clip frames contiguous and num_frames = T.
    Context frames (context_mask [B*T] True) enter every step with z = context_codes
    and t = 0, and are replaced by context_codes in the output.

    `noise` (shape `shape`) replaces the initial noise drawn from `generator`; the rest of the
    sampler is deterministic, so equal noise and conditions give equal samples.

    Returns:
        Generated normalised codes of the given shape.
    """
    batch = shape[0]
    if noise is None:
        z = torch.randn(shape, generator=generator).to(device)
    elif noise.shape != torch.Size(shape):
        raise ValueError(f"noise shape {tuple(noise.shape)} does not match {shape}")
    else:
        z = noise.to(device)
    times = torch.linspace(1.0, 0.0, num_steps + 1, device=device)

    model_kwargs = {}
    if num_frames > 1:
        model_kwargs["num_frames"] = num_frames
    ctx = None
    if context_mask is not None:
        model_kwargs["context_mask"] = context_mask
        ctx = context_mask[:, None, None, None]

    for i in range(num_steps):
        t = times[i].expand(batch)
        if ctx is not None:
            z = torch.where(ctx, context_codes, z)
            t = torch.where(context_mask, torch.zeros_like(t), t)
        v = guided_v(model, z, t, cond, null_cond, guidance, **model_kwargs)
        x_hat, eps_hat = predict_x_eps(z, v, t)
        alpha_s, sigma_s = alpha_sigma(times[i + 1].expand(batch))
        z = _per_sample(alpha_s, z) * x_hat + _per_sample(sigma_s, z) * eps_hat

    if ctx is not None:
        z = torch.where(ctx, context_codes, z)
    return z


def clip_diffusion_loss(model: Model, x: torch.Tensor, cond: Cond, p_context: float = 0.5) -> torch.Tensor:
    """Clip loss (guide section 7, stage 2).

    All frames of a clip share one t. A fraction p_context of the clips gets a clean
    context prefix of k ~ U{1, ..., T-1} frames: those frames enter with z = x and
    t = 0, are flagged by context_mask, and are excluded from the loss.

    Args:
        model: callable (z, t, cond, num_frames=T, context_mask=...) -> v_hat.
        x: normalised codes of B clips [B, T, 4, H, W].
        cond: flat condition dict for the B*T frames.

    Returns:
        Scalar MSE on v over the non-context frames.
    """
    b, num_frames = x.shape[:2]
    device = x.device
    t = torch.rand(b, device=device).repeat_interleave(num_frames)                        # [B*T]
    k = torch.randint(1, num_frames, (b,), device=device)                                 # 1 .. T-1
    k = torch.where(torch.rand(b, device=device) < p_context, k, torch.zeros_like(k))
    context = (torch.arange(num_frames, device=device)[None, :] < k[:, None]).flatten()  # [B*T]

    x = x.flatten(0, 1)
    noise = torch.randn_like(x)
    z = torch.where(context[:, None, None, None], x, add_noise(x, noise, t))
    t = torch.where(context, torch.zeros_like(t), t)
    v_pred = model(z, t, cond, num_frames=num_frames, context_mask=context)
    per_frame = (v_pred.float() - v_target(x, noise, t).float()).square().mean(dim=(1, 2, 3))
    return per_frame[~context].mean()