"""Exponential moving average (EMA) of model weights."""

import copy

import torch
import torch.nn as nn


def ema_decay(num_updates: int, max_decay: float = 0.9999) -> float:
    """Warm-up decay schedule min(max_decay, (1 + n) / (10 + n))."""
    return min(max_decay, (1 + num_updates) / (10 + num_updates))


class EMA:
    """Keeps a frozen copy of a model whose weights track a moving average of the original.

    Use `ema.model` for evaluation, sampling and initialising later stages.
    """

    def __init__(self, model: nn.Module):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """theta_ema <- decay * theta_ema + (1 - decay) * theta."""
        decay = ema_decay(self.num_updates)
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.lerp_(p, 1 - decay)
        self.num_updates += 1

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.num_updates = state["num_updates"]