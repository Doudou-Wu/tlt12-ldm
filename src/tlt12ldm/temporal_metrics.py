"""Temporal-consistency metrics computed with the probe."""

import torch

from tlt12ldm.conditioning import factor_feature_columns
from tlt12ldm.probe import Probe


@torch.no_grad()
def probe_sequences(probe: Probe, codes: torch.Tensor, chunk_size: int = 1024):
    """Run the probe on every frame of normalised code sequences [B, T, 4, 16, 16].

    Returns:
        features [B, T, 14], class predictions [B, T], object predictions [B, T].
    """
    b, t = codes.shape[:2]
    outputs = [probe(chunk) for chunk in codes.flatten(0, 1).split(chunk_size)]
    features = torch.cat([o[0] for o in outputs]).view(b, t, -1)
    class_pred = torch.cat([o[1] for o in outputs]).argmax(dim=1).view(b, t)
    object_pred = torch.cat([o[2] for o in outputs]).argmax(dim=1).view(b, t)
    return features, class_pred, object_pred


def majority(labels: torch.Tensor) -> torch.Tensor:
    """Most frequent label per row of [B, T]."""
    return labels.mode(dim=1).values


def class_accuracy(class_pred: torch.Tensor, class_id: torch.Tensor) -> float:
    return (class_pred == class_id[:, None]).float().mean().item()


def object_consistency(object_pred: torch.Tensor) -> float:
    """Fraction of frames showing each sequence's majority object."""
    return (object_pred == majority(object_pred)[:, None]).float().mean().item()


def object_switch_rate(object_pred: torch.Tensor) -> float:
    """Fraction of sequences whose majority object differs between the two halves."""
    half = object_pred.shape[1] // 2
    return (majority(object_pred[:, :half]) != majority(object_pred[:, half:])).float().mean().item()


def jerk(features: torch.Tensor) -> float:
    """Mean absolute second difference of feature trajectories [B, T, F]."""
    return (features[:, 2:] - 2 * features[:, 1:-1] + features[:, :-2]).abs().mean().item()


def frozen_drift(features: torch.Tensor, velocity: torch.Tensor) -> float:
    """Mean temporal std of the predicted features of factors with zero velocity."""
    std = features.std(dim=1)                                          # [B, 14]
    values = [std[velocity[:, k] == 0][:, cols].mean(dim=1)
              for k, cols in enumerate(factor_feature_columns()) if (velocity[:, k] == 0).any()]
    return torch.cat(values).mean().item()


def trajectory_error(features: torch.Tensor, target: torch.Tensor, velocity: torch.Tensor) -> float:
    """Mean absolute error between predicted and requested features of the moving factors."""
    values = [(features[moving][:, :, cols] - target[moving][:, :, cols]).abs().mean(dim=(1, 2))
              for k, cols in enumerate(factor_feature_columns())
              if (moving := velocity[:, k] != 0).any()]
    return torch.cat(values).mean().item()