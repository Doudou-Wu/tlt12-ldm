"""Evaluation probe: a small CNN reading factors, class and object from a code (guide section 8)."""

import torch
import torch.nn as nn

from tlt12ldm.conditioning import FEATURE_DIM, NUM_CLASSES, factor_features
from tlt12ldm.conditioning import NUM_OBJECTS

NUM_OBJECTS = 240


def factor_targets(factors: torch.Tensor) -> torch.Tensor:
    """The 14 unmasked factor features (bounded 2u - 1, circular sin/cos) of raw factors [..., 10]."""
    return factor_features(factors, torch.ones_like(factors))[..., :FEATURE_DIM]


class Probe(nn.Module):
    """6 x (conv3x3 -> GN -> SiLU) with channels 64, 64, 128 (s2), 128, 256 (s2), 256,
    global average pooling, and heads for 14 factor features, 12 classes and 240 objects."""

    def __init__(self, in_channels: int = 4):
        super().__init__()
        layers: list[nn.Module] = []
        ch = in_channels
        for out_ch, stride in [(64, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1)]:
            layers += [nn.Conv2d(ch, out_ch, 3, stride=stride, padding=1), nn.GroupNorm(32, out_ch), nn.SiLU()]
            ch = out_ch
        self.backbone = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.factor_head = nn.Linear(ch, FEATURE_DIM)
        self.class_head = nn.Linear(ch, NUM_CLASSES)
        self.object_head = nn.Linear(ch, NUM_OBJECTS)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: normalised codes [N, 4, 16, 16].

        Returns:
            factor features [N, 14], class logits [N, 12], object logits [N, 240].
        """
        h = self.backbone(x)
        return self.factor_head(h), self.class_head(h), self.object_head(h)