import torch

from tlt12ldm.probe import Probe, factor_targets


def test_probe_output_shapes():
    features, class_logits, object_logits = Probe()(torch.randn(3, 4, 16, 16))
    assert features.shape == (3, 14)
    assert class_logits.shape == (3, 12)
    assert object_logits.shape == (3, 240)


def test_factor_targets_are_the_unmasked_features():
    targets = factor_targets(torch.zeros(5, 10))
    assert targets.shape == (5, 14)
    assert targets.abs().max() <= 1.0          # bounded in [-1, 1], sin/cos in [-1, 1]