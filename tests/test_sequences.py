import math

import torch

from tlt12ldm.conditioning import factor_feature_columns, factor_features
from tlt12ldm.sequences import generate_sequences, trajectory_from_velocity
from tlt12ldm.temporal_metrics import object_consistency, object_switch_rate
from tlt12ldm.unet import UNet


def test_trajectory_wraps_circular_and_reflects_bounded():
    traj = trajectory_from_velocity(torch.full((1, 10), 0.9), torch.full((1, 10), 0.5))
    assert traj.shape == (1, 32, 10)
    assert torch.isclose(traj[0, 0, 2], torch.tensor(-math.pi + 0.9 * 2 * math.pi))   # start state
    assert torch.isclose(traj[0, -1, 2], torch.tensor(-math.pi + 0.4 * 2 * math.pi))  # rot_z: 1.4 wraps to 0.4
    assert torch.isclose(traj[0, -1, 7], torch.tensor(-0.5 + 0.6))                    # trans_x: 1.4 reflects to 0.6


def test_feature_columns_match_factor_features():
    base = torch.zeros(10)
    ones = torch.ones(10)
    reference = factor_features(base, ones)[:14]
    for k, cols in enumerate(factor_feature_columns()):
        moved = base.clone()
        moved[k] += 0.1
        changed = (factor_features(moved, ones)[:14] != reference).nonzero().flatten().tolist()
        assert changed == cols


def test_consistency_and_switches_on_a_toy_example():
    objects = torch.tensor([[1, 1, 1, 1, 1, 1],
                            [1, 1, 1, 2, 2, 2],      # switches halfway
                            [3, 3, 3, 3, 3, 4]])     # one wrong frame, no switch
    assert abs(object_consistency(objects) - (1 + 0.5 + 5 / 6) / 3) < 1e-6
    assert abs(object_switch_rate(objects) - 1 / 3) < 1e-6


def test_sliding_window_keeps_earlier_frames():
    torch.manual_seed(0)
    model = UNet(base_channels=32, head_dim=32, emb_dim=128, dropout=0.0, temporal=True)
    with torch.no_grad():                                   # nonzero new layers, so the test is not trivial
        for name, p in model.named_parameters():
            if "temporal" in name or "context_conv" in name or name.startswith("out."):
                p.normal_(0, 0.05)
    model.eval()
    class_id, mask = torch.tensor([0, 3]), torch.ones(2, 10)
    factors = torch.zeros(2, 8, 10)

    full = generate_sequences(model, class_id, factors, mask, num_frames=8, window=4, overlap=2,
                              num_steps=2, generator=torch.Generator().manual_seed(0))
    first = generate_sequences(model, class_id, factors[:, :4], mask, num_frames=4, window=4, overlap=2,
                               num_steps=2, generator=torch.Generator().manual_seed(0))
    assert full.shape == (2, 8, 4, 16, 16)
    assert torch.allclose(full[:, :4], first, atol=1e-6)    # later windows never overwrite context frames