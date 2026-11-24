from pathlib import Path

import pytest
import torch

pytest.importorskip("repl")

from repl.networks.utils import setup_encoder  # noqa: E402

from tlt12ldm.rpl import build_rpl_model, load_rpl, rpl_representations, to_rpl_input  # noqa: E402

CHECKPOINT = Path("data/rpl_checkpoints/tlt12_rpl/model_final.pt")
T = 8


def eval_model():
    torch.manual_seed(0)
    return build_rpl_model().eval()


def test_upstream_encoders_share_a_backbone():
    """Documents the upstream mutable-default bug that build_rpl_model works around."""
    kwargs = dict(kind="resnet", input_size=64, n_in_channels=3, latent_size=256, use_bn=True,
                  enc_n_layers=4, resnet_n_channels=[32, 64, 128, 256],
                  resnet_n_blocks=[2, 2, 2, 2], resnet_pool=[0, 1, 1, 1])
    assert setup_encoder(**kwargs).backbone is setup_encoder(**kwargs).backbone


def test_our_models_do_not_share_parameters():
    a, b = build_rpl_model(), build_rpl_model()
    assert a.encoder.backbone is not b.encoder.backbone
    with torch.no_grad():
        b.encoder.backbone.conv1.weight.fill_(1.0)
    assert not torch.all(a.encoder.backbone.conv1.weight == 1.0)


def test_preprocessing_shape_and_constant_images():
    frames = torch.full((2, T, 3, 128, 128), 0.3)
    x = to_rpl_input(frames)
    assert x.shape == (2, T, 3, 64, 64)
    assert torch.allclose(x, torch.full_like(x, 0.3))


def test_output_shapes():
    reps = rpl_representations(eval_model(), torch.rand(2, T, 3, 128, 128))
    for name in ("z", "c", "pred"):
        assert reps[name].shape == (2, T, 256)


def test_z_is_per_frame_and_c_is_causal():
    model = eval_model()
    frames = torch.rand(1, T, 3, 128, 128)
    changed = frames.clone()
    changed[:, 4] = torch.rand(3, 128, 128)                    # replace frame 4 only
    before, after = rpl_representations(model, frames), rpl_representations(model, changed)

    assert torch.allclose(before["z"][:, :4], after["z"][:, :4], atol=1e-5)
    assert torch.allclose(before["z"][:, 5:], after["z"][:, 5:], atol=1e-5)    # z: only frame 4 changes
    assert torch.allclose(before["c"][:, :4], after["c"][:, :4], atol=1e-5)    # c: the past is untouched
    assert not torch.allclose(before["c"][:, 6], after["c"][:, 6])             # ... the future is not


def test_eval_mode_makes_sequences_independent_of_the_batch():
    model = eval_model()
    frames = torch.rand(3, T, 3, 128, 128)
    alone = rpl_representations(model, frames[:1])["c"]
    in_batch = rpl_representations(model, frames)["c"][:1]
    assert torch.allclose(alone, in_batch, atol=1e-5)


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="RPL checkpoint not available")
def test_checkpoint_loads_strictly():
    model = load_rpl(CHECKPOINT, "cpu")
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())