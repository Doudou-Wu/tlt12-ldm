import torch

from tlt12ldm.conditioning import sinusoidal_embedding, timestep_embedding
from tlt12ldm.unet import TemporalAttention, UNet, load_frame_weights

T = 4


def tiny(temporal: bool) -> UNet:
    return UNet(base_channels=32, head_dim=32, emb_dim=128, dropout=0.0, temporal=temporal)


def random_clip_batch(num_clips: int):
    n = num_clips * T
    z = torch.randn(n, 4, 16, 16)
    t = torch.rand(n)
    cond = {"class_id": torch.randint(0, 12, (n,)), "features": torch.randn(n, 24)}
    return z, t, cond


def randomise_new_layers(model: UNet) -> None:
    """Simulate a trained sequence model by giving the zero-initialised layers random weights."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "temporal" in name or "context_conv" in name:
                p.normal_(0, 0.1)


def test_timestep_embedding_is_sinusoidal_of_1000t():
    t = torch.rand(5)
    assert torch.allclose(timestep_embedding(t, 64), sinusoidal_embedding(1000 * t, 64))


def test_frame_weights_load_into_sequence_model():
    seq = tiny(temporal=True)
    load_frame_weights(seq, tiny(temporal=False).state_dict())       # raises if names don't match


def test_fresh_sequence_model_equals_frame_model_for_t1_and_t4():
    torch.manual_seed(0)
    frame = tiny(temporal=False)
    randomise_out = frame.out[-1]
    with torch.no_grad():                                            # nonzero output, so the test is not trivial
        randomise_out.weight.normal_(0, 0.1)
    seq = tiny(temporal=True)
    load_frame_weights(seq, frame.state_dict())
    frame.eval(), seq.eval()

    z, t, cond = random_clip_batch(2)
    expected = frame(z, t, cond)
    assert torch.allclose(seq(z, t, cond, num_frames=1), expected, atol=1e-5)
    assert torch.allclose(seq(z, t, cond, num_frames=T), expected, atol=1e-5)
    context = torch.zeros(len(z), dtype=torch.bool)
    context[:2] = True
    assert torch.allclose(seq(z, t, cond, num_frames=T, context_mask=context), expected, atol=1e-5)


def test_frames_of_a_clip_interact_but_clips_stay_separate():
    torch.manual_seed(0)
    seq = tiny(temporal=True)
    randomise_new_layers(seq)
    with torch.no_grad():
        seq.out[-1].weight.normal_(0, 0.1)
    seq.eval()

    z, t, cond = random_clip_batch(2)                    # clip 0 = rows 0..3, clip 1 = rows 4..7
    base = seq(z, t, cond, num_frames=T)
    z2 = z.clone()
    z2[0] += 1.0                                         # change frame 0 of clip 0 only
    changed = seq(z2, t, cond, num_frames=T)

    assert not torch.allclose(changed[3], base[3])       # frame 3 of clip 0 sees the change
    assert torch.allclose(changed[4:], base[4:], atol=1e-5)   # clip 1 is unaffected


def test_space_time_attention_follows_other_positions():
    torch.manual_seed(0)
    per_position = TemporalAttention(64, head_dim=32, space_time=False)
    space_time = TemporalAttention(64, head_dim=32, space_time=True)
    for layer in (per_position, space_time):
        # GroupNorm mixes all positions of a frame through its statistics; remove it
        # so the test isolates which positions the attention itself connects.
        layer.norm = torch.nn.Identity()
        with torch.no_grad():
            layer.proj_out.weight.normal_(0, 0.1)

    h = torch.randn(T, 64, 4, 4)                         # one clip of T frames
    h2 = h.clone()
    h2[0, :, 0, 0] += 1.0                                # change position (0, 0) in frame 0

    # Per-position attention: position (3, 3) in frame 1 cannot see position (0, 0).
    assert torch.allclose(per_position(h2, T)[1, :, 3, 3], per_position(h, T)[1, :, 3, 3], atol=1e-5)
    # Space-time attention: it can.
    assert not torch.allclose(space_time(h2, T)[1, :, 3, 3], space_time(h, T)[1, :, 3, 3])