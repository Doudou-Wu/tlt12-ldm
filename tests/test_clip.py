import torch

from tlt12ldm.conditioning import build_clip_condition, null_condition
from tlt12ldm.data import CodeBank
from tlt12ldm.diffusion import alpha_sigma, clip_diffusion_loss, ddim_sample
from tlt12ldm.unet import UNet

T = 4


def make_bank(tmp_path, n_seq: int = 10, seq_len: int = 32) -> CodeBank:
    """Fake bank where every code and factor equals 100 * sequence + frame."""
    tag = (100 * torch.arange(n_seq)[:, None] + torch.arange(seq_len)[None, :]).float()
    torch.save({
        "codes": tag[:, :, None, None, None].expand(n_seq, seq_len, 4, 16, 16).half(),
        "factors": tag[:, :, None].expand(n_seq, seq_len, 10).clone(),
        "class_id": torch.arange(n_seq) % 12,
        "object_id": torch.arange(n_seq),
    }, tmp_path / "codes.pt")
    torch.save({"mean": torch.zeros(4), "std": torch.ones(4)}, tmp_path / "stats.pt")
    return CodeBank(tmp_path / "codes.pt", tmp_path / "stats.pt", device="cpu")


def test_sample_clips_are_consecutive_and_aligned(tmp_path):
    bank = make_bank(tmp_path)
    x, class_id, factors = bank.sample_clips(8, 16, torch.Generator().manual_seed(0))
    assert x.shape == (8, 16, 4, 16, 16)
    tags = x[:, :, 0, 0, 0]
    assert torch.equal(tags, factors[..., 0])                          # codes and factors aligned
    assert torch.equal(tags[:, 1:] - tags[:, :-1], torch.ones(8, 15))  # consecutive frames, same sequence
    assert torch.equal((tags[:, 0] // 100).long() % 12, class_id)


def test_clip_condition_shares_class_and_mask_within_a_clip():
    cond = build_clip_condition(torch.arange(6), torch.randn(6, T, 10), drop=True,
                                generator=torch.Generator().manual_seed(0))
    masks = cond["features"][:, 14:].view(6, T, 10)
    classes = cond["class_id"].view(6, T)
    assert torch.equal(masks, masks[:, :1].expand_as(masks))
    assert torch.equal(classes, classes[:, :1].expand_as(classes))


def test_clip_loss_feeds_clean_context_and_shares_t():
    torch.manual_seed(0)
    x = torch.randn(8, T, 4, 16, 16)
    seen = {}

    def recorder(z, t, cond, num_frames, context_mask):
        seen.update(z=z, t=t, num_frames=num_frames, ctx=context_mask)
        return torch.zeros_like(z)

    clip_diffusion_loss(recorder, x, cond={}, p_context=1.0)
    ctx = seen["ctx"]
    assert seen["num_frames"] == T
    assert ctx.view(8, T)[:, 0].all() and not ctx.view(8, T)[:, -1].any()
    assert torch.equal(seen["z"][ctx], x.flatten(0, 1)[ctx])           # context enters clean
    assert (seen["t"][ctx] == 0).all()
    for t_row, m_row in zip(seen["t"].view(8, T), ctx.view(8, T)):     # one t per clip
        assert torch.allclose(t_row[~m_row], t_row[~m_row][0].expand(int((~m_row).sum())))


def test_context_frames_are_excluded_from_the_loss():
    torch.manual_seed(0)
    x = torch.randn(512, T, 4, 4, 4)

    def loud_on_context(z, t, cond, num_frames, context_mask):
        return 100.0 * context_mask[:, None, None, None].float().expand_as(z)

    loss = clip_diffusion_loss(loud_on_context, x, cond={}, p_context=1.0)
    assert abs(loss.item() - 1.0) < 0.05       # only the zero predictions on generated frames count


def test_ddim_with_context_recovers_target_and_keeps_context():
    torch.manual_seed(0)
    target = torch.randn(2 * T, 4, 16, 16)
    context = torch.zeros(2 * T, dtype=torch.bool)
    context[[0, 1, T]] = True

    def oracle(z, t, cond, num_frames, context_mask):
        alpha, sigma = alpha_sigma(t)
        alpha, sigma = alpha.view(-1, 1, 1, 1), sigma.view(-1, 1, 1, 1)
        return (alpha * z - target) / sigma.clamp_min(1e-8)

    out = ddim_sample(oracle, cond={}, null_cond={}, shape=tuple(target.shape), num_steps=10,
                      guidance=1.0, num_frames=T, context_codes=target, context_mask=context)
    assert torch.allclose(out, target, atol=1e-4)


def test_temporal_unet_trains_and_samples_clips_with_context():
    model = UNet(base_channels=32, head_dim=32, emb_dim=128, dropout=0.0, temporal=True)
    x = torch.randn(2, T, 4, 16, 16)
    cond = build_clip_condition(torch.tensor([1, 5]), torch.zeros(2, T, 10), drop=False)
    clip_diffusion_loss(model, x, cond).backward()

    model.eval()
    context = torch.arange(2 * T) % T < 2                        # first 2 frames of each clip
    out = ddim_sample(model, cond, null_condition(2 * T), shape=(2 * T, 4, 16, 16), num_steps=2,
                      guidance=2.0, num_frames=T, context_codes=x.flatten(0, 1), context_mask=context)
    assert out.shape == (2 * T, 4, 16, 16)
    assert torch.equal(out[context], x.flatten(0, 1)[context])