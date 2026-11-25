import pytest
import torch

from tlt12ldm.conditioning import build_condition
from tlt12ldm.data import CodeBank
from tlt12ldm.ema import EMA, ema_decay
from tlt12ldm.training import FrameTrainConfig, learning_rate


def test_learning_rate_warmup_then_constant():
    assert learning_rate(0, 2e-4, 1000) == pytest.approx(2e-7)
    assert learning_rate(499, 2e-4, 1000) == pytest.approx(1e-4)
    assert learning_rate(999, 2e-4, 1000) == pytest.approx(2e-4)
    assert learning_rate(50_000, 2e-4, 1000) == pytest.approx(2e-4)


def test_ema_decay_schedule():
    assert ema_decay(0) == pytest.approx(0.1)
    assert ema_decay(90) == pytest.approx(0.91)
    assert ema_decay(10**6) == 0.9999


def test_ema_update_follows_formula():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.0)
    ema = EMA(model)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema.update(model)                                   # decay = 0.1
    assert ema.model.weight.item() == pytest.approx(0.9)
    assert not ema.model.weight.requires_grad


def test_code_bank_keeps_codes_factors_and_classes_aligned(tmp_path):
    n_seq, seq_len = 10, 4
    tag = (100 * torch.arange(n_seq)[:, None] + torch.arange(seq_len)[None, :]).float()  # [N, T]
    torch.save(
        {
            "codes": tag[:, :, None, None, None].expand(n_seq, seq_len, 4, 16, 16).half(),
            "factors": tag[:, :, None].expand(n_seq, seq_len, 10).clone(),
            "class_id": torch.arange(n_seq) % 12,
            "object_id": torch.arange(n_seq),
        },
        tmp_path / "codes.pt",
    )
    torch.save({"mean": torch.zeros(4), "std": torch.ones(4)}, tmp_path / "stats.pt")

    bank = CodeBank(tmp_path / "codes.pt", tmp_path / "stats.pt", device="cpu")
    x, class_id, factors = bank.sample_frames(64, torch.Generator().manual_seed(0))

    assert x.shape == (64, 4, 16, 16) and x.dtype == torch.float32
    code_tag = x[:, 0, 0, 0]
    assert torch.equal(code_tag, factors[:, 0])                     # same (n, f)
    assert torch.equal((code_tag // 100).long() % 12, class_id)     # same n


def test_build_condition_without_dropout_keeps_everything():
    cond = build_condition(torch.arange(5), torch.zeros(5, 10), drop=False)
    assert torch.equal(cond["class_id"], torch.arange(5))
    assert torch.equal(cond["features"][:, 14:], torch.ones(5, 10))   # all mask bits set


def test_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("lr: 1.0e-4\nstep: 10\n")                          # typo: step instead of steps
    with pytest.raises(ValueError):
        FrameTrainConfig.from_yaml(path)


def test_config_overrides_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("lr: 1.0e-4\nsteps: 10\n")
    config = FrameTrainConfig.from_yaml(path)
    assert config.lr == 1e-4 and config.steps == 10 and config.batch_size == 512


def test_codebank_pairs_codes_with_the_same_frames_representation(tmp_path):
    n, t, d = 5, 4, 3
    frame_id = torch.arange(n)[:, None] * 100 + torch.arange(t)[None, :]          # [N, T], unique per frame
    codes = frame_id[:, :, None, None, None].expand(n, t, 4, 16, 16).half()
    torch.save({"codes": codes, "factors": torch.zeros(n, t, 10), "class_id": torch.zeros(n, dtype=torch.long),
                "object_id": torch.zeros(n, dtype=torch.long), "seq_key": [str(i) for i in range(n)]},
               tmp_path / "train.pt")
    torch.save({"mean": torch.zeros(4), "std": torch.ones(4)}, tmp_path / "stats.pt")
    torch.save({"c": frame_id[:, :, None].expand(n, t, d).float(), "seq_key": [str(i) for i in range(n)]},
               tmp_path / "train_rpl.pt")

    bank = CodeBank(tmp_path / "train.pt", tmp_path / "stats.pt", "cpu", rpl_path=tmp_path / "train_rpl.pt")
    x, r = bank.sample_frames_with_representation(64, torch.Generator().manual_seed(0))
    assert r.shape == (64, d)
    assert torch.equal(x[:, 0, 0, 0], r[:, 0])            # same frame for code and representation


def test_codebank_rejects_misaligned_representation(tmp_path):
    n, t = 3, 2
    torch.save({"codes": torch.zeros(n, t, 4, 16, 16).half(), "factors": torch.zeros(n, t, 10),
                "class_id": torch.zeros(n, dtype=torch.long), "object_id": torch.zeros(n, dtype=torch.long),
                "seq_key": ["a", "b", "c"]}, tmp_path / "train.pt")
    torch.save({"mean": torch.zeros(4), "std": torch.ones(4)}, tmp_path / "stats.pt")
    torch.save({"c": torch.zeros(n, t, 8), "seq_key": ["a", "c", "b"]}, tmp_path / "train_rpl.pt")
    with pytest.raises(ValueError, match="not aligned"):
        CodeBank(tmp_path / "train.pt", tmp_path / "stats.pt", "cpu", rpl_path=tmp_path / "train_rpl.pt")