import math

import torch

from tlt12ldm.conditioning import (
    COND_INPUT_DIM,
    NULL_CLASS,
    ConditionEmbedding,
    factor_features,
    null_condition,
    sample_condition_dropout,
    timestep_embedding,
    class_only_condition,
    RepresentationEmbedding,
    representation_condition,
    null_representation_condition,
    REPR_DROP_PROB,
    add_object_condition,
    NULL_OBJECT,
)
from torch import nn

ALL = torch.ones(10)


def test_feature_shapes_for_frames_and_clips():
    assert factor_features(torch.zeros(8, 10), torch.ones(8, 10)).shape == (8, COND_INPUT_DIM)
    assert factor_features(torch.zeros(2, 16, 10), torch.ones(2, 16, 10)).shape == (2, 16, COND_INPUT_DIM)


def test_circular_factors_wrap_around():
    a = torch.zeros(10)
    b = torch.zeros(10)
    a[2], b[2] = -math.pi, math.pi        # rot_z at both ends of its range
    a[3], b[3] = 0.0, 1.0                 # floor_hue at both ends
    assert torch.allclose(factor_features(a, ALL), factor_features(b, ALL), atol=1e-6)


def test_bounded_factor_endpoints_map_to_minus_one_and_one():
    low = torch.zeros(10)
    high = torch.zeros(10)
    low[7], high[7] = -0.5, 0.5           # trans_x is the 4th bounded factor (index 3 in features)
    assert torch.isclose(factor_features(low, ALL)[3], torch.tensor(-1.0))
    assert torch.isclose(factor_features(high, ALL)[3], torch.tensor(1.0))


def test_mask_distinguishes_absent_from_zero():
    factors = torch.zeros(10)              # trans_x = 0 -> its bounded feature is exactly 0
    given = factor_features(factors, ALL)
    mask = ALL.clone()
    mask[7] = 0
    absent = factor_features(factors, mask)
    assert given[3] == absent[3] == 0      # same feature value ...
    assert not torch.equal(given, absent)  # ... but the mask bits differ


def test_null_condition_matches_fully_masked_features():
    factors = torch.randn(4, 10)
    features = factor_features(factors, torch.zeros(4, 10))
    assert torch.equal(features, null_condition(4)["features"])


def test_dropout_rates():
    gen = torch.Generator().manual_seed(0)
    class_id = torch.zeros(100_000, dtype=torch.long)
    dropped_class, mask = sample_condition_dropout(class_id, gen)
    assert abs((dropped_class == NULL_CLASS).float().mean() - 0.15) < 0.01
    assert abs((mask.sum(1) == 0).float().mean() - 0.15) < 0.01       # all factors dropped
    assert abs(mask.mean() - 0.85 * 0.75) < 0.01                        # factor kept


def test_timestep_embedding_at_zero():
    emb = timestep_embedding(torch.zeros(3), dim=192)
    assert emb.shape == (3, 192)
    assert torch.allclose(emb[:, :96], torch.ones(3, 96))     # cos(0) = 1
    assert torch.allclose(emb[:, 96:], torch.zeros(3, 96))    # sin(0) = 0


def test_condition_embedding_shapes():
    model = ConditionEmbedding()
    cond = null_condition(5)
    e = model(torch.rand(5), cond["class_id"], cond["features"])
    assert e.shape == (5, 768)


def test_class_only_condition_has_no_factor_information():
    cond = class_only_condition(torch.tensor([3, 7]))
    expected = factor_features(torch.randn(2, 10), torch.zeros(2, 10))
    assert torch.equal(cond["features"], expected)
    assert cond["class_id"].tolist() == [3, 7]


def test_representation_embedding_null_ignores_representation():
    emb = RepresentationEmbedding(rep_dim=8, emb_dim=16, time_dim=8)
    nn.init.normal_(emb.rep_mlp[-1].weight)                # undo zero init so the condition matters
    nn.init.normal_(emb.null_embedding)
    t = torch.rand(4)
    r1, r2 = torch.randn(4, 8), torch.randn(4, 8)
    drop = torch.zeros(4, dtype=torch.bool)
    keep = torch.ones(4, dtype=torch.bool)
    assert torch.allclose(emb(t, r1, drop), emb(t, r2, drop))           # null: representation unused
    assert not torch.allclose(emb(t, r1, keep), emb(t, r2, keep))


def test_representation_statistics_are_saved_with_the_model():
    emb = RepresentationEmbedding(rep_dim=8, emb_dim=16, time_dim=8)
    emb.set_statistics(torch.full((8,), 2.0), torch.full((8,), 3.0))
    loaded = RepresentationEmbedding(rep_dim=8, emb_dim=16, time_dim=8)
    loaded.load_state_dict(emb.state_dict())
    assert torch.equal(loaded.rep_mean, emb.rep_mean) and torch.equal(loaded.rep_std, emb.rep_std)


def test_representation_condition_dropout_rate():
    cond = representation_condition(torch.randn(20_000, 8), drop=True, generator=torch.Generator().manual_seed(0))
    assert abs((~cond["keep"]).float().mean().item() - REPR_DROP_PROB) < 0.01
    assert representation_condition(torch.randn(5, 8), drop=False)["keep"].all()


def test_object_embedding_changes_output_and_is_optional():
    t, cls, feat = torch.rand(2), torch.zeros(2, dtype=torch.long), torch.zeros(2, COND_INPUT_DIM)
    emb = ConditionEmbedding(emb_dim=16, time_dim=8, num_objects=5)
    a = emb(t, cls, feat, torch.tensor([0, 0]))
    b = emb(t, cls, feat, torch.tensor([1, 1]))
    assert not torch.allclose(a, b)
    with pytest.raises(ValueError):
        emb(t, cls, feat)
    plain = ConditionEmbedding(emb_dim=16, time_dim=8)
    assert not any("object" in k for k in plain.state_dict())      # old checkpoints still load


def test_object_dropped_whenever_class_is_dropped():
    n = 1000
    cond = {"class_id": torch.full((n,), NULL_CLASS), "features": torch.zeros(n, COND_INPUT_DIM)}
    out = add_object_condition(cond, torch.zeros(n, dtype=torch.long), drop=True,
                               generator=torch.Generator().manual_seed(0))
    assert (out["object_id"] == NULL_OBJECT).all()
    assert "object_id" not in cond                                  # input dict not modified