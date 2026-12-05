"""Phase006 role,metric,baseline and causal loader checks without raw observations."""

import numpy as np
import pytest
import torch

from lidar_debias.development.models import parameters
from lidar_debias.training.access import DevelopmentScope
from lidar_debias.training.data import collate, summaries
from lidar_debias.training.metrics import metrics
from lidar_debias.training.models import make_model


def features(batch=2, steps=3, points=8):
    return dict(
        points=torch.randn(batch, steps, points, 4),
        point_valid=torch.ones(batch, steps, points, dtype=torch.bool),
        observation_mask=torch.ones(batch, steps, dtype=torch.bool),
        spatial=torch.randn(batch, steps, 8),
        temporal=torch.ones(batch, steps, 6) * 0.1,
    )


@pytest.mark.parametrize("family", ["pointnet", "pool", "gru", "grud", "quality", "trust"])
def test_baseline_shapes_gradients_and_empty(family):
    torch.set_num_threads(2)
    torch.manual_seed(44)
    model = make_model(family)
    x = features()
    if family == "grud":
        x["observation_mask"][:, 1] = False
        x["point_valid"][:, 1] = False
    output = model(x)
    assert output.shape == (2, 4) and torch.isfinite(output).all()
    output.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if family == "trust":
        assert parameters(model) == 175815
    if family == "quality":
        assert abs(parameters(model) - 175815) / 175815 < 0.01
    if family == "grud":
        assert model.input_decay_weight.grad.abs().sum() > 0
    model.eval()
    x["point_valid"].zero_()
    x["observation_mask"].zero_()
    result = model(x).softmax(-1)
    torch.testing.assert_close(result, torch.full_like(result, 0.25))
    x["take_id"] = torch.ones(2)
    with pytest.raises(ValueError):
        model(x)


def test_take_equal_metrics_ignore_recording_length():
    short = metrics([0, 1], [0, 0], ["a", "b"])
    long = metrics([0] * 100 + [1], [0] * 101, ["a"] * 100 + ["b"])
    np.testing.assert_allclose(short["confusion"], long["confusion"], atol=1e-12)
    assert short["macro_f1"] == pytest.approx(long["macro_f1"])


def test_guard_seals_roles_and_validation_updates(tmp_path):
    rows = [dict(take=str(i), role="test") for i in range(201)]
    rows[0]["role"] = "train"
    rows[1]["role"] = "validation"
    guard = DevelopmentScope(tmp_path, rows)
    guard.directory("0", "update")
    guard.directory("1")
    with pytest.raises(PermissionError):
        guard.directory("1", "update")
    for take in ["2", "unknown", "../test"]:
        with pytest.raises(PermissionError):
            guard.directory(take)


def test_summary_and_collation_ignore_padded_slots():
    single = {k: v[0] for k, v in features(1).items()}
    padded = {k: torch.cat([v, torch.zeros_like(v[:1])], 0) for k, v in single.items()}
    torch.testing.assert_close(
        collate([(single, 0, 1, 0)])[0]["points"], collate([(padded, 0, 1, 0)])[0]["points"]
    )
    np.testing.assert_array_equal(summaries(single), summaries(padded))


def test_collation_pads_mixed_recording_storage_lengths():
    short = {k: v[0] for k, v in features(1, steps=3).items()}
    long = {k: v[0] for k, v in features(1, steps=4).items()}
    output, _, _, _ = collate([(short, 0, 1, 0), (long, 1, 1, 1)])
    for key in output:
        torch.testing.assert_close(output[key][0, :3], short[key])
        torch.testing.assert_close(output[key][1], long[key])
        assert not output[key][0, 3].any()
