"""Operational contracts without participant data."""

import numpy as np
import pytest
import torch

from lidar_debias.development.access import TrainingScope
from lidar_debias.development.models import SmokeModel, parameters
from lidar_debias.development.pipeline import ReusableReplay, TrainNormalizer, causal_clip, window


def synthetic():
    return dict(
        points=torch.zeros(2, 3, 8, 4),
        point_valid=torch.zeros(2, 3, 8, dtype=torch.bool),
        observation_mask=torch.zeros(2, 3, dtype=torch.bool),
        spatial=torch.zeros(2, 3, 8),
        temporal=torch.zeros(2, 3, 6),
    )


@pytest.mark.parametrize(
    "family,count", [("pool", 75076), ("gru", 174148), ("grud", 240068), ("trust", 175815)]
)
def test_models_empty_and_sparse(family, count):
    model = SmokeModel(family)
    assert parameters(model) == count
    features = synthetic()
    logits = model(features)
    assert logits.shape == (2, 4) and torch.isfinite(logits).all()
    assert torch.allclose(logits.softmax(-1), torch.full((2, 4), 0.25))
    logits.sum().backward()
    features["point_valid"][0, 0, 0] = True
    features["observation_mask"][0, 0] = True
    model.zero_grad()
    model(features).square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    features["true_severity"] = torch.ones(2)
    with pytest.raises(ValueError):
        model(features)


def test_future_point_and_delivery_exclusion():
    points = np.arange(16, dtype="f4").reshape(4, 4)
    times = np.array([999, 1000, 3000, 3001])
    clipped, stamps = causal_clip(points, times, 2999, 3000)
    assert stamps.tolist() == [1000, 3000]
    assert len(causal_clip(points, times, 3001, 3000)[0]) == 0
    assert len(clipped) == 2


def test_matched_budget_empty_and_sampling():
    points = np.arange(80, dtype="f4").reshape(20, 4)
    owner = np.zeros((20, 7), dtype="u4")
    owner[:, 0] = np.arange(1, 21)
    times = np.full(21, 2000.0)
    events = [dict(points=points, owner=owner, delivery=2200, segment=1)]
    a, aa = window(events, 3000, "A", [1, 3, 5], times, 77, budget=1024)
    b, bb = window(events, 3000, "B", [1, 3, 5], times, 77, budget=1024)
    assert aa["ab_equal"] and bb["ab_equal"]
    assert a["point_valid"].sum() == b["point_valid"].sum() == 17
    assert np.array_equal(a["points"], window(events, 3000, "A", [1, 3, 5], times, 77)[0]["points"])
    empty, audit = window([], 3000, "C", [], times, 77)
    assert not empty["observation_mask"].any() and audit["unavailable"]
    normalizer = TrainNormalizer()
    with pytest.raises(PermissionError):
        normalizer.fit([a], ["validation"])
    normalizer.fit([a], ["train"])
    assert np.isfinite(normalizer.transform(empty)["spatial"]).all()


def test_scope_denies_every_nonselected_role(tmp_path):
    scope = TrainingScope(
        tmp_path,
        dict(a="train", b="test", c="validation", d="calibration", e="purged", f="train"),
        ["a"],
        True,
    )
    for take in ["b", "c", "d", "e", "f", "unknown"]:
        with pytest.raises(PermissionError):
            scope.directory(take)


def test_window_excludes_future_delivery_and_future_points():
    cloud = np.arange(20, dtype="f4").reshape(5, 4)
    owner = np.zeros((5, 7), dtype="u4")
    owner[:, 0] = np.arange(1, 6)
    times = np.array([0, 999, 1000, 2500, 3000, 3001.0])
    observed = dict(points=cloud, owner=owner, delivery=2900, segment=1)
    future = dict(points=cloud * 10, owner=owner, delivery=3001, segment=2)
    a, _ = window([observed], 3000, "C", [], times, 99)
    b, _ = window([observed, future], 3000, "C", [], times, 99)
    assert a["point_valid"].sum() == 3
    for key in a:
        assert np.array_equal(a[key], b[key], equal_nan=True)


def test_reusable_wrap_and_identity_fields():
    blocks = np.array([12, 24, 36, 48])
    az = np.array([35000, 1000, 35000, 1000])
    points = np.arange(16, dtype="f4").reshape(4, 4)
    owner = np.zeros((4, 7), dtype="u4")
    owner[:, 0] = [1, 2, 3, 4]
    owner[:, 3] = 7
    owner[:, 4] = 2
    owner[:, 5] = [1, 2, 2, 3]
    owner[:, 6] = 3
    reusable = ReusableReplay(points, owner, blocks, az, np.arange(5) * 200.0)
    anchors, retained, cuts = reusable.reconstruct([2])
    reconstructed = [
        reusable.segment(anchors, retained, cuts, i) for i in range(len(anchors["segments"]))
    ]
    kept = np.concatenate([r[1] for r in reconstructed])
    assert kept[:, 0].tolist() == [1, 3, 4]
    assert np.array_equal(kept[:, [0, 1, 2, 3, 4, 6]], owner[[0, 2, 3]][:, [0, 1, 2, 3, 4, 6]])
    assert np.array_equal(np.concatenate([r[0] for r in reconstructed]), points[[0, 2, 3]])


def test_grud_padding_does_not_update_state():
    torch.manual_seed(77)
    model = SmokeModel("grud")
    features = synthetic()
    features["observation_mask"][:, 0] = True
    features["point_valid"][:, 0, 0] = True
    full = model(features)
    short = {key: value[:, :1] for key, value in features.items()}
    torch.testing.assert_close(full, model(short), rtol=1e-6, atol=1e-7)
