"""Final scope and frozen endpoint counting; no real test observations."""

import numpy as np
import pytest

from lidar_debias.calibration.statistics import evaluate
from lidar_debias.final_benchmark.access import FinalScope
from lidar_debias.final_benchmark.analysis.metrics import (
    curve,
    frozen_threshold,
    probability_metrics,
)


def test_final_guard(tmp_path):
    rows = [{"take": f"synthetic_{i}", "role": "test" if i < 32 else "purged"} for i in range(201)]
    scope = FinalScope(tmp_path, rows)
    scope.directory("synthetic_0")
    with pytest.raises(PermissionError):
        scope.directory("synthetic_32")
    with pytest.raises(PermissionError):
        scope.directory("synthetic_0", "update")
    assert scope.audit()["non_test_denied"] == 169


def test_locked_counts():
    assert 32 * 2 * 3 * 5 == 960
    assert 32 * (1 + 3 * 2 * 3 * 5) == 2912
    assert 2912 * 25 == 72800


def test_common_domain_integration():
    result, mass, risk = curve(
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([0.5, 0.5]),
        np.array([True, True]),
        0.75,
    )
    assert result["aurc"] == 0.25
    assert result["partial_aurc"] == 0.125
    assert mass.tolist() == [0.5, 1.0]
    assert risk.tolist() == [0.0, 0.5]


def test_frozen_threshold_abstains_and_risk_undefined():
    result, classes = frozen_threshold(
        np.array([0.9, 0.9]),
        np.array([0.0, 1.0]),
        np.array([0.5, 0.5]),
        np.array([False, False]),
        0.5,
        np.array([0, 1]),
    )
    assert result["coverage"] == 0
    assert result["risk"] is None
    assert all(row["selective_error"] is None for row in classes)


def test_probability_metrics_match_frozen_calibration_policy():
    logits = np.array(
        [
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 1.0, -1.0],
            [0.0, 0.0, 0.0, 0.0],
            [-2.0, -1.0, 0.0, 2.0],
        ]
    )
    labels = np.array([1, 1, 2, 3])
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    expected = evaluate(logits, labels, weights, np.array([True, True, False, True]), 1)[0][0]
    actual = probability_metrics(logits, labels, weights)
    for key in ["nll", "brier", "ece"]:
        assert actual[key] == pytest.approx(expected[key], abs=1e-14)
