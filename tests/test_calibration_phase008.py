"""Calibration math, grouping and abstention invariants."""

import numpy as np
import pytest

from lidar_debias.calibration.access import CalibrationScope
from lidar_debias.calibration.statistics import evaluate, fit_temperature


def test_temperature_reduces_weighted_objective():
    logits = np.array(
        [[10.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]]
    )
    labels = np.array([0, 1, 1, 2])
    weights = np.full(4, 0.25)
    temperature, value = fit_temperature(logits, labels, weights)
    before = evaluate(logits, labels, weights, np.ones(4, bool), 1)[0][0]["nll"]
    assert value < before
    assert 1 < temperature <= 20


def test_ties_no_oracle_order_empty_denominator():
    logits = np.zeros((4, 4))
    labels = np.array([0, 1, 2, 3])
    weights = np.full(4, 0.25)
    _, thresholds, curves, classes = evaluate(
        logits, labels, weights, np.array([True, True, False, False]), 1
    )
    for row in thresholds:
        assert row["coverage"] == 0.5
        assert row["risk"] == 0.5
        assert row["attainable"] == (row["target"] == 0.5)
    assert all(row["aurc"] == 0.25 for row in curves)
    assert any(row["coverage"] == 0 for row in classes)


def test_guard_denies_all_other_roles(tmp_path):
    assignments = [
        {"take": f"synthetic_{i}", "role": "calibration" if i < 33 else "test"} for i in range(201)
    ]
    scope = CalibrationScope(tmp_path, assignments)
    with pytest.raises(PermissionError):
        scope.directory("synthetic_33")
    with pytest.raises(PermissionError):
        scope.directory("synthetic_0", "update")
    assert scope.audit()["noncalibration_denied"] == 168
