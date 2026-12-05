"""Independent scientific synthesis guards: no participant observation access."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

SPEC = importlib.util.spec_from_file_location(
    "phase010", Path(__file__).resolve().parents[1] / "scripts/run_phase_010.py"
)
phase010 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(phase010)


def test_closed_form_confusion_handles_absent_classes_and_matches_weighted_sklearn():
    true = [0, 0, 1, 1, 2]
    pred = [0, 1, 1, 2, 2]
    weights = [0.25, 0.75, 0.1, 0.9, 1.0]
    matrix = np.zeros((4, 4))
    for y, p, w in zip(true, pred, weights, strict=True):
        matrix[y, p] += w
    expected = f1_score(
        true, pred, sample_weight=weights, labels=[0, 1, 2, 3], average="macro", zero_division=0
    )
    assert phase010.macro_f1(matrix) == pytest.approx(expected, abs=1e-15)
    assert phase010.macro_f1(np.zeros((4, 4))) == 0


def test_take_equal_pooling_is_not_mean_take_f1_or_unequal_anchor_pooling():
    # Single-class takes of unequal length. Normalize each confusion BEFORE pooling.
    first = np.zeros((4, 4))
    first[0, 0] = 9
    first[0, 1] = 1
    second = np.zeros((4, 4))
    second[1, 1] = 1
    pooled = phase010.macro_f1(first / first.sum() + second / second.sum())
    unweighted = phase010.macro_f1(first + second)
    per_take = (phase010.macro_f1(first) + phase010.macro_f1(second)) / 2
    assert not np.isclose(pooled, unweighted)
    assert not np.isclose(pooled, per_take)


@pytest.mark.parametrize("invalid", [np.zeros((3, 3)), np.full((4, 4), np.nan), -np.ones((4, 4))])
def test_invalid_confusion_cannot_silently_produce_evidence(invalid):
    with pytest.raises(ValueError):
        phase010.macro_f1(invalid)
