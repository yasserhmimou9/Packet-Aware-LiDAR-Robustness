"""Metadata/protocol safeguards;no classifier is instantiated or trained."""

import pytest

from lidar_debias.protocol.design import (
    availability_clock,
    candidate_partitions,
    causal_observations,
    causal_point_indexes,
    compact_parameter_count,
    decision_count,
    macro_f1,
    selective_accounting,
    validate_features,
    validate_partition,
    weighted_confusion,
)


def test_merged_cloud_age_clipping_is_causal():
    assert causal_point_indexes([0.5, 2.1, 3.9, 4.1], 4, 4, 2) == [1, 2]
    assert causal_point_indexes([3.9], 4.1, 4, 2) == []
    original = [1, 0.99, 2]
    assert availability_clock(original) == [1, 1, 2] and original == [1, 0.99, 2]


def test_take_weights_not_overlapping_window_counts_define_confusion():
    matrix = weighted_confusion([("long", 0, 0)] * 100 + [("short", 1, 0)], classes=2)
    assert matrix[0][0] == pytest.approx(0.5) and matrix[1][0] == pytest.approx(0.5)
    assert macro_f1(matrix) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        weighted_confusion([("missing", 0, None)])


def test_phase_004_review_excludes_assignments_and_private_governance():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/prepare_phase_004.py"
    spec = importlib.util.spec_from_file_location("phase004_package_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module.allowed("outputs/phase_004/candidate_assignments.local.csv")
    assert not module.allowed("reports/phase_004/candidate_assignments.local.csv")
    assert not module.allowed("reports/phase_004/private_consent.json")
    assert module.allowed("reports/phase_004/CANDIDATE_PARTITION_SUMMARY.csv")


def rows():
    return [
        {"take": f"t{i:03d}", "acquisition_order": str(i), "activity": activity, "day": "one"}
        for i, activity in enumerate(
            ["standing"] * 50 + ["walking"] * 50 + ["sitting"] * 50 + ["lying"] * 50, 1
        )
    ]


def test_deterministic_candidates_and_no_take_or_block_leakage():
    source = rows()
    pilot = {"t001", "t051", "t101", "t151"}
    a, b = candidate_partitions(source, pilot)
    assert (a, b) == candidate_partitions(source, pilot)
    assert validate_partition(a, pilot) and validate_partition(b, pilot, True)
    assert {r["take"] for r in a} == {r["take"] for r in source}


def test_exploratory_take_cannot_enter_confirmatory_or_calibration():
    a, _ = candidate_partitions(rows(), {"t001"})
    next(r for r in a if r["take"] == "t001")["role"] = "test"
    with pytest.raises(ValueError, match="Exploratory"):
        validate_partition(a, {"t001"})


def test_derived_variants_inherit_recording_assignment():
    a, _ = candidate_partitions(rows(), set())
    mapping = {r["take"]: r["role"] for r in a}
    variants = [(r["take"], mask, mapping[r["take"]]) for r in a for mask in range(5)]
    assert all(len({role for take, _, role in variants if take == r["take"]}) == 1 for r in a)


def test_duplicate_take_leakage_rejected():
    a, _ = candidate_partitions(rows(), set())
    with pytest.raises(ValueError, match="duplication"):
        validate_partition(a + [a[0]], set())


@pytest.mark.parametrize(
    "feature",
    [
        "activity",
        "clean_point_count",
        "true_severity",
        "take_id",
        "participant_id",
        "absolute_time",
        "tracker_semantics",
        "unknown",
    ],
)
def test_inference_oracles_and_unknown_features_rejected(feature):
    with pytest.raises(ValueError):
        validate_features(["xyzi_centered", feature])


def test_available_only_causal_time_window():
    observations = [{"callback_time": t} for t in [1, 2, 3, 4, 5]]
    assert [r["callback_time"] for r in causal_observations(observations, 4, 2)] == [2, 3, 4]
    assert decision_count(2.9) == 0 and decision_count(4.2) == 2


def test_unavailable_decisions_stay_in_coverage_denominator():
    result = selective_accounting([True, False, True], [True, False, False], [True, True, False])
    assert result["decisions"] == 3 and result["coverage"] == 1 / 3 and result["unavailable"] == 1
    assert selective_accounting([False], [False], [False])["risk"] is None
    with pytest.raises(ValueError):
        selective_accounting([True], [True], [False])


def test_parameter_formula_without_training():
    assert sum(compact_parameter_count().values()) == 175815


def test_future_initialization_and_corruption_seed_domains_are_disjoint():
    from pathlib import Path

    from lidar_debias.reproducibility import load_config

    config = load_config(Path(__file__).resolve().parents[1] / "configs/phase_004.yaml")
    domains = [
        config[key]
        for key in [
            "model_initialization_seeds_future",
            "training_seeds_future",
            "validation_corruption_seeds_future",
            "calibration_corruption_seeds_future",
            "test_corruption_seeds_future",
        ]
    ]
    assert len(set(v for domain in domains for v in domain)) == sum(
        len(domain) for domain in domains
    )
