"""Synthetic controls for paired loss mechanisms and recording-level accounting."""

import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_decoder_validation import synthetic_msop, synthetic_pcap

from lidar_debias.packet_robustness.geometry import geometry_metrics
from lidar_debias.packet_robustness.masks import (
    fixed_membership_mask,
    matched_point_mask,
    membership_relations,
    packet_mask,
    provenance_keys,
)
from lidar_debias.packet_robustness.native import NativeReplay
from lidar_debias.packet_robustness.reporting import (
    across_recordings,
    allowed_review_name,
    recording_summaries,
)
from lidar_debias.packet_robustness.temporal import segment_anchors


def test_nested_seeds_are_not_counted_as_recordings():
    frame = pd.DataFrame(
        [
            {"category": category, "model": "burst", "rate": 0.25, "seed": seed, "effect": value}
            for category, value in [("R01", 1.0), ("R02", 3.0)]
            for seed in range(5)
        ]
    )
    take = recording_summaries(frame, ["effect"])
    assert len(take) == 2 and list(take["seed_replicates"]) == [5, 5]
    summary = across_recordings(take, ["effect"])
    assert summary.iloc[0][("effect", "count")] == 2
    assert summary.iloc[0][("effect", "median")] == 2
    with pytest.raises(ValueError):
        across_recordings(frame, ["effect"])


@pytest.mark.parametrize(
    "name",
    [
        "outputs/phase_003b/masks/a.json",
        "data/raw/raw.pcap",
        "reports/phase_003b/private.local.json",
        "reports/phase_003b/figures/participant.png",
        "scripts/decoder.js",
        "src/../secret.py",
    ],
)
def test_review_allowlist_rejects_private_outputs(name):
    assert not allowed_review_name(name)


def test_review_allowlist_accepts_first_party_bridge_and_aggregates():
    assert allowed_review_name("scripts/native_loss_replay.cjs")
    assert allowed_review_name("reports/phase_003b/PAIRED_BY_RECORDING.csv")


def test_unspecified_report_cannot_smuggle_private_metadata():
    assert not allowed_review_name("reports/phase_003b/private_governance.json")
    assert not allowed_review_name("reports/phase_003b/participant_metadata.csv")


def test_phase_003b_package_excludes_private_content_and_sanitizes_profile(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/finalize_phase_003b.py"
    spec = importlib.util.spec_from_file_location("phase003b_packaging_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = tmp_path / "reports/phase_003b"
    report.mkdir(parents=True)
    output = tmp_path / "outputs/phase_003b"
    output.mkdir(parents=True)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "AGENTS.md").write_text("Profile C:/Users/fixture/private", encoding="utf-8")
    (report / "REPORT.md").write_text("Aggregate report only", encoding="utf-8")
    (report / "participant_metadata.csv").write_text("PRIVATE_RECORD", encoding="utf-8")
    (output / "mask.json").write_text("[1,2,3]", encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "REPORT", report)
    monkeypatch.setattr(module, "OUT", output)
    result = module.package()
    assert result["manifest_ok"] and result["detached_sha256_ok"]
    with zipfile.ZipFile(tmp_path / "artifacts/phase_003b_review.zip") as archive:
        assert b"<USER_PROFILE>" in archive.read("AGENTS.md")
        assert not any(
            "participant_metadata" in name or name.startswith("outputs/")
            for name in archive.namelist()
        )
    with pytest.raises(FileExistsError):
        module.package()


def test_native_backend_refuses_configuration_packet_removal(tmp_path):
    from lidar_debias.decoder_validation.calibration_validation import DIFOP_ID

    root = Path(__file__).resolve().parents[1]
    packet = bytearray(1248)
    packet[:8] = DIFOP_ID
    (tmp_path / "raw.pcap").write_bytes(synthetic_pcap([bytes(packet)]))
    (tmp_path / "calibration.json").write_text(
        json.dumps(
            {
                "verticalAnglesDeg": [0.0] * 16,
                "horizontalAnglesDeg": [0.0] * 16,
                "dualReturn": False,
            }
        ),
        encoding="utf-8",
    )
    mask = tmp_path / "mask.json"
    mask.write_text("[1]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="configuration packet"):
        list(NativeReplay(root, tmp_path, mask))


def test_packet_derived_anchors_match_full_reference_synthetic_replay(tmp_path):
    root = Path(__file__).resolve().parents[1]
    angles = [31000] * 3 + [1000] * 3 + [31000] * 3 + [1000]
    (tmp_path / "raw.pcap").write_bytes(
        synthetic_pcap([synthetic_msop(a) for a in angles], list(range(10)))
    )
    (tmp_path / "calibration.json").write_text(
        json.dumps(
            {
                "verticalAnglesDeg": [0.0] * 16,
                "horizontalAnglesDeg": [0.0] * 16,
                "dualReturn": False,
            }
        ),
        encoding="utf-8",
    )
    for removed in [[], [1, 2, 3], [4, 5], list(range(1, 11))]:
        path = tmp_path / "mask.json"
        path.write_text(json.dumps(removed), encoding="utf-8")
        replay = NativeReplay(root, tmp_path, path)
        native = list(replay)
        anchors = segment_anchors(
            np.repeat(np.arange(1, 11), 12),
            np.repeat(angles, 12),
            np.full(120, 32),
            np.repeat(1000 + np.arange(10) * 0.001, 12),
            removed,
        )
        assert anchors["callbacks"] == replay.summary["callbacks"]
        assert anchors["tail_points"] == replay.summary["tail_points"]
        if anchors["segments"]:
            assert [r["points"] for r in anchors["segments"]] == [
                row["points"] for row, p, o in native
            ]
        assert [r["timestamp"] for r in anchors["segments"] if r["callback"]] == [
            row["timestamp"] for row, p, o in native if row["callback"]
        ]


def test_native_zero_loss_and_all_dropped_empty_accounting(tmp_path):
    root = Path(__file__).resolve().parents[1]
    payloads = [synthetic_msop(a) for a in [31000] * 3 + [1000] * 3 + [31000] * 3 + [1000]]
    (tmp_path / "raw.pcap").write_bytes(synthetic_pcap(payloads))
    (tmp_path / "calibration.json").write_text(
        json.dumps(
            {
                "verticalAnglesDeg": [0.0] * 16,
                "horizontalAnglesDeg": [0.0] * 16,
                "dualReturn": False,
            }
        ),
        encoding="utf-8",
    )
    mask = tmp_path / "mask.json"
    mask.write_text("[]", encoding="utf-8")
    zero = NativeReplay(root, tmp_path, mask)
    segments = list(zero)
    assert zero.summary["callbacks"] == 2
    assert len(segments) == 3 and segments[-1][0]["tail"]
    assert segments[0][0]["boundary"] == "INITIAL_UNKNOWN"
    mask.write_text(json.dumps(list(range(1, 11))), encoding="utf-8")
    empty = NativeReplay(root, tmp_path, mask)
    segments = list(empty)
    assert empty.summary["callbacks"] == 0 and empty.summary["dropped"] == 10
    assert len(segments) == 1 and segments[0][0]["points"] == 0


@pytest.mark.parametrize("model", ["independent", "burst"])
def test_packet_masks_reproducible_and_configuration_preserved(model):
    msop = np.arange(1, 1000, 2)
    a = packet_mask(msop, 0.25, 123, model)
    assert np.array_equal(a, packet_mask(msop, 0.25, 123, model))
    assert np.isin(a, msop).all() and not np.isin(a, np.arange(2, 1000, 2)).any()
    assert len(packet_mask(msop, 0, 123, model)) == 0


def test_bursts_are_whole_prespecified_blocks():
    values = np.arange(1, 1025)
    dropped = packet_mask(values, 0.25, 9, "burst", 32)
    assert len(dropped) == 256
    blocks = (dropped - 1) // 32
    assert all(np.count_nonzero(blocks == b) == 32 for b in np.unique(blocks))


def test_fixed_membership_and_exact_uniform_count_preserve_duplicates():
    ownership = np.array([[1, 0, 0, 0, 2, 1, 1], [1, 0, 1, 1, 2, 1, 1], [2, 0, 0, 0, 2, 1, 1]])
    mask = fixed_membership_mask(ownership, [1])
    assert mask.tolist() == [False, False, True]
    random = matched_point_mask(3, int(mask.sum()), 14)
    assert random.sum() == mask.sum() and np.array_equal(random, matched_point_mask(3, 1, 14))
    # Identical geometry does not collapse distinct provenance identities.
    assert len(np.unique(provenance_keys(ownership))) == 3


def test_split_merge_relations_are_not_forced_one_to_one():
    result = membership_relations([1, 1, 2, 3], [10, 11, 11, 12])
    assert result["clean_scans_split"] == 1 and result["native_scans_merged"] == 1


def test_empty_geometry_is_visible_with_undefined_distances():
    result = geometry_metrics(np.ones((3, 4)), np.empty((0, 4)))
    assert result["empty"] and result["retained_fraction"] == 0
    assert result["directional_nn_mean_m"] is None
    assert result["largest_unsupported_degrees_1"] == 360


def test_zero_loss_geometry_and_point_control():
    cloud = np.array([[1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 4]], dtype="f4")
    result = geometry_metrics(cloud, cloud)
    assert result["directional_nn_mean_m"] == 0 and result["retained_fraction"] == 1
    assert matched_point_mask(3, 3, 0).all()


def test_invalid_point_budget_rejected():
    with pytest.raises(ValueError):
        matched_point_mask(1, 2, 0)
