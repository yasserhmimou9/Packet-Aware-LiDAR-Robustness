import struct
from collections import Counter

import numpy as np
import pytest

from lidar_debias.audit.annotations import (
    compare_fields,
    duplicate_values,
    read_jsonl,
    safe_reference,
    schema_inventory,
)
from lidar_debias.audit.disclosure import (
    validate_aggregate_records,
    validate_review_name,
    write_review_archive,
)
from lidar_debias.audit.geometry import roi_statistics, validate_bounds
from lidar_debias.audit.pcap import inspect_pcap
from lidar_debias.audit.pcd_reader import PCDFormatError, quality, read_pcd
from lidar_debias.audit.preservation import verify_phase_zero
from lidar_debias.audit.spatial import grid_cell, occupancy, overlap_coefficient, voxel_jaccard
from lidar_debias.audit.supplementary import contiguous_runs
from lidar_debias.audit.temporal import summarize_timestamps
from lidar_debias.audit.tracking import provisional_bounds, selected_track
from lidar_debias.audit.validation import validate_paths
from lidar_debias.reproducibility import sha256_file


def pcd_bytes(points, **headers):
    data = np.asarray(points, dtype="<f4").reshape(-1, 4)
    fields = {
        "VERSION": "0.7",
        "FIELDS": "x y z intensity",
        "SIZE": "4 4 4 4",
        "TYPE": "F F F F",
        "COUNT": "1 1 1 1",
        "WIDTH": str(len(data)),
        "HEIGHT": "1",
        "POINTS": str(len(data)),
        "DATA": "binary",
    }
    fields.update(headers)
    return (
        "\n".join(f"{key} {value}" for key, value in fields.items()) + "\n"
    ).encode() + data.tobytes()


def test_binary_pcd_and_nonfinite_quality(tmp_path):
    p = tmp_path / "cloud.pcd"
    p.write_bytes(pcd_bytes([[1, 2, 3, 4], [1, 2, 3, 4], [np.nan, 0, np.inf, 5]]))
    parsed = read_pcd(p)
    stats, finite_xyz = quality(parsed)
    assert stats["points"] == 3
    assert stats["nan_values"] == stats["infinite_values"] == 1
    assert stats["duplicate_exact_xyzi_points"] == 1
    assert finite_xyz.shape == (2, 3)
    assert stats["intensity_max"] == 5


@pytest.mark.parametrize(
    "changes",
    [
        {"WIDTH": "2"},
        {"TYPE": "F F F"},
        {"COUNT": "1 1 1 0"},
        {"DATA": "ascii"},
        {"FIELDS": "x x z intensity"},
        {"VERSION": "9"},
        {"ENDIAN": "big"},
    ],
)
def test_invalid_pcd(tmp_path, changes):
    path = tmp_path / "invalid.pcd"
    path.write_bytes(pcd_bytes([[0, 0, 0, 0]], **changes))
    with pytest.raises(PCDFormatError):
        read_pcd(path)


@pytest.mark.parametrize("tail", [-1, 1])
def test_pcd_payload_length_validation(tmp_path, tail):
    p = tmp_path / "truncated.pcd"
    content = pcd_bytes([[0, 0, 0, 0]])
    p.write_bytes(content[:-1] if tail == -1 else content + b"0")
    with pytest.raises(PCDFormatError, match="Payload length"):
        read_pcd(p)


def test_empty_pcd(tmp_path):
    p = tmp_path / "empty.pcd"
    p.write_bytes(pcd_bytes([]))
    assert quality(read_pcd(p))[0]["empty"]


def test_annotation_mismatches_duplicates_and_missing(tmp_path):
    assert duplicate_values([1, 2, 1]) == {"1": 2}
    assert compare_fields({"activity": "lying"}, {"activity": "sitting"}, ["activity"])
    issues = []
    assert read_jsonl(tmp_path / "missing.jsonl", issues, "synthetic") == []
    assert issues[0]["category"] == "missing_or_unreadable_file"
    path = tmp_path / "malformed.jsonl"
    path.write_text('{"x":1}\nnot json\n')
    assert len(read_jsonl(path, issues, "synthetic")) == 1
    assert issues[-1]["category"] == "malformed_jsonl_line"


@pytest.mark.parametrize("reference", ["../outside.pcd", "/outside.pcd", "C:/outside.pcd"])
def test_unsafe_annotation_path(tmp_path, reference):
    with pytest.raises(ValueError):
        safe_reference(tmp_path, reference)


def test_nested_schema_types():
    counts = Counter()
    schema_inventory({"a": [{"b": None}, {"b": 1}]}, counts)
    assert counts["a[].b", "null"] == counts["a[].b", "int"] == 1


def test_temporal_irregular_nonmonotonic_and_invalid():
    stats, intervals = summarize_timestamps([1000, 1200, 1200, 1100, 3000, None, "bad"])
    assert stats["duplicate_timestamps"] == 1
    assert stats["negative_intervals"] == 1
    assert stats["large_intervals"] == 1
    assert stats["missing_or_invalid_timestamps"] == 2
    assert intervals.tolist() == [200, 0, -100, 1900]


def test_regular_sampling_definitions():
    stats, _ = summarize_timestamps([1000, 1200, 1400])
    assert stats["effective_hz"] == 5
    assert stats["observed_duration_s"] == 0.4
    assert stats["nominal_count_duration_s"] == 0.6


def test_roi_invalid_and_valid():
    assert not validate_bounds([0, 0, 0], [0, 1, 1])
    assert not validate_bounds([0, 0, np.nan], [1, 1, 1])
    assert not roi_statistics(np.zeros((1, 3)), None, None)[0]["roi_valid"]
    stats, selected = roi_statistics(np.array([[0, 0, 0], [5, 5, 5]]), [-1] * 3, [1] * 3)
    assert stats["roi_points"] == 1
    assert len(selected) == 1


def test_spatial_overlap_and_deterministic_weighting():
    rows = [{"activity": "standing", "take": "a", "center_x_m": 0.1, "center_y_m": 0.1}] * 10
    rows += [{"activity": "standing", "take": "b", "center_x_m": 1.1, "center_y_m": 0.1}]
    frame = occupancy(rows, 1.0, "frame")["standing"]
    take = occupancy(rows, 1.0, "take")["standing"]
    assert frame[0, 0] == pytest.approx(10 / 11)
    assert take[0, 0] == pytest.approx(0.5)
    assert overlap_coefficient(take, take) == pytest.approx(1)
    assert overlap_coefficient({(0, 0): 1}, {(1, 0): 1}) == 0
    assert occupancy(rows, 1.0, "take") == occupancy(rows, 1.0, "take")
    assert grid_cell(-0.1, 0.1, 1) == (-1, 0)
    assert voxel_jaccard(np.array([[0, 0, 0]]), np.array([[0.01, 0, 0]])) == 1


def test_pcap_framing_and_truncation(tmp_path):
    p = tmp_path / "sample.pcap"
    header = b"\xd4\xc3\xb2\xa1" + struct.pack("<HHiiii", 2, 4, 0, 0, 65535, 101)
    p.write_bytes(header + struct.pack("<IIII", 1, 0, 4, 4) + b"1234")
    assert inspect_pcap(p)["packets"] == 1
    p.write_bytes(p.read_bytes()[:-1])
    assert inspect_pcap(p)["truncated_records"] == 1


@pytest.mark.parametrize(
    "name",
    [
        "outputs/phase_001/frame_inventory.csv",
        "data/raw/file.pcd",
        "references/paper.pdf",
        "../outside.txt",
        "/absolute.txt",
        "safe/private.local.json",
        ".venv/pyvenv.cfg",
    ],
)
def test_safe_review_boundary(name):
    with pytest.raises(ValueError):
        validate_review_name(name)


def test_aggregate_guard_and_review_archive(tmp_path):
    with pytest.raises(ValueError):
        validate_aggregate_records([{"participant_id": "synthetic"}], {"participant_id"})
    target = tmp_path / "review.zip"
    result = write_review_archive(target, {"reports/phase_001/safe.json": b'{"frames": 1}'})
    assert result["manifest_ok"] and result["crc_ok"]
    with pytest.raises(FileExistsError):
        write_review_archive(target, {})


def test_phase_zero_preservation_guard(tmp_path):
    source = tmp_path / "reports/phase_000/REPORT.md"
    source.parent.mkdir(parents=True)
    source.write_text("preserved")
    baseline = {"reports/phase_000/REPORT.md": sha256_file(source)}
    assert verify_phase_zero(tmp_path, baseline)["mismatches"] == []
    source.write_text("changed")
    with pytest.raises(RuntimeError, match="Phase 000 evidence changed"):
        verify_phase_zero(tmp_path, baseline)


def test_selected_track_states_and_invalid_geometry():
    frame = {"operator": {"trackId": 1}, "automatic": {"tracks": []}}
    assert selected_track(frame)[0] == "SELECTED_ABSENT"
    frame["operator"]["trackId"] = None
    assert selected_track(frame)[0] == "NO_SELECTION"
    assert selected_track({})[0] == "MALFORMED_OR_UNAVAILABLE"
    frame["operator"]["trackId"] = 1
    frame["automatic"]["tracks"] = [{"id": 1, "center": [0, 0, 0], "size": [1, 1, 1]}]
    state, track = selected_track(frame)
    assert state == "MATCHED"
    assert provisional_bounds(track) is not None
    assert provisional_bounds({"center": [0, 0, 0], "size": [0, 1, 1]}) is None


def test_consecutive_runs_and_missing_periods():
    assert contiguous_runs([True, True, False, True, False]) == [(0, 1), (3, 3)]
    assert contiguous_runs([False, False]) == []
    assert contiguous_runs([True]) == [(0, 0)]


def test_holdout_requires_class_support_without_assigning_splits():
    import pandas as pd

    from lidar_debias.audit.analysis import holdout_candidates

    rows, takes = [], []
    for activity in ["standing", "walking", "sitting", "lying"]:
        for side in [0, 2]:
            take = f"{activity}_{side}"
            rows.append(
                {"take": take, "activity": activity, "center_x_m": side + 0.1, "center_y_m": 0.1}
            )
            takes.append({"take": take, "activity": activity, "pcd_files": 1})
    candidates, summaries = holdout_candidates(pd.DataFrame(rows), pd.DataFrame(takes), [1.0], [2])
    assert max(r["maximum_minimum_class_support"] for r in summaries) == 1
    assert all(r["boundaries_meeting_support"] == 0 for r in summaries)
    assert all("train" not in r and "test" not in r for r in candidates)


def test_audit_never_writes_protected_paths(tmp_path):
    config = {
        "dataset_root": "data/raw/WorkLiDAR-201",
        "output_root": "outputs/phase_001",
        "report_root": "reports/phase_001",
    }
    validate_paths(tmp_path, config)
    for output in ["data/raw/WorkLiDAR-201", "references", "reports/phase_000", "../outside"]:
        with pytest.raises(ValueError):
            validate_paths(tmp_path, {**config, "output_root": output})
