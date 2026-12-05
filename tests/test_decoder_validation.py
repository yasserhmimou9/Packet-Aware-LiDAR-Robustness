"""Synthetic software validation only;no participant assets or downloaded code executed."""

import hashlib
import io
import struct
import zipfile

import numpy as np
import pytest

from lidar_debias.decoder_validation.calibration_validation import (
    DIFOP_ID,
    MSOP_ID,
    calibration_from_difop,
    packet_kind,
    validate_snapshot,
)
from lidar_debias.decoder_validation.decoder_adapter import PreparationDecoder, source_round
from lidar_debias.decoder_validation.governance import (
    PrerequisiteError,
    deny_network,
    require_execution,
    scratch_directory,
    select_recordings,
)
from lidar_debias.decoder_validation.packet_provenance import (
    provenance_array,
    validate_provenance,
)
from lidar_debias.decoder_validation.pcap_reader import Packet, iter_packets
from lidar_debias.decoder_validation.pcd_equivalence import (
    compare_pcd,
    compare_xyzi,
    ownership_ambiguity,
    parse_pcd,
    serialize_pcd,
)
from lidar_debias.decoder_validation.pilot_reporting import matching_rates, scientific_outcome
from lidar_debias.decoder_validation.review_package import (
    allowed,
    build_bundle,
    verify_bundle,
    verify_history,
)
from lidar_debias.decoder_validation.scan_alignment import monotone_alignment
from lidar_debias.decoder_validation.temporal_validation import (
    boundary_evaluable,
    compare_timestamps,
    export_indices,
)


def calibration(dual=False):
    return validate_snapshot(
        {"verticalAnglesDeg": [0.0] * 16, "horizontalAnglesDeg": [0.0] * 16, "dualReturn": dual}
    )


def synthetic_msop(azimuth):
    data = bytearray(1248)
    data[:4] = MSOP_ID
    for block in range(12):
        offset = 42 + block * 100
        data[offset : offset + 2] = b"\xff\xee"
        struct.pack_into(">H", data, offset + 2, azimuth)
        for slot in range(32):
            struct.pack_into(">HB", data, offset + 4 + slot * 3, 400, slot)
    return bytes(data)


def synthetic_pcap(payloads, stamps=None, endian="<", nanoseconds=False):
    magic = b"\x4d\x3c\xb2\xa1" if nanoseconds else b"\xd4\xc3\xb2\xa1"
    if endian == ">":
        magic = magic[::-1]
    output = magic + struct.pack(endian + "HHIIII", 2, 4, 0, 0, 65535, 101)
    stamps = stamps or [0] * len(payloads)
    for data, stamp in zip(payloads, stamps, strict=True):
        ip = bytearray(28)
        ip[0] = 0x45
        ip[9] = 17
        struct.pack_into(">H", ip, 2, len(data) + 28)
        struct.pack_into(">HHH", ip, 20, 6699, 6699, len(data) + 8)
        wrapped = bytes(ip) + data
        output += struct.pack(endian + "IIII", 1, stamp, len(wrapped), len(wrapped)) + wrapped
    return output


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("nano", [False, True])
def test_wrapper_and_timestamp_units(endian, nano):
    packets = list(iter_packets(io.BytesIO(synthetic_pcap([b"a", b"b"], [123, 123], endian, nano))))
    assert [p.ordinal for p in packets] == [1, 2]
    assert packets[0].timestamp_ns == 10**9 + 123 * (1 if nano else 1000)
    assert packets[1].timestamp_ns == packets[0].timestamp_ns
    assert [p.payload for p in packets] == [b"a", b"b"]


def test_preserves_reversed_clock_order_instead_of_sorting():
    packets = list(iter_packets(io.BytesIO(synthetic_pcap([b"first", b"second"], [20, 10]))))
    assert [p.payload for p in packets] == [b"first", b"second"]
    assert packets[0].timestamp_ns > packets[1].timestamp_ns


@pytest.mark.parametrize("cut", [1, 23, 25, 39, 45])
def test_truncated_pcap_rejected(cut):
    with pytest.raises(ValueError):
        list(iter_packets(io.BytesIO(synthetic_pcap([b"abc"])[:cut])))


def test_fragmented_wrapper_rejected():
    data = bytearray(synthetic_pcap([b"a"]))
    struct.pack_into(">H", data, 24 + 16 + 6, 0x2000)
    with pytest.raises(ValueError, match="Fragmented"):
        list(iter_packets(io.BytesIO(data)))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), 90.0, True, "0"])
def test_calibration_values_checked(invalid):
    values = [0.0] * 16
    values[3] = invalid
    with pytest.raises(ValueError):
        validate_snapshot(
            {"verticalAnglesDeg": values, "horizontalAnglesDeg": [0.0] * 16, "dualReturn": False}
        )


def test_calibration_length_and_mode_checked():
    for values, mode in [([0.0] * 15, False), ([0.0] * 16, "false")]:
        with pytest.raises(ValueError):
            validate_snapshot(
                {"verticalAnglesDeg": values, "horizontalAnglesDeg": [0.0] * 16, "dualReturn": mode}
            )


def test_difop_signed_angles_and_update_provenance():
    data = bytearray(1248)
    data[:8] = DIFOP_ID
    data[300] = 0
    data[468] = 1
    struct.pack_into(">H", data, 469, 123)
    result = calibration_from_difop(bytes(data), revision=7)
    assert result.vertical[0] == -1.23 and result.dual and result.revision == 7
    decoder = PreparationDecoder(calibration())
    decoder.push(Packet(1, 1000, bytes(data), 7788, 7788))
    assert decoder.calibration.revision == 2
    data[468] = 255
    decoder.push(Packet(2, 2000, bytes(data), 7788, 7788))
    assert decoder.calibration.revision == 2
    assert decoder.events[-1]["kind"] == "INVALID_CALIBRATION"


@pytest.mark.parametrize("payload", [b"", b"x" * 1248, b"\x55\xaa\x05\x5a"])
def test_malformed_lidar_payload_rejected(payload):
    with pytest.raises(ValueError):
        packet_kind(payload)


def test_documented_rounding_ties_without_tolerance_fitting():
    assert source_round(0.0005) == 0.001
    assert source_round(-0.0005) == 0.0
    assert source_round(0.000499999999) == 0.0


def test_synthetic_clean_geometry_and_all_point_provenance():
    decoder = PreparationDecoder(calibration())
    callbacks = []
    for ordinal, angle in enumerate([31000] * 3 + [1000] * 3 + [31000] * 3 + [1000], 1):
        callbacks.extend(
            decoder.push(Packet(ordinal, ordinal * 10**6, synthetic_msop(angle), 6699, 6699))
        )
    assert len(callbacks) == 2
    assert callbacks[0].boundary_status == "BOUNDARY_UNKNOWN_INITIAL_PREROLL"
    assert boundary_evaluable(callbacks[1])
    for scan in callbacks:
        result = validate_provenance(scan.points, scan.provenance, scan.ordinal)
        assert result["points"] == len(scan.provenance)
        assert np.all(scan.provenance["native_laser"] == scan.provenance["slot"] % 16)
        assert np.all(scan.provenance["return_group"] == 2)
        assert result["physical_point_timing"] == "UNVERIFIED"
    tail = decoder.finish()
    assert tail.boundary_status == "BOUNDARY_INCOMPLETE_TAIL" and not tail.valid_callback


def test_minimum_point_rule_not_silently_treated_as_callback():
    decoder = PreparationDecoder(calibration())
    decoder.push(Packet(1, 0, synthetic_msop(31000), 6699, 6699))
    [scan] = decoder.push(Packet(2, 1, synthetic_msop(1000), 6699, 6699))
    assert len(scan.points) == 384 and not scan.valid_callback and scan.callback_index is None


def test_dual_slot_interpretation_not_physical_echo_validation():
    decoder = PreparationDecoder(calibration(True))
    decoder.push(Packet(1, 0, synthetic_msop(31000), 6699, 6699))
    [scan] = decoder.push(Packet(2, 1, synthetic_msop(1000), 6699, 6699))
    assert set(scan.provenance["return_group"]) == {0, 1}


def test_malformed_block_marks_boundary_unknown():
    decoder = PreparationDecoder(calibration())
    data = bytearray(synthetic_msop(31000))
    data[42:44] = b"\0\0"
    decoder.push(Packet(1, 0, bytes(data), 6699, 6699))
    [scan] = decoder.push(Packet(2, 1, synthetic_msop(1000), 6699, 6699))
    assert scan.boundary_status == "BOUNDARY_UNKNOWN_MALFORMED_BLOCK"


def test_invalid_provenance_cannot_be_counted_as_traceable():
    with pytest.raises(ValueError, match="Invalid"):
        provenance_array([(1, 0, 17, 0, 2, 1, 1, 0)])
    with pytest.raises(ValueError, match="cardinality"):
        validate_provenance(np.zeros((1, 4)), provenance_array([]), 1)


def test_exact_pcd_and_ordered_float32_match():
    values = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype="<f4")
    result = compare_pcd(serialize_pcd(values), values)
    assert result["ordered_float32_xyzi_equal"] and result["complete_pcd_identical"]


def test_multiset_retains_duplicate_multiplicity():
    a = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8]], dtype="f4")
    b = a[[2, 1, 0]]
    assert compare_xyzi(a, b)["status"] == "MULTISET_EQUIVALENT"
    assert not compare_xyzi(a, a[[0, 2, 2]])["multiplicity_preserving_multiset_equal"]
    assert ownership_ambiguity(a)["ambiguous_rows_from_geometry"] == 2
    assert not ownership_ambiguity(a)["unique_original_row_ownership_from_geometry"]


def test_intensity_difference_and_unmatched_points_are_not_erased():
    a = np.zeros((3, 4), dtype="f4")
    b = a.copy()
    b[2, 3] = 1
    assert not compare_xyzi(a, b)["intensity_equal_in_valid_correspondence"]
    assert not compare_xyzi(a, a[:2])["point_count_equal"]


def test_pcd_layout_and_length_validation():
    good = serialize_pcd(np.zeros((1, 4)))
    for bad in [good[:-1], good.replace(b"FIELDS x y z intensity", b"FIELDS x y z ring")]:
        with pytest.raises(ValueError):
            parse_pcd(bad)


def test_unique_monotone_and_ambiguous_correspondence():
    unique = monotone_alignment([[1], [3], [5]])
    assert unique["globally_unique"] and unique["maximum_matches"] == 3
    ambiguous = monotone_alignment([[1, 2], [3]])
    assert ambiguous["rows"][0]["status"] == "AMBIGUOUS"
    assert ambiguous["rows"][1]["status"] == "UNIQUE"
    assert not ambiguous["globally_unique"]


def test_crossing_candidates_not_forced_or_reordered():
    result = monotone_alignment([[2], [1]])
    assert result["maximum_matches"] == 1
    assert all(r["status"] == "AMBIGUOUS" for r in result["rows"])


def test_empty_evaluable_set_cannot_pass():
    assert (
        scientific_outcome(
            {
                "execution_status": "EXECUTED",
                "selected_takes": 6,
                "represented_classes": 4,
                "evaluable_interior_frames": 0,
            }
        )
        == "FAIL"
    )
    rates = matching_rates(0, 0, 0, 0)
    assert rates["conditional_interior_match_rate"] is None
    assert rates["unconditional_matching_coverage"] is None


def test_unexecuted_pilot_is_blocked_not_failed_geometry():
    assert scientific_outcome({"execution_status": "NOT_EXECUTED"}) == "BLOCKED"


def test_all_interior_not_a149_of150_success_threshold():
    summary = {
        "execution_status": "EXECUTED",
        "selected_takes": 4,
        "represented_classes": 4,
        "takes_with_evaluable_frames": 4,
        "evaluable_interior_frames": 150,
        "exact_or_multiset_evaluable_frames": 149,
        "all_selected_successfully_decoded": True,
        "temporal_correspondence_unambiguous": True,
        "new_point_provenance_traceable": True,
        "original_row_ownership_identifiable": True,
    }
    assert scientific_outcome(summary) == "PARTIAL_PASS"
    summary["exact_or_multiset_evaluable_frames"] = 150
    assert scientific_outcome(summary) == "PASS_FOR_EXPANSION"


def test_export_threshold_and_unknown_clock_not_conflated():
    stamps = [10**12, 10**12 + 194 * 10**6, 10**12 + 195 * 10**6, 10**12 + 390 * 10**6]
    assert export_indices(stamps, 5) == [0, 2, 3]
    result = compare_timestamps(1000, 1000)
    assert result["replay_clock_exact"]
    assert result["historical_temporal_equivalence"] == "UNVERIFIED_CLOCK_SEMANTICS"
    with pytest.raises(ValueError):
        compare_timestamps(1000, 999, offset_ns=1)


def test_selection_uses_lexicographic_path_and_removes_duplicate_roles():
    rows = [
        {"take": f"take{i:02d}", "activity": activity, "duration_session_s": str(i)}
        for i, activity in enumerate(["standing", "walking", "sitting", "lying"], 1)
    ]
    selected = select_recordings(rows)
    assert len(selected) == 4
    assert len(selected[0]["reasons"]) == 2 and len(selected[-1]["reasons"]) == 2
    assert selected[0]["row"]["take"] == "take01"


def test_missing_governance_stops_before_any_input_access(tmp_path):
    config = {"maximum_takes": 6, "governance": {}}
    with pytest.raises(PrerequisiteError, match="consent_conditions_established"):
        require_execution(config, tmp_path)
    assert not list(tmp_path.iterdir())


def test_scratch_cannot_target_raw_or_escape_and_never_overwrites(tmp_path):
    for name in ["data/raw/take", "outputs/phase_003a/scratch/../../elsewhere"]:
        with pytest.raises(ValueError):
            scratch_directory(tmp_path, name)
    scratch_directory(tmp_path, "outputs/phase_003a/scratch/synthetic")
    with pytest.raises(FileExistsError):
        scratch_directory(tmp_path, "outputs/phase_003a/scratch/synthetic")


def test_network_guard_denies_and_restores_socket_without_connection():
    import socket

    old = socket.socket
    with deny_network(), pytest.raises(PermissionError):
        socket.socket()
    assert socket.socket is old


def test_history_verifier_detects_changes_and_missing_files(tmp_path):
    path = tmp_path / "old.txt"
    path.write_bytes(b"historical")
    baseline = {"old.txt": hashlib.sha256(b"historical").hexdigest()}
    assert verify_history(tmp_path, baseline)["historical_files_verified"] == 1
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_history(tmp_path, baseline)
    path.unlink()
    with pytest.raises(ValueError, match="changed"):
        verify_history(tmp_path, baseline)


@pytest.mark.parametrize(
    "name",
    [
        "data/raw/take.pcap",
        "outputs/phase_003a/frame_alignment.csv",
        "reports/phase_003a/private.csv",
        "reports/phase_003a/figures/participant.png",
        "third_party/decoder.js",
        "src/../credentials.py",
        "src/cache/__pycache__/a.py",
        "C:/secrets.txt",
        "src\\secrets.py",
    ],
)
def test_review_allowlist_excludes_private_or_unsafe_paths(name):
    assert not allowed(name)


def test_review_archive_sanitizes_excludes_private_and_detects_tamper(tmp_path):
    report = tmp_path / "reports/phase_003a"
    report.mkdir(parents=True)
    (report / "REPORT.md").write_text("Profile C:/Users/fixture/private", encoding="utf-8")
    private = tmp_path / "outputs/phase_003a"
    private.mkdir(parents=True)
    (private / "frame_alignment.csv").write_text("PRIVATE_METADATA", encoding="utf-8")
    target = tmp_path / "artifacts/phase_003a_review.zip"
    result = build_bundle(tmp_path, target)
    assert result["detached_sha256_ok"]
    with zipfile.ZipFile(target) as z:
        assert b"<USER_PROFILE>" in z.read("reports/phase_003a/REPORT.md")
        assert not any(n.startswith("outputs/") for n in z.namelist())
    with pytest.raises(FileExistsError):
        build_bundle(tmp_path, target)
    with zipfile.ZipFile(target) as z:
        members = {n: z.read(n) for n in z.namelist()}
    members["reports/phase_003a/REPORT.md"] = b"tampered"
    with zipfile.ZipFile(target, "w") as z:
        for name, content in members.items():
            z.writestr(name, content)
    with pytest.raises(ValueError, match="Manifest"):
        verify_bundle(target)


def test_pcd_dimensions_must_agree_with_point_count():
    data = serialize_pcd(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="count"):
        parse_pcd(data.replace(b"WIDTH 2", b"WIDTH 1"))


def test_selection_rejects_nonfinite_audit_duration():
    rows = [
        {"take": str(i), "activity": a, "duration_session_s": "nan"}
        for i, a in enumerate(["standing", "walking", "sitting", "lying"])
    ]
    with pytest.raises(ValueError, match="Finite"):
        select_recordings(rows)


def test_alignment_state_exhaustion_is_not_a_truncated_success():
    with pytest.raises(ValueError, match="budget"):
        monotone_alignment([[1, 2]], maximum_states=1)
