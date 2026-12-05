"""Prepare the bounded pilot;fail closed before selecting/opening participant recordings.

The current backend is a first-party synthetic preparation prototype. A reference
execution backend must be separately cleared/validated before any real-data run.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from lidar_debias.decoder_validation.governance import execution_blockers
from lidar_debias.reproducibility import config_hash, load_config, sha256_file

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "reconstructed_scan_inventory.csv": [
        "scan",
        "callback_index",
        "boundary_status",
        "point_count",
        "status",
    ],
    "frame_alignment.csv": ["original_index", "reconstructed_index", "status"],
    "geometric_equivalence.csv": [
        "original_index",
        "point_count_equal",
        "ordered_equal",
        "multiset_equal",
    ],
    "temporal_equivalence.csv": ["original_index", "host_difference_ns", "status"],
    "provenance_validation.csv": [
        "scan",
        "new_points_traceable",
        "original_row_ownership",
        "physical_indexing",
    ],
    "boundary_case_analysis.csv": ["scan", "classification", "evaluable"],
    "mismatch_inventory.csv": ["original_index", "reason", "status"],
}


def prepare(config_path):
    config = load_config(config_path)
    report = ROOT / config["report_root"]
    output = ROOT / config["output_root"]
    if (report / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed phase;use an authorized revision")
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    blockers = execution_blockers(config, ROOT)
    if config["backend"] == "first_party_preparation_prototype_not_reference_validated":
        # No silent use of the numerical preparation port on participant data.
        blockers.append("reference_execution_backend_not_cleared_and_validated")
    if not blockers:
        raise RuntimeError(
            "No operational reference backend is implemented in this preparation runner"
        )
    source_root = ROOT / config["reference_source_cache"]
    source_files = [
        "src/decoder.js",
        "src/recorder.js",
        "src/acquire.js",
        "src/pcap.js",
        "src/replay.js",
        "provenance.json",
        "package.json",
        "LICENSE_NOTICE.txt",
    ]
    previous = json.loads(
        (ROOT / "reports/phase_002b/SOURCE_PROVENANCE.json").read_text(encoding="utf-8")
    )
    expected = {
        row.get("member", "").removeprefix("WorkLiDAR-201 Collection/"): row["sha256"]
        for row in previous["sources"]
        if row.get("member")
    }
    entries = []
    for name in source_files:
        path = source_root / name
        if not path.is_file():
            blockers.append("missing_pinned_source:" + name)
            continue
        digest = sha256_file(path)
        if name in expected and digest != expected[name]:
            blockers.append("pinned_source_hash_mismatch:" + name)
        entries.append(
            {
                "member": name,
                "sha256": digest,
                "executed": False,
                "prior_phase_hash_matched": digest == expected[name] if name in expected else None,
            }
        )
    manifest = {
        "repository": "https://github.com/Soufnex/WorkLiDAR201",
        "commit": config["source_commit"],
        "release": config["source_release"],
        "files": entries,
        "reference_code_executed": False,
        "decoder_module_dependencies": (
            "No require/import in inspected decoder.js;Buffer runtime only"
        ),
        "unrelated_cli_not_loaded": ["acquire.js", "tracker.js", "identity.js"],
        "software_use_conditions": "UNRESOLVED_PACKAGE_NOTICE_VS_REPOSITORY_LICENSE",
        "historical_implementation_identity": "NOT_ESTABLISHED_BY_REFACTOR_COMMIT_ALONE",
    }
    (output / "decoder_source_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    public_source = {**manifest, "files": entries}
    (report / "DECODER_SOURCE_MANIFEST.json").write_text(
        json.dumps(public_source, indent=2) + "\n", encoding="utf-8"
    )
    selection = {
        "status": "NOT_SELECTED_PREREQUISITES_UNESTABLISHED",
        "selected_takes": [],
        "actual_selected_count": 0,
        "maximum_permitted": 6,
        "selection_rule": [
            "first standing",
            "first walking",
            "first sitting",
            "first lying",
            "shortest duration,ties by original relative path",
            "last overall",
        ],
        "deduplication": "No replacement",
        "config_sha256": config_hash(config),
        "hash_recorded_before_any_decoder_execution": True,
        "audited_metadata_rows_read_for_selection": 0,
        "not_an_experimental_partition": True,
    }
    (output / "selected_take_manifest.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    (report / "PILOT_SELECTION.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    for name, fields in TABLES.items():
        (output / name).write_text(",".join(fields) + "\n", encoding="utf-8")
    status = {
        "phase": "003a",
        "execution_status": "NOT_EXECUTED",
        "block_code": "BLOCKED_GOVERNANCE",
        "additional_software_blocker": "SOFTWARE_USE_CONDITIONS_NOT_ESTABLISHED",
        "scientific_outcome": "BLOCKED",
        "blockers": blockers,
        "author_authorization": "OBTAINED_REPORTED_BY_PROJECT_LEADER",
        "selected_take_count": 0,
        "takes_decoded": 0,
        "original_frames_compared": 0,
        "original_exported_frames_in_selected_takes": None,
        "reconstructed_scan_callbacks": 0,
        "reconstructed_points": 0,
        "evaluable_interior_frames": None,
        "exact_matches": None,
        "multiset_matches": None,
        "conditional_interior_match_rate": None,
        "unconditional_matching_coverage": None,
        "geometric_discrepancies": None,
        "temporal_discrepancies": None,
        "boundary_outcomes": None,
        "packet_provenance_on_real_data": "NOT_MEASURED",
        "physical_sensor_accuracy": "UNVERIFIED",
        "real_recording_files_opened_for_decoding": 0,
        "empty_local_tables": "NOT_RUN,not evidence of zero mismatches",
        "scratch_pointclouds_written": 0,
        "config_sha256": config_hash(config),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    for path in [output / "execution_status.json", report / "RECONSTRUCTION_RESULTS.json"]:
        path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    (output / "computational_resource_summary.json").write_text(
        json.dumps(
            {
                "scope": "REAL_DATA_PILOT",
                "execution_status": "NOT_EXECUTED",
                "wall_seconds": None,
                "cpu_seconds": None,
                "peak_memory_bytes": None,
                "decoded_points": 0,
                "note": "Preparation/test resources recorded separately during finalization",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "outcome": "BLOCKED",
                "block_code": status["block_code"],
                "actual_selected_count": 0,
                "blockers": blockers,
            },
            indent=2,
        )
    )
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase_003a.yaml")
    args = parser.parse_args()
    prepare(args.config)
