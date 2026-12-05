"""Bounded clean reference replay with private streaming point/provenance scratch."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from lidar_debias.decoder_validation.calibration_validation import validate_snapshot
from lidar_debias.decoder_validation.governance import deny_network, select_recordings
from lidar_debias.decoder_validation.pcap_reader import iter_packets
from lidar_debias.decoder_validation.pcd_equivalence import compare_pcd, fingerprints, parse_pcd
from lidar_debias.decoder_validation.reference_backend import ReferenceBackend
from lidar_debias.decoder_validation.review_package import verify_history
from lidar_debias.decoder_validation.scan_alignment import monotone_alignment
from lidar_debias.reproducibility import config_hash, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_003a_r1"
REPORT = ROOT / "reports/phase_003a_r1"
SOURCE = ROOT / "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def table(name, rows, fields):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    config = json.loads((ROOT / "configs/phase_003a_r1.json").read_text(encoding="utf-8"))
    for key in [
        "dataset_processing",
        "applicable_consent_conditions_confirmed",
        "no_outstanding_institutional_conditions_confirmed",
        "reference_decoder_internal_use",
    ]:
        if config.get(key) is not True:
            raise PermissionError(key)
    if (OUT / "selected_take_manifest.json").exists():
        raise FileExistsError("Preserve execution")
    baseline = {}
    for folder in [
        "reports/phase_000",
        "reports/phase_001",
        "reports/phase_002",
        "reports/phase_002b",
        "reports/phase_003a",
        "artifacts",
    ]:
        for p in (ROOT / folder).rglob("*"):
            if p.is_file():
                baseline[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    write_json(REPORT / "PRESERVATION_BASELINE.json", baseline)
    with (ROOT / "outputs/phase_001/tables/take_inventory.csv").open(encoding="utf-8") as f:
        selected = select_recordings(list(csv.DictReader(f)))
    write_json(
        OUT / "selected_take_manifest.json",
        {
            "config_sha256": config_hash(config),
            "selected": selected,
            "selected_count": len(selected),
            "before_replay": True,
        },
    )
    all_frames = []
    all_scans = []
    summaries = []
    packet_inventory = []
    boundary = []
    start = time.perf_counter()
    cpu = time.process_time()
    for category, item in enumerate(selected, 1):
        began = time.perf_counter()
        row = item["row"]
        take = row["take"]
        label = f"R{category:02d}"
        directory = ROOT / "data/raw/WorkLiDAR-201" / take
        scratch = OUT / "scratch" / label
        scratch.mkdir(parents=True, exist_ok=False)
        inputs = [
            directory / n for n in ["raw.pcap", "calibration.json", "session.json", "frames.jsonl"]
        ]
        inputs += sorted((directory / "point_clouds").glob("*.pcd"))
        hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in inputs}
        write_json(scratch / "input_hashes_before.json", hashes)
        calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
        validate_snapshot(calibration)
        originals = []
        byhash = {}
        with (directory / "frames.jsonl").open(encoding="utf-8") as f:
            for index, line in enumerate(f):
                metadata = json.loads(line)
                path = directory / metadata["pcdPath"]
                points, _ = parse_pcd(path.read_bytes())
                fp = fingerprints(points)
                record = {
                    "category": label,
                    "index": index,
                    "path": path,
                    "timestamp": metadata["timestamp"],
                    "points": len(points),
                    "fingerprints": fp,
                    "candidates": [],
                }
                originals.append(record)
                byhash.setdefault(fp["multiset"], []).append(index)
        scans = []
        last_export = 0
        packets = 0
        msop = 0
        difop = 0
        cal_errors = 0
        with ReferenceBackend(ROOT, SOURCE) as decoder, (directory / "raw.pcap").open("rb") as f:
            decoder.calibration(calibration)
            for packet in iter_packets(f):
                packets += 1
                kind = "MSOP" if packet.payload[:4] == bytes.fromhex("55aa055a") else "DIFOP"
                msop += kind == "MSOP"
                difop += kind == "DIFOP"
                packet_inventory.append(
                    {
                        "category": label,
                        "packet": packet.ordinal,
                        "host_timestamp_ns": packet.timestamp_ns,
                        "kind": kind,
                    }
                )
                result = decoder.push(packet)
                cal_errors += result["calibrationError"] is not None
                for scan in result["completed"]:
                    points = scan.pop("points")
                    ownership = scan.pop("ownership")
                    assert len(points) == len(ownership)
                    assert np.all(ownership[:, 0] >= 1) and np.all(
                        ownership[:, 0] <= packet.ordinal
                    )
                    assert np.all(ownership[:, 1] < 12) and np.all(ownership[:, 2] < 32)
                    assert np.all(ownership[:, 3] == ownership[:, 2] % 16)
                    assert np.all(ownership[:, 5] == scan["segment"])
                    assert np.all(ownership[:, 6] > 0)
                    index = len(scans)
                    scan["index"] = index
                    scan["category"] = label
                    scan["point_count"] = len(points)
                    scan["packet_end"] = packet.ordinal
                    scan["packet_start"] = int(ownership[:, 0].min())
                    scan["sampled"] = (
                        scan["timestamp"] - last_export
                        >= 1000 / float(row["nominal_sample_hz"]) - 5
                    )
                    if scan["sampled"]:
                        last_export = scan["timestamp"]
                    scan["fingerprints"] = fingerprints(points)
                    np.savez_compressed(
                        scratch / f"scan_{index:05d}.npz", xyzi=points, ownership=ownership
                    )
                    for original_index in byhash.get(scan["fingerprints"]["multiset"], []):
                        originals[original_index]["candidates"].append(index)
                    scans.append(scan)
            status = decoder.request({"kind": "status"})
        assignment = monotone_alignment([r["candidates"] for r in originals])
        results = []
        for original, aligned in zip(originals, assignment["rows"], strict=True):
            entry = {
                "category": label,
                "original_index": original["index"],
                "alignment": aligned["status"],
                "scan_index": aligned["reconstructed_index"],
                "original_points": original["points"],
                "status": "UNMATCHED",
                "boundary": "UNKNOWN_NO_COUNTERPART",
                "evaluable": False,
            }
            if aligned["status"] == "UNIQUE":
                scan = scans[aligned["reconstructed_index"]]
                with np.load(scratch / f"scan_{scan['index']:05d}.npz") as archive:
                    comparison = compare_pcd(original["path"].read_bytes(), archive["xyzi"])
                entry.update(comparison)
                entry.update(
                    boundary=scan["boundary"],
                    evaluable=scan["segment"] > 1,
                    timestamp_difference_ms=original["timestamp"] - scan["timestamp"],
                    export_policy_selected=scan["sampled"],
                    new_point_provenance_traceable=True,
                )
            results.append(entry)
        exact = sum(r.get("ordered_float32_xyzi_equal", False) for r in results)
        multi = sum(r.get("status") == "MULTISET_EQUIVALENT" for r in results)
        evaluable = sum(r["evaluable"] for r in results)
        matched_interior = sum(
            r["evaluable"] and r["status"] in ["EXACT_ORDERED", "MULTISET_EQUIVALENT"]
            for r in results
        )
        summary = {
            "category": label,
            "activity": row["activity"],
            "original_frames": len(originals),
            "scan_callbacks": len(scans),
            "exact": exact,
            "multiset": multi,
            "evaluable": evaluable,
            "matched_interior": matched_interior,
            "unmatched": sum(r["status"] == "UNMATCHED" for r in results),
            "ambiguous": sum(r["alignment"] == "AMBIGUOUS" for r in results),
            "timestamp_exact": sum(r.get("timestamp_difference_ms") == 0 for r in results),
            "export_selected_matches": sum(r.get("export_policy_selected", False) for r in results),
            "duplicate_ambiguous_frames": sum(
                r.get("ambiguous_rows_from_geometry", 0) > 0 for r in results
            ),
            "tail_points": status["bufferedPoints"],
            "packets": packets,
            "msop": msop,
            "difop": difop,
            "calibration_error_observations": cal_errors,
            "wall_seconds": time.perf_counter() - began,
        }
        for name, digest in hashes.items():
            if sha256_file(ROOT / name) != digest:
                raise ValueError("Input changed")
        all_frames.extend(results)
        all_scans.extend(scans)
        summaries.append(summary)
        boundary.extend(
            [
                {"category": label, "classification": "INITIAL_UNKNOWN", "count": 1},
                {
                    "category": label,
                    "classification": "INCOMPLETE_TAIL",
                    "points": status["bufferedPoints"],
                },
            ]
        )
        write_json(OUT / "progress.json", summaries)
        print(json.dumps(summary), flush=True)
    totals = {
        key: sum(r[key] for r in summaries)
        for key in [
            "original_frames",
            "scan_callbacks",
            "exact",
            "multiset",
            "evaluable",
            "matched_interior",
            "unmatched",
            "ambiguous",
            "timestamp_exact",
            "export_selected_matches",
            "duplicate_ambiguous_frames",
            "packets",
            "msop",
            "difop",
        ]
    }
    totals.update(
        selected_takes=len(selected),
        conditional_interior_rate=totals["matched_interior"] / totals["evaluable"]
        if totals["evaluable"]
        else None,
        unconditional_coverage=(totals["exact"] + totals["multiset"]) / totals["original_frames"],
        wall_seconds=time.perf_counter() - start,
        parent_cpu_seconds=time.process_time() - cpu,
        input_hashes_before_after_equal=True,
        per_recording=summaries,
    )
    totals["scientific_outcome"] = (
        "PARTIAL_PASS" if totals["exact"] + totals["multiset"] else "FAIL"
    )
    write_json(REPORT / "RECONSTRUCTION_RESULTS.json", totals)
    write_json(OUT / "all_frame_results.json", all_frames)
    table(
        "frame_alignment.csv",
        all_frames,
        ["category", "original_index", "scan_index", "alignment", "status"],
    )
    table("geometric_equivalence.csv", all_frames, list(all_frames[0]))
    table(
        "temporal_equivalence.csv",
        all_frames,
        ["category", "original_index", "timestamp_difference_ms", "export_policy_selected"],
    )
    table(
        "provenance_validation.csv",
        all_frames,
        [
            "category",
            "original_index",
            "new_point_provenance_traceable",
            "ambiguous_rows_from_geometry",
        ],
    )
    table(
        "boundary_case_analysis.csv",
        all_frames,
        ["category", "original_index", "boundary", "evaluable"],
    )
    table(
        "mismatch_inventory.csv",
        [r for r in all_frames if r["status"] not in ["EXACT_ORDERED", "MULTISET_EQUIVALENT"]],
        ["category", "original_index", "alignment", "status", "boundary"],
    )
    table(
        "reconstructed_scan_inventory.csv",
        all_scans,
        [
            "category",
            "index",
            "id",
            "timestamp",
            "segment",
            "boundary",
            "point_count",
            "packet_start",
            "packet_end",
            "sampled",
        ],
    )
    table(
        "packet_inventory.csv",
        packet_inventory,
        ["category", "packet", "host_timestamp_ns", "kind"],
    )
    write_json(
        OUT / "computational_resource_summary.json",
        {
            "wall_seconds": totals["wall_seconds"],
            "parent_cpu_seconds": totals["parent_cpu_seconds"],
            "node_cpu_not_instrumented": True,
            "scratch_bytes": sum(
                p.stat().st_size for p in (OUT / "scratch").rglob("*") if p.is_file()
            ),
        },
    )
    write_json(REPORT / "PRESERVATION_RESULT.json", verify_history(ROOT, baseline))


if __name__ == "__main__":
    with deny_network():
        main()
