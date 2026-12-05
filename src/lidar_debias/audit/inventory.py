"""Complete per-file, per-take and per-frame internal audit; one cloud at a time."""

import csv
import hashlib
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .annotations import (
    duplicate_values,
    read_json,
    read_jsonl,
    safe_reference,
    schema_inventory,
)
from .common import ACTIVITIES, issue, numeric, write_csv, write_json
from .geometry import roi_statistics
from .pcap import inspect_pcap
from .pcd_reader import quality, read_pcd
from .spatial import voxel_jaccard
from .temporal import summarize_timestamps
from .tracking import provisional_bounds, selected_track

CORE = {
    "calibration.json",
    "events.jsonl",
    "frames.jsonl",
    "labels.csv",
    "raw.pcap",
    "session.json",
    "workstation_zones.json",
}


def inspect_index(path, frames_path, issues, take):
    if not path.is_file():
        return {"index_present": False, "index_records": 0, "index_bad_records": 0}
    payload = path.read_bytes()
    bad = int(len(payload) % 16 != 0)
    entries = len(payload) // 16
    offset = 0
    number = -1
    with frames_path.open("rb") as stream:
        for number, line in enumerate(stream):
            if number >= entries:
                bad += 1
                break
            saved_offset, length = struct.unpack_from("<QQ", payload, number * 16)
            if saved_offset != offset or length not in {len(line), len(line.rstrip(b"\r\n"))}:
                bad += 1
            offset += len(line)
    if entries != number + 1:
        bad += 1
    if bad:
        issue(issues, "MEDIUM", "invalid_frame_index", take, detail=f"{bad} mismatches")
    return {"index_present": True, "index_records": entries, "index_bad_records": bad}


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def audit_dataset(root: Path, config: dict, output: Path):
    data = root / config["dataset_root"]
    issues, inventory, frames_out, takes_out, pcap_out, calibrations = [], [], [], [], [], []
    schemas = Counter()
    header_layouts = Counter()
    baseline_hashes = dict(
        (name, digest)
        for digest, name in (
            line.split("  ", 1)
            for line in (root / config["input_manifest"]).read_text().splitlines()
        )
    )
    duplicate_hashes = defaultdict(list)
    seen_recording_ids = defaultdict(list)
    empty_fields = Counter()
    all_intervals = []
    unexpected_dirs = []
    directories = sorted(
        (p for p in data.iterdir() if p.is_dir()),
        key=lambda p: (
            (0, int(p.name[4:]))
            if p.name.startswith("take") and p.name[4:].isdigit()
            else (1, p.name)
        ),
    )
    for path in sorted(data.rglob("*")):
        if path.is_file():
            relative = path.relative_to(data)
            take = relative.parts[0] if len(relative.parts) > 1 else ""
            inventory.append(
                {
                    "path": relative.as_posix(),
                    "take": take,
                    "role": "pcd_frame" if path.suffix.lower() == ".pcd" else path.name,
                    "bytes": path.stat().st_size,
                    "empty": path.stat().st_size == 0,
                    "readable_at_preservation_gate": True,
                }
            )
            if path.stat().st_size == 0:
                issue(issues, "MEDIUM", "empty_file", take, field=relative.as_posix())
    for take_number, folder in enumerate(directories, 1):
        take = folder.name
        if not take.startswith("take") or not take[4:].isdigit():
            unexpected_dirs.append(take)
            issue(issues, "MEDIUM", "unexpected_directory", take)
        names = {p.name for p in folder.iterdir() if p.is_file()}
        for name in CORE - names:
            issue(issues, "HIGH", "missing_core_file", take, field=name)
        for name in names - CORE - {"frame_index.bin"}:
            issue(issues, "LOW", "unexpected_take_file", take, field=name)
        session = read_json(folder / "session.json", issues, take)
        calibration = read_json(folder / "calibration.json", issues, take)
        zones = read_json(folder / "workstation_zones.json", issues, take)
        annotations = read_jsonl(folder / "frames.jsonl", issues, take)
        events = read_jsonl(folder / "events.jsonl", issues, take)
        for name, value in (("session", session), ("calibration", calibration), ("zones", zones)):
            schema_inventory(value, schemas, name)
        for value in annotations:
            schema_inventory(value, schemas, "frames")
        for value in events:
            schema_inventory(value, schemas, "events")
        try:
            with (folder / "labels.csv").open(newline="", encoding="utf-8-sig") as stream:
                labels = list(csv.DictReader(stream))
        except (OSError, csv.Error) as exc:
            labels = []
            issue(issues, "HIGH", "csv_unreadable", take, field="labels.csv", detail=exc)
        for row in labels:
            for key, value in row.items():
                schemas[f"labels.{key}", type(value).__name__] += 1
                if value in (None, ""):
                    empty_fields[f"labels.{key}"] += 1
        by_path, labels_by_path = defaultdict(list), defaultdict(list)
        for record in annotations:
            by_path[record.get("pcdPath")].append(record)
        for row in labels:
            labels_by_path[row.get("pcd_path")].append(row)
        for name, values in (
            ("jsonl_frame_id", [r.get("frameId") for r in annotations]),
            ("jsonl_pcd_path", [r.get("pcdPath") for r in annotations]),
            ("csv_frame_id", [r.get("frame_id") for r in labels]),
            ("csv_pcd_path", [r.get("pcd_path") for r in labels]),
        ):
            for value, count in duplicate_values(values).items():
                issue(
                    issues,
                    "HIGH",
                    "duplicate_annotation_identifier",
                    take,
                    field=name,
                    detail=f"{value}: {count}",
                )
        for record in annotations:
            reference = record.get("pcdPath")
            try:
                if not safe_reference(folder, reference).is_file():
                    issue(
                        issues,
                        "HIGH",
                        "missing_referenced_pcd",
                        take,
                        record.get("frameId"),
                        "pcdPath",
                        reference,
                    )
            except ValueError as exc:
                issue(
                    issues,
                    "HIGH",
                    "unsafe_pcd_reference",
                    take,
                    record.get("frameId"),
                    "pcdPath",
                    exc,
                )
        for reference in set(labels_by_path) - set(by_path):
            issue(issues, "HIGH", "csv_without_jsonl", take, field="pcd_path", detail=reference)
        clouds = sorted(folder.rglob("*.pcd"))
        take_frames = []
        previous_xyz = previous_center = previous_stamp = previous_track = None
        active_events = sorted(
            (e for e in events if numeric(e.get("timestamp")) is not None),
            key=lambda e: e["timestamp"],
        )
        event_cursor = 0
        event_state = {}
        for path in clouds:
            relative = path.relative_to(folder).as_posix()
            records = by_path.get(relative, [])
            annotation = records[0] if records else {}
            operator = annotation.get("operator")
            if not isinstance(operator, dict):
                operator = {}
            automatic = annotation.get("automatic")
            if not isinstance(automatic, dict):
                automatic = {}
            if not records:
                issue(issues, "HIGH", "orphan_pcd", take, path.name)
            frame = annotation.get("frameId")
            activity = operator.get("activity")
            stamp = numeric(annotation.get("timestamp"))
            row = {
                "take": take,
                "export_index": len(take_frames) + 1,
                "frame_id": frame,
                "pcd_path": path.relative_to(root).as_posix(),
                "activity": activity,
                "participant_id": operator.get("participant"),
                "day": session.get("day"),
                "room": session.get("room"),
                "session_id": session.get("session"),
                "timestamp_ms": stamp,
                "relative_ms": numeric(annotation.get("relativeMs")),
                "selected_track_id": operator.get("trackId"),
                "track_visible": operator.get("trackVisible"),
                "ground_truth_geometry_verified": annotation.get("groundTruthGeometryVerified"),
                "intended_destination": operator.get("destination"),
                "current_workstation": automatic.get("currentPc"),
                "annotation_provenance": session.get("labelSource"),
                "automatic_posture_model": automatic.get("analytics", {}).get("postureModel"),
                "pcd_valid": False,
                "center_x_m": None,
                "center_y_m": None,
                "center_z_m": None,
                "roi_points": None,
                "roi_valid": False,
            }
            if activity not in ACTIVITIES:
                issue(
                    issues, "HIGH", "missing_or_invalid_activity", take, frame, "activity", activity
                )
            if operator.get("participant") != session.get("participant"):
                issue(issues, "MEDIUM", "participant_inconsistent", take, frame)
            if stamp is None or stamp <= 0:
                issue(issues, "HIGH", "invalid_timestamp", take, frame)
            if stamp is not None and row["relative_ms"] is not None:
                start = numeric(session.get("startedAt"))
                if start is not None and stamp - start != row["relative_ms"]:
                    issue(issues, "MEDIUM", "relative_timestamp_mismatch", take, frame)
            while (
                stamp is not None
                and event_cursor < len(active_events)
                and active_events[event_cursor]["timestamp"] <= stamp
            ):
                event = active_events[event_cursor]
                for field in ("activity", "trackId"):
                    if field in event:
                        event_state[field] = event[field]
                event_cursor += 1
            for field in ("activity", "trackId"):
                if field in event_state and event_state[field] != operator.get(field):
                    issue(
                        issues,
                        "MEDIUM",
                        "event_annotation_mismatch",
                        take,
                        frame,
                        field,
                        f"event={event_state[field]}, annotation={operator.get(field)}",
                    )
            state, selected = selected_track(annotation)
            row["tracking_state"] = state
            if state == "MALFORMED_OR_UNAVAILABLE":
                issue(issues, "MEDIUM", "malformed_tracking", take, frame)
            if isinstance(operator.get("trackVisible"), bool):
                if operator["trackVisible"] != (state == "MATCHED"):
                    issue(issues, "LOW", "visibility_binding_disagreement", take, frame)
            bounds = provisional_bounds(selected) if selected is not None else None
            if selected is not None:
                row["automatic_track_points"] = numeric(selected.get("points"))
                row["automatic_track_label"] = selected.get("label")
                row["automatic_posture"] = selected.get("posture")
                row["automatic_predicted_identity"] = selected.get("personId")
                row["automatic_top_height"] = numeric(selected.get("topHeight"))
                try:
                    center = np.asarray(selected.get("center"), dtype=float)
                    if center.shape == (3,) and np.isfinite(center).all():
                        for index, axis in enumerate("xyz"):
                            row[f"center_{axis}_m"] = float(center[index])
                        row["sensor_distance_m"] = float(np.linalg.norm(center))
                        row["horizontal_distance_m"] = float(np.linalg.norm(center[:2]))
                        row["azimuth_deg"] = float(np.degrees(np.arctan2(center[1], center[0])))
                        if (
                            previous_center is not None
                            and stamp is not None
                            and previous_stamp is not None
                            and stamp > previous_stamp
                        ):
                            speed = float(
                                np.linalg.norm(center - previous_center)
                                / ((stamp - previous_stamp) / 1000)
                            )
                            row["center_step_speed_m_s"] = speed
                            row["same_selected_track_as_previous_center"] = (
                                operator.get("trackId") == previous_track
                            )
                            if speed > config["track_jump_speed_m_s"]:
                                issue(
                                    issues,
                                    "LOW",
                                    "provisional_track_jump",
                                    take,
                                    frame,
                                    detail=(
                                        f"{speed:.3f} m/s; same ID="
                                        f"{row['same_selected_track_as_previous_center']}"
                                    ),
                                )
                        previous_center, previous_stamp, previous_track = (
                            center,
                            stamp,
                            operator.get("trackId"),
                        )
                except (ValueError, TypeError):
                    issue(issues, "MEDIUM", "invalid_track_center", take, frame)
                if bounds is None:
                    issue(issues, "MEDIUM", "invalid_automatic_region", take, frame)
            csv_records = labels_by_path.get(relative, [])
            if not csv_records:
                issue(issues, "HIGH", "missing_csv_annotation", take, frame)
            else:
                expected = {
                    "timestamp_ms": annotation.get("timestamp"),
                    "relative_ms": annotation.get("relativeMs"),
                    "frame_id": frame,
                    "pcd_path": relative,
                    "participant_id": operator.get("participant"),
                    "session_id": session.get("session"),
                    "day": session.get("day"),
                    "activity": activity,
                    "track_id": operator.get("trackId"),
                    "intended_pc": operator.get("destination"),
                    "current_pc": automatic.get("currentPc"),
                    "track_visible": operator.get("trackVisible"),
                    "point_count": annotation.get("pointCount"),
                    "track_point_count": selected.get("points") if selected else None,
                }
                for field, value in expected.items():
                    if csv_records[0].get(field) != csv_value(value):
                        issue(
                            issues,
                            "HIGH",
                            "csv_jsonl_mismatch",
                            take,
                            frame,
                            field,
                            f"CSV={csv_records[0].get(field)!r}; JSONL={value!r}",
                        )
                row["csv_annotation_source"] = csv_records[0].get("annotation_source")
            for field, value in operator.items():
                if value is None or value == "":
                    empty_fields[f"operator.{field}"] += 1
            digest = baseline_hashes.get(path.relative_to(root).as_posix())
            duplicate_hashes[digest].append((take, relative))
            try:
                parsed = read_pcd(path)
                stats, xyz = quality(parsed)
                row.update(stats)
                row["pcd_valid"] = True
                layout = json.dumps(parsed.header, sort_keys=True)
                # Layout signature excludes frame-dependent dimensions/point counts.
                layout = json.dumps(
                    {k: v for k, v in parsed.header.items() if k not in {"POINTS", "WIDTH"}},
                    sort_keys=True,
                )
                header_layouts[layout] += 1
                if stats["points"] != annotation.get("pointCount"):
                    issue(issues, "HIGH", "pcd_annotation_point_count", take, frame)
                for field in ("empty", "nonfinite_points"):
                    if stats[field]:
                        issue(issues, "HIGH", "pcd_" + field, take, frame, detail=stats[field])
                if bounds is not None:
                    roi, _ = roi_statistics(xyz, *bounds)
                    row.update(roi)
                count = min(len(xyz), config.get("near_duplicate_max_points", 1024))
                sample = xyz[np.linspace(0, len(xyz) - 1, count, dtype=int)] if count else xyz
                if previous_xyz is not None:
                    row["consecutive_voxel_jaccard_approx"] = voxel_jaccard(
                        previous_xyz, sample, config["near_duplicate_voxel_m"]
                    )
                previous_xyz = sample.copy()
            except (OSError, ValueError, KeyError) as exc:
                issue(issues, "HIGH", "pcd_read_failure", take, frame, relative, exc)
            take_frames.append(row)
        frames_out.extend(take_frames)
        timestamps = [r["timestamp_ms"] for r in take_frames]
        temporal, intervals = summarize_timestamps(timestamps, large_gap_ms=config["large_gap_ms"])
        all_intervals.extend(
            {"take": take, "activity": session.get("activity"), "interval_ms": float(v)}
            for v in intervals
        )
        states = Counter(r["tracking_state"] for r in take_frames)
        activities = sorted(set(r["activity"] or "<MISSING>" for r in take_frames))
        if len(activities) > 1:
            issue(issues, "MEDIUM", "multiple_activities_in_take", take, detail=activities)
        if temporal["negative_intervals"] or temporal["duplicate_timestamps"]:
            issue(issues, "HIGH", "nonmonotonic_or_duplicate_timestamps", take, detail=temporal)
        if (
            session.get("frames") != len(annotations)
            or len(annotations) != len(clouds)
            or len(labels) != len(clouds)
        ):
            issue(
                issues,
                "HIGH",
                "frame_count_mismatch",
                take,
                detail=(
                    f"PCD={len(clouds)}, JSONL={len(annotations)}, CSV={len(labels)}, "
                    f"session={session.get('frames')}"
                ),
            )
        point_sum = sum(r.get("points", 0) for r in take_frames)
        if session.get("points") != point_sum:
            issue(issues, "HIGH", "session_point_count_mismatch", take)
        if session.get("missingTrackFrames") != states["SELECTED_ABSENT"]:
            issue(
                issues,
                "MEDIUM",
                "session_missing_track_count_mismatch",
                take,
                detail=(
                    f"session={session.get('missingTrackFrames')}, "
                    f"absent={states['SELECTED_ABSENT']}"
                ),
            )
        if session.get("activitiesPresent") != activities:
            issue(issues, "MEDIUM", "session_activity_inventory_mismatch", take)
        if (folder / "frame_index.bin").is_file() and (folder / "frames.jsonl").is_file():
            index = inspect_index(folder / "frame_index.bin", folder / "frames.jsonl", issues, take)
        else:
            index = {"index_present": False, "index_records": 0, "index_bad_records": 0}
        capture = inspect_pcap(folder / "raw.pcap")
        pcap_out.append({"take": take, **capture})
        if capture.get("packets") != session.get("packets"):
            issue(
                issues,
                "MEDIUM",
                "pcap_session_packet_count_mismatch",
                take,
                detail=f"observed={capture.get('packets')}, session={session.get('packets')}",
            )
        if (
            not capture.get("readable")
            or capture["truncated_records"]
            or capture["malformed_records"]
        ):
            issue(issues, "HIGH", "pcap_framing_problem", take, detail=capture)
        angles = [calibration.get("verticalAnglesDeg"), calibration.get("horizontalAnglesDeg")]
        valid_angles = all(
            isinstance(a, list) and len(a) == 16 and all(numeric(v) is not None for v in a)
            for a in angles
        )
        cal_static = {
            k: calibration.get(k)
            for k in (
                "verticalAnglesDeg",
                "horizontalAnglesDeg",
                "dualReturn",
                "sensor",
                "coordinates",
                "decoder",
                "timestamps",
                "pcap",
            )
        }
        signature = hashlib.sha256(json.dumps(cal_static, sort_keys=True).encode()).hexdigest()
        calibrations.append(
            {
                "take": take,
                "valid_16_channel_angle_arrays": valid_angles,
                "vertical_angles_deg": angles[0],
                "horizontal_angles_deg": angles[1],
                "return_mode_dual": calibration.get("dualReturn"),
                "static_configuration_sha256": signature,
                "metadata": cal_static,
            }
        )
        if not valid_angles:
            issue(issues, "HIGH", "invalid_calibration_angles", take)
        started, ended = numeric(session.get("startedAt")), numeric(session.get("endedAt"))
        take_row = {
            "take": take,
            "acquisition_order": take_number,
            "recording_id": session.get("id"),
            "participant_id": session.get("participant"),
            "session_id": session.get("session"),
            "day": session.get("day"),
            "room": session.get("room"),
            "activity": session.get("activity"),
            "activities_observed": activities,
            "jsonl_records": len(annotations),
            "csv_rows": len(labels),
            "pcd_files": len(clouds),
            "total_points": point_sum,
            "duration_session_s": session.get("durationSeconds"),
            "duration_start_end_s": (ended - started) / 1000
            if started is not None and ended is not None
            else None,
            "active_session_s": session.get("activeSeconds"),
            "paused_session_s": session.get("pausedSeconds"),
            "planned_duration_s": session.get("plannedDuration"),
            "nominal_sample_hz": session.get("sampleHz"),
            "reported_actual_sample_hz": session.get("actualSampleHz"),
            "review": session.get("review"),
            "status": session.get("status"),
            "consent_metadata_flag": session.get("consent"),
            "workstation_zones": len(zones.get("zones", [])),
            "event_types": dict(Counter(e.get("type") for e in events)),
            "pause_events": sum(e.get("type") == "pause" for e in events),
            "resume_events": sum(e.get("type") == "resume" for e in events),
            "selected_track_changes": sum(
                a.get("selected_track_id") != b.get("selected_track_id")
                for a, b in zip(take_frames, take_frames[1:], strict=False)
            ),
            "first_source_frame_id": annotations[0].get("frameId") if annotations else None,
            "last_source_frame_id": annotations[-1].get("frameId") if annotations else None,
            **temporal,
            **index,
            **{f"tracking_{k}": v for k, v in states.items()},
        }
        takes_out.append(take_row)
        seen_recording_ids[session.get("id")].append(take)
        if take_number % 10 == 0 or take_number == len(directories):
            print(
                f"Audited {take_number}/{len(directories)} takes; "
                f"{len(frames_out)} PCD files; {len(issues)} issues",
                flush=True,
            )
            write_json(
                output / "PROGRESS.json",
                {
                    "takes": take_number,
                    "frames": len(frames_out),
                    "issues": len(issues),
                    "last_take": take,
                },
            )
    tables = output / "tables"
    write_csv(tables / "dataset_inventory.csv", inventory)
    write_csv(tables / "take_inventory.csv", takes_out)
    write_csv(tables / "frame_inventory.csv", frames_out)
    write_csv(
        tables / "annotation_discrepancies.csv",
        [
            r
            for r in issues
            if r["category"]
            not in {"pcd_read_failure", "pcap_framing_problem", "provisional_track_jump"}
        ],
    )
    write_csv(tables / "pcap_summary.csv", pcap_out)
    write_csv(tables / "calibration_summary.csv", calibrations)
    write_csv(tables / "temporal_intervals.csv", all_intervals)
    write_csv(tables / "data_quality_issues.csv", issues)
    write_csv(
        tables / "schema_inventory.csv",
        [{"field": key, "type": kind, "count": n} for (key, kind), n in sorted(schemas.items())],
    )
    write_csv(
        tables / "unpopulated_fields.csv",
        [{"field": key, "empty_records": n} for key, n in sorted(empty_fields.items())],
    )
    duplicates = [
        {"sha256": key, "copies": len(values), "locations": values}
        for key, values in duplicate_hashes.items()
        if len(values) > 1
    ]
    duplicates.extend(
        {"recording_id": key, "copies": len(values), "takes": values}
        for key, values in seen_recording_ids.items()
        if len(values) > 1
    )
    write_csv(tables / "duplicate_summary.csv", duplicates)
    write_json(output / "header_layouts.json", dict(header_layouts))
    return {
        "inventory": inventory,
        "frames": frames_out,
        "takes": takes_out,
        "intervals": all_intervals,
        "issues": issues,
        "pcaps": pcap_out,
        "calibrations": calibrations,
        "duplicates": duplicates,
        "unexpected_directories": unexpected_dirs,
    }
