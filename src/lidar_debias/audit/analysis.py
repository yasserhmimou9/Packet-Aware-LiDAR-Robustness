"""Descriptive summaries of all audited frames; no classifier, tuning or frozen partitions."""

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from lidar_debias.reproducibility import code_version, config_hash

from .common import ACTIVITIES, summarize, write_csv, write_json
from .pcd_reader import read_pcd
from .spatial import grid_cell, occupancy, overlap_coefficient


def finite_summary(series):
    return summarize(pd.to_numeric(series, errors="coerce").dropna().tolist())


def flags(series):
    return (
        series.map({True: True, False: False, "True": True, "False": False})
        .fillna(False)
        .astype(bool)
    )


def holdout_candidates(frames, takes, resolutions, minimums):
    """Exhaustive axis-aligned halfspaces at observed grid boundaries; count support only.

    A take is eligible only if all its available proxy positions stay on one side.
    Fully-observed mode additionally requires positions for every frame. Crossing
    takes are unassignable for this strict descriptive family, never removed from inventory.
    """
    rows, summaries = [], []
    spatial = frames.dropna(subset=["center_x_m", "center_y_m"])
    ranges = (
        spatial.groupby("take")
        .agg(
            x_min=("center_x_m", "min"),
            x_max=("center_x_m", "max"),
            y_min=("center_y_m", "min"),
            y_max=("center_y_m", "max"),
            positions=("center_x_m", "size"),
        )
        .join(takes.set_index("take")[["activity", "pcd_files"]])
    )
    for resolution, axis, mode in itertools.product(
        resolutions, ("x", "y"), ("available", "complete")
    ):
        eligible = ranges if mode == "available" else ranges[ranges.positions == ranges.pcd_files]
        boundaries = sorted(set(np.floor(spatial[f"center_{axis}_m"] / resolution) * resolution))[
            1:
        ]
        local = []
        for boundary in boundaries:
            left = eligible[eligible[f"{axis}_max"] < boundary]
            right = eligible[eligible[f"{axis}_min"] >= boundary]
            left_counts = left.activity.value_counts().to_dict()
            right_counts = right.activity.value_counts().to_dict()
            support = min(
                [left_counts.get(a, 0) for a in ACTIVITIES]
                + [right_counts.get(a, 0) for a in ACTIVITIES]
            )
            row = {
                "grid_m": resolution,
                "axis": axis,
                "proxy_coverage_mode": mode,
                "boundary_m": float(boundary),
                "minimum_class_takes_both_sides": int(support),
                "crossing_or_unsupported_takes": len(takes) - len(left) - len(right),
            }
            for activity in ACTIVITIES:
                row[f"left_{activity}_takes"] = left_counts.get(activity, 0)
                row[f"right_{activity}_takes"] = right_counts.get(activity, 0)
            rows.append(row)
            local.append(row)
        for minimum in minimums:
            summaries.append(
                {
                    "grid_m": resolution,
                    "axis": axis,
                    "proxy_coverage_mode": mode,
                    "minimum_takes_per_class_per_side": minimum,
                    "candidate_boundaries": len(local),
                    "boundaries_meeting_support": sum(
                        r["minimum_class_takes_both_sides"] >= minimum for r in local
                    ),
                    "maximum_minimum_class_support": max(
                        (r["minimum_class_takes_both_sides"] for r in local), default=0
                    ),
                }
            )
    return rows, summaries


def analyze(root: Path, config: dict):
    output, reports = root / config["output_root"], root / config["report_root"]
    tables = output / "tables"
    write_json(
        output / "ANALYSIS_PROVENANCE.json",
        {
            "code": code_version(root),
            "config_sha256": config_hash(config),
            "input_source": "complete core audit CSV tables; immutable raw input manifest",
            "random_sampling_used": False,
        },
    )
    core = json.loads((output / "CORE_EXECUTION.json").read_text())
    if not core["completed"]:
        raise RuntimeError("Complete core audit required")
    frames = pd.read_csv(tables / "frame_inventory.csv", low_memory=False)
    takes = pd.read_csv(tables / "take_inventory.csv")
    files = pd.read_csv(tables / "dataset_inventory.csv")
    intervals = pd.read_csv(tables / "temporal_intervals.csv")
    core_issues = tables / "CORE_DATA_QUALITY_ISSUES.csv"
    if not core_issues.exists():
        core_issues.write_bytes((tables / "data_quality_issues.csv").read_bytes())
    issues = pd.read_csv(core_issues)
    pcaps = pd.read_csv(tables / "pcap_summary.csv")
    calibrations = pd.read_csv(tables / "calibration_summary.csv")
    matched = frames.tracking_state.eq("MATCHED")
    classes, tracking, quality_rows, roi_rows, temporal_classes = [], [], [], [], []
    for activity in sorted(frames.activity.dropna().unique()):
        subset = frames[frames.activity == activity]
        states = subset.tracking_state.value_counts()
        classes.append(
            {
                "activity": activity,
                "frames": len(subset),
                "takes": subset["take"].nunique(),
                "session_label_takes": int(takes.activity.eq(activity).sum()),
                "frame_fraction": len(subset) / len(frames),
            }
        )
        tracking.append(
            {
                "activity": activity,
                "frames": len(subset),
                **{
                    state: int(states.get(state, 0))
                    for state in (
                        "MATCHED",
                        "SELECTED_ABSENT",
                        "NO_SELECTION",
                        "MALFORMED_OR_UNAVAILABLE",
                    )
                },
                "matched_fraction": states.get("MATCHED", 0) / len(subset),
            }
        )
        record = {"activity": activity, "frames": len(subset)}
        for field in (
            "points",
            "intensity_min",
            "intensity_max",
            "intensity_mean",
            "duplicate_exact_xyzi_points",
            "duplicate_exact_xyz_points",
            "nan_values",
            "infinite_values",
            "nonfinite_points",
        ):
            record.update(
                {f"{field}_{key}": value for key, value in finite_summary(subset[field]).items()}
            )
        quality_rows.append(record)
        roi = subset.dropna(subset=["roi_points"])
        record = {
            "activity": activity,
            "total_frames": len(subset),
            "valid_roi_frames": len(roi),
            "roi_availability_fraction": len(roi) / len(subset),
        }
        for field in (
            "roi_points",
            "roi_observed_z_extent_m",
            "roi_observed_x_extent_m",
            "roi_observed_y_extent_m",
            "roi_density_points_m3",
            "sensor_distance_m",
        ):
            record.update(
                {f"{field}_{key}": value for key, value in finite_summary(roi[field]).items()}
            )
        for threshold in config["roi_minimum_points_descriptive"]:
            record[f"frames_at_least_{threshold}_roi_points"] = int(
                (subset.roi_points >= threshold).sum()
            )
        roi_rows.append(record)
        temporal_classes.append(
            {
                "activity": activity,
                **finite_summary(intervals[intervals.activity == activity].interval_ms),
            }
        )
    write_csv(tables / "class_distribution.csv", classes)
    write_csv(tables / "tracking_summary.csv", tracking)
    write_csv(tables / "pcd_quality_summary.csv", quality_rows)
    write_csv(tables / "person_focused_geometry_summary.csv", roi_rows)
    write_csv(tables / "temporal_activity_summary.csv", temporal_classes)
    fields = [
        c
        for c in takes
        if any(
            word in c
            for word in (
                "duration",
                "timestamp",
                "interval",
                "effective_hz",
                "nominal",
                "pause",
                "resume",
            )
        )
    ]
    write_csv(
        tables / "temporal_summary.csv", takes[["take", "activity", *fields]].to_dict("records")
    )
    participant = frames.groupby("participant_id").agg(
        frames=("take", "size"), takes=("take", "nunique")
    )
    participant.reset_index().to_csv(tables / "participant_distribution.csv", index=False)
    acquisition = (
        frames.groupby(["day", "room", "session_id", "activity"])
        .agg(frames=("take", "size"), takes=("take", "nunique"))
        .reset_index()
    )
    acquisition.to_csv(tables / "acquisition_distribution.csv", index=False)
    spatial = frames.dropna(subset=["center_x_m", "center_y_m", "center_z_m"])
    spatial_rows = spatial[["activity", "take", "center_x_m", "center_y_m"]].to_dict("records")
    coverage, overlaps = [], []
    for resolution in config["spatial_grid_m"]:
        counts, cell_takes = Counter(), defaultdict(set)
        for row in spatial_rows:
            cell = grid_cell(row["center_x_m"], row["center_y_m"], resolution)
            counts[row["activity"], cell] += 1
            cell_takes[row["activity"], cell].add(row["take"])
        for weighting in ("frame", "take"):
            distributions = occupancy(spatial_rows, resolution, weighting)
            for activity, distribution in distributions.items():
                for cell, mass in distribution.items():
                    coverage.append(
                        {
                            "activity": activity,
                            "grid_m": resolution,
                            "weighting": weighting,
                            "cell_x": cell[0],
                            "cell_y": cell[1],
                            "normalized_mass": mass,
                            "frames": counts[activity, cell],
                            "distinct_takes": len(cell_takes[activity, cell]),
                        }
                    )
            for first, second in itertools.combinations(ACTIVITIES, 2):
                overlaps.append(
                    {
                        "activity_a": first,
                        "activity_b": second,
                        "grid_m": resolution,
                        "weighting": weighting,
                        "overlap_coefficient": overlap_coefficient(
                            distributions.get(first, {}), distributions.get(second, {})
                        ),
                    }
                )
    write_csv(tables / "spatial_coverage_summary.csv", coverage)
    write_csv(tables / "spatial_overlap_summary.csv", overlaps)
    coordinate_summaries = []
    for activity in ACTIVITIES:
        subset = spatial[spatial.activity == activity]
        for field in ("center_x_m", "center_y_m", "center_z_m", "sensor_distance_m", "azimuth_deg"):
            coordinate_summaries.append(
                {"activity": activity, "field": field, **finite_summary(subset[field])}
            )
    write_csv(tables / "spatial_coordinate_summary.csv", coordinate_summaries)
    spatial.groupby(["take", "activity"]).agg(
        frames=("center_x_m", "size"),
        x_min_m=("center_x_m", "min"),
        x_max_m=("center_x_m", "max"),
        y_min_m=("center_y_m", "min"),
        y_max_m=("center_y_m", "max"),
        x_median_m=("center_x_m", "median"),
        y_median_m=("center_y_m", "median"),
    ).reset_index().to_csv(tables / "spatial_take_summary.csv", index=False)
    candidates, feasibility = holdout_candidates(
        frames, takes, config["spatial_grid_m"], config["holdout_minimum_distinct_takes_per_class"]
    )
    write_csv(tables / "spatial_holdout_candidates.csv", candidates)
    write_csv(reports / "aggregates/spatial_holdout_support.csv", feasibility)
    complete_support = max(
        (
            r["maximum_minimum_class_support"]
            for r in feasibility
            if r["proxy_coverage_mode"] == "complete"
        ),
        default=0,
    )
    available_support = max((r["maximum_minimum_class_support"] for r in feasibility), default=0)
    holdout_status = (
        "FEASIBLE_PROVISIONALLY"
        if complete_support >= 5
        else ("PARTIALLY_FEASIBLE" if available_support >= 2 else "UNSUPPORTED_IN_EXAMINED_FAMILY")
    )
    # Check independent Open3D decoding on the first valid PCD in each activity.
    open3d_results = []
    try:
        import open3d as o3d

        for activity in ACTIVITIES:
            subset = frames[frames.activity.eq(activity) & flags(frames.pcd_valid)]
            if subset.empty:
                continue
            row = subset.iloc[0]
            path = root / row.pcd_path
            custom = read_pcd(path)
            xyz = np.column_stack([custom.points[a] for a in "xyz"])
            cloud = o3d.io.read_point_cloud(
                str(path), remove_nan_points=False, remove_infinite_points=False
            )
            decoded = np.asarray(cloud.points)
            match = decoded.shape == xyz.shape and np.array_equal(
                decoded, xyz.astype(float), equal_nan=True
            )
            open3d_results.append(
                {
                    "activity": activity,
                    "take": row["take"],
                    "frame_id": int(row.frame_id),
                    "points": len(decoded),
                    "exact_xyz_agreement": bool(match),
                    "open3d_version": o3d.__version__,
                    "error": None,
                }
            )
    except (ImportError, OSError, RuntimeError) as exc:
        open3d_results.append({"error": str(exc), "exact_xyz_agreement": False})
    write_json(output / "OPEN3D_CROSSCHECK.json", open3d_results)
    # Dependence indicators and metadata block feasibility, not independence claims.
    dependence = []
    for take, subset in frames.groupby("take", sort=False):
        for field in ("roi_points", "center_x_m", "center_y_m", "points"):
            values = pd.to_numeric(subset[field], errors="coerce")
            valid = pd.DataFrame({"first": values, "next": values.shift(-1)}).dropna()
            correlation = (
                valid["first"].corr(valid["next"])
                if len(valid) > 2 and valid.nunique().min() > 1
                else None
            )
            dependence.append(
                {
                    "take": take,
                    "activity": subset.activity.iloc[0],
                    "field": field,
                    "consecutive_pairs": len(valid),
                    "lag1_correlation": correlation,
                }
            )
    write_csv(tables / "temporal_dependence.csv", dependence)
    ordered = takes.sort_values("acquisition_order").copy()
    ordered["gap_to_previous_take_s"] = (
        ordered.first_timestamp_ms - ordered.last_timestamp_ms.shift()
    ) / 1000
    ordered["source_counter_reset"] = (
        ordered.first_source_frame_id < ordered.last_source_frame_id.shift()
    )
    blocks = []
    for gap in (60, 300, 1800):
        changed = (
            ordered.day.ne(ordered.day.shift())
            | ordered.activity.ne(ordered.activity.shift())
            | (ordered.gap_to_previous_take_s > gap)
            | ordered.source_counter_reset
        )
        blocks.append(
            {
                "gap_threshold_s": gap,
                "descriptive_recording_blocks": int(changed.sum()),
                "definition": "Day/activity change, source-counter reset or timestamp gap",
            }
        )
    ordered.to_csv(tables / "recording_order_dependence.csv", index=False)
    write_csv(tables / "recording_block_sensitivity.csv", blocks)
    # Repeated recording candidates based on complete ordered PCD hash sequences.
    hashes = {
        name: digest
        for digest, name in (
            line.split("  ", 1)
            for line in (root / config["input_manifest"]).read_text().splitlines()
        )
    }
    fingerprints = defaultdict(list)
    import hashlib

    for take, subset in frames.groupby("take", sort=False):
        signature = hashlib.sha256(
            "\n".join(hashes[p] for p in subset.pcd_path).encode()
        ).hexdigest()
        fingerprints[signature].append(take)
    repeated = [{"signature": k, "takes": v} for k, v in fingerprints.items() if len(v) > 1]
    write_json(output / "REPEATED_RECORDING_CANDIDATES.json", repeated)
    # Safe aggregate copies only; detailed inventories, dates, coordinates and IDs stay local.
    safe_roi = [
        {
            key: value
            for key, value in row.items()
            if key in {"activity", "total_frames", "valid_roi_frames", "roi_availability_fraction"}
            or key.startswith(("roi_points_", "frames_at_least_"))
        }
        for row in roi_rows
    ]
    for name, values in (
        ("class_distribution.csv", classes),
        ("tracking_summary.csv", tracking),
        ("pcd_quality_summary.csv", quality_rows),
        ("person_focused_geometry_summary.csv", safe_roi),
        ("spatial_overlap_summary.csv", overlaps),
        ("temporal_activity_summary.csv", temporal_classes),
    ):
        write_csv(reports / "aggregates" / name, values)
    pcd_valid = flags(frames.pcd_valid)
    duplicates = pd.read_csv(tables / "duplicate_summary.csv")
    file_roles = files.role.value_counts().to_dict()
    anomalies = (
        []
        if issues.empty
        else issues.groupby(["severity", "category"])
        .size()
        .reset_index(name="count")
        .to_dict("records")
    )
    write_csv(
        reports / "DATA_QUALITY_ISSUES.csv", anomalies, fields=["severity", "category", "count"]
    )
    relation = frames[["sensor_distance_m", "roi_density_points_m3", "roi_points"]].dropna()
    distance_density_rho = relation.sensor_distance_m.corr(
        relation.roi_density_points_m3, method="spearman"
    )
    by_day_classes = acquisition.groupby("day").activity.nunique()
    facts = {
        "takes": len(takes),
        "pcd_files": len(frames),
        "pcd_audited": core["pcd_files_processed"],
        "pcd_valid": int(pcd_valid.sum()),
        "pcd_failures": int((~pcd_valid).sum()),
        "files": len(files),
        "recording_files": int(files["take"].notna().sum()),
        "outer_files": int(files["take"].isna().sum()),
        "bytes": int(files.bytes.sum()),
        "file_roles": {k: int(v) for k, v in file_roles.items()},
        "classes": classes,
        "tracking": tracking,
        "point_quality": quality_rows,
        "roi_quality": roi_rows,
        "participants_operator_count": int(frames.participant_id.nunique()),
        "participants_session_count": int(takes.participant_id.nunique()),
        "rooms": int(takes.room.nunique()),
        "session_labels": int(takes.session_id.nunique()),
        "acquisition_dates": int(takes.day.nunique()),
        "date_class_coverage_counts": sorted(int(v) for v in by_day_classes),
        "consent_metadata_true_takes": int(flags(takes.consent_metadata_flag).sum()),
        "consent_documentation_verified": False,
        "reviews": takes.review.value_counts().to_dict(),
        "recording_status": takes.status.value_counts().to_dict(),
        "full_scene_points_total": int(frames.points.sum()),
        "nonfinite_values": int(frames.nan_values.sum() + frames.infinite_values.sum()),
        "empty_clouds": int((frames.points == 0).sum()),
        "duplicate_xyzi_points_total": int(frames.duplicate_exact_xyzi_points.sum()),
        "duplicate_xyz_points_total": int(frames.duplicate_exact_xyz_points.sum()),
        "exact_duplicate_pcd_groups": len(duplicates) if "sha256" in duplicates else 0,
        "repeated_recording_candidates": len(repeated),
        "consecutive_jaccard": finite_summary(frames.consecutive_voxel_jaccard_approx),
        "near_duplicate_threshold_exceedances": int(
            (
                frames.consecutive_voxel_jaccard_approx
                >= config["near_duplicate_jaccard_threshold"]
            ).sum()
        ),
        "recorded_session_duration_sum_s": float(takes.duration_session_s.sum()),
        "start_end_duration_sum_s": float(takes.duration_start_end_s.sum()),
        "frame_span_duration_sum_s": float(takes.observed_duration_s.sum()),
        "nominal_frame_count_duration_sum_s": float(takes.nominal_count_duration_s.sum()),
        "recorded_session_duration_s": finite_summary(takes.duration_session_s),
        "frame_span_duration_s": finite_summary(takes.observed_duration_s),
        "interval_ms": finite_summary(intervals.interval_ms),
        "intervals": len(intervals),
        "fraction_intervals_lt201ms": float((intervals.interval_ms < 201).mean()),
        "fraction_intervals_le201ms": float((intervals.interval_ms <= 201).mean()),
        "per_take_effective_hz": finite_summary(takes.effective_hz),
        "timestamp_reversals": int(takes.negative_intervals.sum()),
        "duplicate_timestamps": int(takes.duplicate_timestamps.sum()),
        "pause_events": int(takes.pause_events.sum()),
        "resume_events": int(takes.resume_events.sum()),
        "missing_selected_track_frames": int(frames.tracking_state.eq("SELECTED_ABSENT").sum()),
        "no_selected_track_frames": int(frames.tracking_state.eq("NO_SELECTION").sum()),
        "matched_selected_track_frames": int(matched.sum()),
        "malformed_tracking_frames": int(
            frames.tracking_state.eq("MALFORMED_OR_UNAVAILABLE").sum()
        ),
        "takes_with_positions": int(spatial["take"].nunique()),
        "ground_truth_geometry_true_frames": int(
            flags(frames.ground_truth_geometry_verified).sum()
        ),
        "ground_truth_geometry_missing_frames": int(
            frames.ground_truth_geometry_verified.isna().sum()
        ),
        "workstation_zones_total": int(takes.workstation_zones.sum()),
        "intended_destination_populated_frames": int(frames.intended_destination.notna().sum()),
        "current_workstation_populated_frames": int(frames.current_workstation.notna().sum()),
        "valid_roi_frames": int(frames.roi_points.notna().sum()),
        "roi_frames_at_least32": int((frames.roi_points >= 32).sum()),
        "distance_density_spearman": float(distance_density_rho)
        if np.isfinite(distance_density_rho)
        else None,
        "open3d_crosschecks": len(open3d_results),
        "open3d_crosschecks_passed": sum(r["exact_xyz_agreement"] for r in open3d_results),
        "pcap_packets": int(pcaps.packets.sum()),
        "pcap_truncated_records": int(pcaps.truncated_records.sum()),
        "pcap_malformed_records": int(pcaps.malformed_records.sum()),
        "pcap_link_types": [int(v) for v in pcaps.link_type.dropna().unique()],
        "calibration_configurations": int(calibrations.static_configuration_sha256.nunique()),
        "valid_16_channel_calibration_takes": int(
            flags(calibrations.valid_16_channel_angle_arrays).sum()
        ),
        "spatial_holdout_status": holdout_status,
        "maximum_complete_proxy_class_takes_both_sides": complete_support,
        "maximum_available_proxy_class_takes_both_sides": available_support,
        "spatial_overlap": overlaps,
        "holdout_support": feasibility,
        "recording_block_sensitivity": blocks,
        "issues": anomalies,
        "descriptive_only": True,
        "training_executed": False,
        "partitions_frozen": False,
    }
    from .supplementary import augment

    facts = augment(root, config, frames, takes, facts)
    write_json(output / "ANALYSIS_FULL.json", facts)
    facts["roi_quality"] = safe_roi
    write_json(reports / "DATASET_AUDIT.json", facts)
    from .visualization import generate_figures

    generate_figures(root, config, frames, takes, intervals, facts)
    table_schemas = {}
    for path in sorted(tables.glob("*.csv")):
        sample = pd.read_csv(path, nrows=200, low_memory=False)
        table_schemas[path.name] = {
            column: {
                "observed_dtype": str(sample[column].dtype),
                "nullable": True,
                "unit": (
                    "ms"
                    if column.endswith("_ms")
                    else "s"
                    if column.endswith("_s")
                    else "m"
                    if column.endswith("_m")
                    else "Hz"
                    if "hz" in column.lower()
                    else "points/m^3"
                    if "density_points_m3" in column
                    else "points"
                    if "points" in column
                    else "dimensionless_or_documented_identifier"
                ),
            }
            for column in sample.columns
        }
    write_json(output / "TABLE_SCHEMAS.json", table_schemas)
    write_json(output / "analysis_complete.json", {"completed": True})
    print(
        json.dumps(
            {
                k: facts[k]
                for k in (
                    "takes",
                    "pcd_files",
                    "participants_operator_count",
                    "matched_selected_track_frames",
                    "spatial_holdout_status",
                )
            },
            indent=2,
        )
    )
    return facts
