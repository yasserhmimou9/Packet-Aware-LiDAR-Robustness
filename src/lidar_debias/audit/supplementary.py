"""Metadata-only cross-checks and sequence availability, retaining private identifiers locally."""

import json
from collections import Counter

import pandas as pd

from .common import summarize, write_csv


def contiguous_runs(values):
    """Inclusive start/end indices for true runs; no timestamp interpolation."""
    runs = []
    start = None
    for index, value in enumerate([*values, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index - 1))
            start = None
    return runs


def augment(root, config, frames, takes, facts):
    output, reports = root / config["output_root"], root / config["report_root"]
    tables = output / "tables"
    identifiers, stops = Counter(), []
    model_templates, profiles = Counter(), Counter()
    for take in takes["take"]:
        folder = root / config["dataset_root"] / take
        session = json.loads((folder / "session.json").read_text())
        identifiers["session_operator", str(session.get("participant"))] += 1
        stops.append(
            {
                "take": take,
                "reason": session.get("stopReason"),
                "planned_s": session.get("plannedDuration"),
                "duration_s": session.get("durationSeconds"),
            }
        )
        for line in (folder / "frames.jsonl").read_text().splitlines():
            record = json.loads(line)
            identifiers["frame_operator", str(record.get("operator", {}).get("participant"))] += 1
            automatic = record.get("automatic", {})
            analytics = automatic.get("analytics", {})
            model_templates[str(analytics.get("identityModel", {}).get("people"))] += 1
            profiles[str(analytics.get("postureModel"))] += 1
            for track in automatic.get("tracks", []):
                identifiers[
                    "automatic_prediction_not_verified_identity", str(track.get("personId"))
                ] += 1
    write_csv(
        tables / "participant_identifier_inventory.csv",
        [
            {"source": source, "identifier": identifier, "records": count}
            for (source, identifier), count in sorted(identifiers.items())
        ],
    )
    write_csv(tables / "recording_stop_reasons.csv", stops)
    for grouping, name in (
        (["take"], "tracking_by_take.csv"),
        (["day", "activity"], "tracking_by_date.csv"),
    ):
        summary = frames.groupby([*grouping, "tracking_state"]).size().unstack(fill_value=0)
        summary["frames"] = summary.sum(axis=1)
        summary["matching_fraction"] = summary.get("MATCHED", 0) / summary.frames
        summary.reset_index().to_csv(tables / name, index=False)
    missing_runs, sequences = [], []
    for take, subset in frames.groupby("take", sort=False):
        subset = subset.reset_index(drop=True)
        for first, last in contiguous_runs(~subset.tracking_state.eq("MATCHED")):
            missing_runs.append(
                {
                    "take": take,
                    "first_export_index": first + 1,
                    "last_export_index": last + 1,
                    "frames": last - first + 1,
                    "span_s": (subset.timestamp_ms.iloc[last] - subset.timestamp_ms.iloc[first])
                    / 1000,
                    "states": sorted(subset.tracking_state.iloc[first : last + 1].unique()),
                }
            )
        for threshold in config["roi_minimum_points_descriptive"]:
            runs = contiguous_runs((subset.roi_points >= threshold).tolist())
            longest = max(runs, key=lambda pair: pair[1] - pair[0], default=None)
            sequences.append(
                {
                    "take": take,
                    "activity": subset.activity.iloc[0],
                    "minimum_roi_points": threshold,
                    "longest_available_frames": longest[1] - longest[0] + 1 if longest else 0,
                    "longest_available_span_s": float(
                        (
                            subset.timestamp_ms.iloc[longest[1]]
                            - subset.timestamp_ms.iloc[longest[0]]
                        )
                        / 1000
                    )
                    if longest
                    else 0.0,
                }
            )
    write_csv(tables / "tracking_missing_runs.csv", missing_runs)
    write_csv(tables / "roi_sequence_feasibility.csv", sequences)
    sequence_frame = pd.DataFrame(sequences)
    sequence_aggregates = []
    for (activity, threshold), group in sequence_frame.groupby(["activity", "minimum_roi_points"]):
        sequence_aggregates.append(
            {
                "activity": activity,
                "minimum_roi_points": threshold,
                **{
                    f"longest_span_s_{k}": v
                    for k, v in summarize(group.longest_available_span_s).items()
                },
                "takes_with_some_supported_frames": int((group.longest_available_frames > 0).sum()),
            }
        )
    write_csv(reports / "aggregates/roi_sequence_feasibility.csv", sequence_aggregates)
    facts.update(
        {
            "roi_sequence_feasibility": sequence_aggregates,
            "automatic_identity_template_counts": dict(model_templates),
            "automatic_posture_profile_counts": dict(profiles),
            "roi_zero_point_frames": int((frames.roi_points == 0).sum()),
            "pcap_timestamp_reversals": int(
                pd.read_csv(tables / "pcap_summary.csv").timestamp_reversals.sum()
            ),
        }
    )
    # Dataset-level limitations are findings, separate from parser/consistency failures.
    findings = [
        (
            "HIGH",
            "single_annotated_identity",
            facts["participants_operator_count"],
            "pseudonyms",
            "No cross-person generalization can be established from one annotated identity",
        ),
        (
            "HIGH",
            "consent_documentation_unverified",
            facts["takes"],
            "takes",
            (
                "True metadata consent flags do not establish documented "
                "participant/public-release consent"
            ),
        ),
        (
            "MEDIUM",
            "activity_date_confounding",
            facts["acquisition_dates"],
            "acquisition_dates",
            (
                "One acquisition date contains only one activity; "
                "four-class cross-date evaluation unsupported"
            ),
        ),
        (
            "MEDIUM",
            "unverified_geometry",
            facts["pcd_files"],
            "frames",
            "Automatic selected regions and centres have no independent geometric verification",
        ),
        (
            "LOW",
            "unavailable_selected_track",
            facts["pcd_files"] - facts["matched_selected_track_frames"],
            "frames",
            "Frames retained; provisional person-focused ROI unavailable",
        ),
        (
            "LOW",
            "zero_point_provisional_roi",
            facts["roi_zero_point_frames"],
            "frames",
            "Symmetric unpadded automatic ROI contains no point; no original data repaired",
        ),
        (
            "MEDIUM",
            "unpopulated_intended_destination",
            facts["pcd_files"] - facts["intended_destination_populated_frames"],
            "frames",
            "Dataset does not support intended-destination recognition in this version",
        ),
        (
            "MEDIUM",
            "empty_workstation_definitions",
            facts["takes"],
            "takes",
            "No workstation-zone boundaries are populated",
        ),
        (
            "INFO",
            "repeated_xyzi_rows",
            facts["duplicate_xyzi_points_total"],
            "redundant_point_rows",
            (
                "Bit-identical XYZI rows within clouds; "
                "quantization/repeated returns possible, no deduplication "
                "authorized"
            ),
        ),
    ]
    quality = [
        {"severity": s, "category": c, "count": int(n), "unit": unit, "consequence": detail}
        for s, c, n, unit, detail in findings
    ]
    quality += [
        {
            **row,
            "unit": "flagged_frame_transitions",
            "consequence": (
                "Both large proxy jumps coincide with selected-ID changes; "
                "not physical velocity evidence"
            ),
        }
        for row in facts["issues"]
    ]
    facts["issues"] = quality
    write_csv(reports / "DATA_QUALITY_ISSUES.csv", quality)
    core = pd.read_csv(tables / "CORE_DATA_QUALITY_ISSUES.csv")
    combined = core.to_dict("records") if not core.empty else []
    combined += [
        {
            "severity": r["severity"],
            "category": r["category"],
            "take": "",
            "frame": "",
            "field": "DATASET_LEVEL",
            "detail": f"{r['count']} {r['unit']}: {r['consequence']}",
        }
        for r in quality
        if r["category"] != "provisional_track_jump"
    ]
    write_csv(tables / "data_quality_issues.csv", combined)
    return facts
