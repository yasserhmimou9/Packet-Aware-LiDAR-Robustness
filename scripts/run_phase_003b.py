"""Prespecified paired internal pilot;one take/condition at a time,no cloud variants saved."""

import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from finalize_phase_003a import process_resources

from lidar_debias.audit.tracking import provisional_bounds, selected_track
from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.decoder_validation.pcap_reader import iter_packets
from lidar_debias.decoder_validation.review_package import verify_history
from lidar_debias.packet_robustness.geometry import geometry_metrics
from lidar_debias.packet_robustness.masks import (
    fixed_membership_mask,
    matched_point_mask,
    packet_mask,
)
from lidar_debias.packet_robustness.native import NativeReplay
from lidar_debias.reproducibility import config_hash, load_config, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_003b"
REPORT = ROOT / "reports/phase_003b"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append(name, row):
    path = OUT / (name + ".csv")
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def median(values):
    good = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(good)) if good else None


def aggregate_metrics(rows):
    keys = (
        [k for k in rows[0] if k not in {"category", "condition", "arm", "scan", "roi_state"}]
        if rows
        else []
    )
    return {key: median([r[key] for r in rows]) for key in keys}


def interval_metrics(times):
    delta = np.diff(times)
    return {
        "observations": len(times),
        "duration_ms": float(times[-1] - times[0]) if len(times) > 1 else 0.0,
        "interval_median_ms": float(np.median(delta)) if len(delta) else None,
        "longest_gap_ms": float(np.max(delta)) if len(delta) else None,
    }


def roi_metadata(category, selected):
    take = ROOT / "data/raw/WorkLiDAR-201" / selected["row"]["take"]
    with (take / "frames.jsonl").open(encoding="utf-8") as f:
        frames = [json.loads(line) for line in f]
    results = json.loads(
        (ROOT / "outputs/phase_003a_r1/final_frame_results.json").read_text(encoding="utf-8")
    )
    roi = {}
    for row in results:
        if row["category"] != category or "scan_index" not in row:
            continue
        frame = frames[row["original_index"]]
        state, track = selected_track(frame)
        roi[row["scan_index"] + 1] = (
            state,
            provisional_bounds(track) if track is not None else None,
        )
    return roi


def metric_row(clean, points, meta, roi, config):
    stats = geometry_metrics(
        clean,
        points,
        config["geometry_voxel_sizes_m"],
        config["azimuth_bin_degrees"],
        config["nearest_neighbor_query_count"],
    )
    state, bounds = roi.get(meta["segment"], ("NO_MATCHED_EXPORTED_REFERENCE", None))
    clean_roi = retained_roi = None
    if bounds is not None:
        low, high = bounds
        clean_roi = int(
            np.count_nonzero(((clean[:, :3] >= low) & (clean[:, :3] <= high)).all(axis=1))
        )
        retained_roi = int(
            np.count_nonzero(((points[:, :3] >= low) & (points[:, :3] <= high)).all(axis=1))
        )
    stats.update(
        roi_state=state,
        clean_roi_points=clean_roi,
        retained_roi_points=retained_roi,
        roi_retained_fraction=retained_roi / clean_roi if clean_roi else None,
    )
    return stats


def prepare_clean(category, take, config):
    folder = OUT / "scratch" / category
    folder.mkdir(parents=True, exist_ok=False)
    empty = folder / "zero_mask.json"
    write_json(empty, [])
    with (take / "raw.pcap").open("rb") as f:
        packets = list(iter_packets(f))
    # Capture payloads are released after metadata extraction;replay itself is streamed.
    msop = np.array(
        [p.ordinal for p in packets if p.payload[:4] == bytes.fromhex("55aa055a")], dtype="u4"
    )
    stamps = np.array([p.timestamp_ns / 1e6 for p in packets], dtype="f8")
    packet_count = len(packets)
    del packets
    size = (packet_count + 1) * 384
    values = np.lib.format.open_memmap(
        folder / "values.npy", mode="w+", dtype="<f4", shape=(size, 4)
    )
    owners = np.lib.format.open_memmap(
        folder / "owners.npy", mode="w+", dtype="<u4", shape=(size, 7)
    )
    # Dense source index uses packet*384+block*32+slot (compact,collision-free).
    lookup = np.lib.format.open_memmap(folder / "lookup.npy", mode="w+", dtype="<i4", shape=(size,))
    lookup[:] = -1
    segments = []
    offset = 0
    callbacks = 0
    last_export = 0
    rate = config["sample_hz"]
    native = NativeReplay(ROOT, take, empty)
    with (ROOT / "outputs/phase_003a_r1/reconstructed_scan_inventory.csv").open(
        encoding="utf-8"
    ) as f:
        prior_times = [
            float(r["timestamp"]) for r in csv.DictReader(f) if r["category"] == category
        ]
    for meta, points, ownership in native:
        count = len(points)
        meta["start"] = offset
        meta["stop"] = offset + count
        meta["sampled"] = meta["callback"] and meta["timestamp"] - last_export >= 1000 / rate - 5
        if meta["sampled"]:
            last_export = meta["timestamp"]
        values[offset : offset + count] = points
        owners[offset : offset + count] = ownership
        keys = ownership[:, 0].astype("i8") * 384 + ownership[:, 1] * 32 + ownership[:, 2]
        if len(np.unique(keys)) != count:
            raise ValueError("Duplicate measurement identity")
        lookup[keys] = np.arange(offset, offset + count, dtype="i4")
        if meta["callback"]:
            if callbacks >= len(prior_times) or meta["timestamp"] != prior_times[callbacks]:
                raise RuntimeError("Zero-loss callback clock/order mismatch")
            prior = ROOT / f"outputs/phase_003a_r1/scratch/{category}/scan_{callbacks:05d}.npz"
            with np.load(prior) as original:
                expected = original["xyzi"].copy()
                expected[expected == 0] = 0.0
                if (
                    expected.tobytes() != points.tobytes()
                    or original["ownership"].tobytes() != ownership.tobytes()
                ):
                    append(
                        "control_results",
                        {
                            "category": category,
                            "zero_loss_equivalent": False,
                            "callbacks": callbacks,
                        },
                    )
                    raise RuntimeError("Zero-loss mismatch;affected experiments stopped")
            callbacks += 1
        segments.append(meta)
        offset += count
    values.flush()
    owners.flush()
    lookup.flush()
    if callbacks != len(prior_times):
        raise RuntimeError("Zero-loss callback count mismatch")
    write_json(folder / "segments.json", segments)
    append(
        "control_results",
        {"category": category, "zero_loss_equivalent": True, "callbacks": callbacks},
    )
    resource = process_resources(native.process)
    append(
        "resource_usage",
        {
            "category": category,
            "condition": "zero",
            "wall_seconds": None,
            "python_cpu_seconds": None,
            "python_peak_bytes": None,
            "node_cpu_seconds": resource["cpu_seconds"],
            "node_peak_bytes": resource["peak_working_set_bytes"],
        },
    )
    return folder, segments, values, owners, lookup, msop, stamps, native.summary


def run_condition(category, take, condition, config, clean, roi):
    folder, segments, values, owners, lookup, msop, stamps, zero = clean
    name = condition["condition"]
    seed = condition["seed"]
    model = condition["model"]
    rate = condition["rate"]
    start = time.perf_counter()
    cpu = time.process_time()
    dropped = packet_mask(
        msop,
        rate,
        int(np.random.SeedSequence([seed, int(category[1:])]).generate_state(1)[0]),
        model,
        config["burst_length_msop_packets"],
    )
    mask_file = OUT / "masks" / (category + "_" + name + ".json")
    write_json(mask_file, [int(v) for v in dropped])
    # Repeated generation must be exact;DIFOP is outside the selection domain.
    assert np.isin(dropped, msop).all()
    condition_base = {
        "category": category,
        "condition": name,
        "model": model,
        "rate": rate,
        "seed": seed,
    }
    positions = np.flatnonzero(np.isin(msop, dropped))
    runs = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
    spans = [float(np.ptp(stamps[msop[r] - 1])) for r in runs if len(r)]
    append(
        "packet_mask_summary",
        {
            **condition_base,
            "dropped_msop": len(dropped),
            "total_msop": len(msop),
            "realized_packet_loss": len(dropped) / len(msop),
            "run_host_span_median_ms": median(spans),
            "run_host_span_max_ms": max(spans) if spans else 0.0,
            "mask_sha256": sha256_file(mask_file),
        },
    )
    metrics = {"A": [], "B": []}
    eligible = []
    empty_b = 0
    threshold_b = 0
    expected_total = 0
    retained_interior = 0
    for meta in segments:
        clean_points = values[meta["start"] : meta["stop"]]
        own = owners[meta["start"] : meta["stop"]]
        keep = fixed_membership_mask(own, dropped)
        expected_total += int(keep.sum())
        if not meta["callback"] or meta["segment"] == 1:
            continue
        eligible.append(meta["segment"])
        b = clean_points[keep]
        retained_interior += len(b)
        random_seed = int(
            np.random.SeedSequence([seed, int(category[1:]), meta["segment"], 77]).generate_state(
                1
            )[0]
        )
        a = clean_points[matched_point_mask(len(clean_points), len(b), random_seed)]
        assert len(a) == len(b)
        empty_b += len(b) == 0
        threshold_b += len(b) >= 1000
        for arm, points in [("A", a), ("B", b)]:
            stats = metric_row(clean_points, points, meta, roi, config)
            for width in config["geometry_voxel_sizes_m"]:
                vox = meta[f"clean_voxels_{width}"]
                stats[f"spatial_coverage_{width}"] = stats[f"voxels_{width}"] / vox if vox else None
            full = {**condition_base, "arm": arm, "scan": meta["segment"], **stats}
            append("geometric_metrics", full)
            metrics[arm].append(stats)
        append(
            "retained_information_budgets",
            {
                **condition_base,
                "scan": meta["segment"],
                "clean_points": len(clean_points),
                "A_points": len(a),
                "B_points": len(b),
                "retained_fraction": len(b) / len(clean_points),
                "equal_count": len(a) == len(b),
            },
        )
    native = NativeReplay(ROOT, take, mask_file)
    native_times = []
    export_times = []
    last_export = 0
    edges = set()
    callback_edges = set()
    export_edges = set()
    changed = unmatched = changed_revision = 0
    seen_points = 0
    rejected = 0
    tail = 0
    native_first = None
    native_segments = 0
    for meta, points, ownership in native:
        native_segments += 1
        keys = ownership[:, 0].astype("i8") * 384 + ownership[:, 1] * 32 + ownership[:, 2]
        indexes = lookup[keys]
        supported = indexes >= 0
        unmatched += int((~supported).sum())
        ref = values[indexes[supported]]
        expected_own = owners[indexes[supported]]
        actual = points[supported]
        changed += int(np.count_nonzero(np.any(actual.view("u4") != ref.view("u4"), axis=1)))
        changed_revision += int(
            np.count_nonzero(
                np.any(ownership[supported][:, [3, 4, 6]] != expected_own[:, [3, 4, 6]], axis=1)
            )
        )
        clean_ids = np.unique(expected_own[:, 5])
        seen_points += len(points)
        for sid in clean_ids:
            edges.add((int(sid), meta["segment"]))
        sampled = False
        if meta["callback"]:
            native_times.append(meta["timestamp"])
            sampled = meta["timestamp"] - last_export >= 1000 / config["sample_hz"] - 5
            if sampled:
                export_times.append(meta["timestamp"])
                last_export = meta["timestamp"]
            for sid in clean_ids:
                callback_edges.add((int(sid), meta["segment"]))
                if sampled:
                    export_edges.add((int(sid), meta["segment"]))
        else:
            rejected += not meta["tail"]
        if meta["tail"]:
            tail = len(points)
        if native_first is None:
            native_first = meta["points"]
        append(
            "boundary_accounting",
            {
                **condition_base,
                "native_segment": meta["segment"],
                "classification": meta["boundary"],
                "callback": meta["callback"],
                "points": len(points),
                "sampled": sampled,
            },
        )
    clean_to_native = {sid: {b for a, b in edges if a == sid} for sid in {a for a, b in edges}}
    native_to_clean = {sid: {a for a, b in edges if b == sid} for sid in {b for a, b in edges}}
    splits = sum(len(v) > 1 for v in clean_to_native.values())
    merges = sum(len(v) > 1 for v in native_to_clean.values())
    clean_exports = [s for s in segments if s["sampled"] and s["segment"] != 1]
    missed = [s for s in clean_exports if not any(a == s["segment"] for a, b in export_edges)]
    missing_duration = sum(
        clean_exports[i + 1]["timestamp"] - s["timestamp"]
        for i, s in enumerate(clean_exports[:-1])
        if s in missed
    )
    temporal = {
        **condition_base,
        **interval_metrics(export_times),
        "callbacks": len(native_times),
        "zero_callbacks": zero["callbacks"],
        "zero_exports": sum(s["sampled"] for s in segments),
        "fixed_B_minimum_eligible": threshold_b,
        "empty_B_scans": empty_b,
        "clean_export_intervals_without_native_support": len(missed),
        "missing_clean_anchor_duration_ms": missing_duration,
        "native_rejected_closed_segments": rejected,
        "tail_points": tail,
        "initial_segment_points": native_first,
        "native_segments": native_segments,
    }
    append("temporal_metrics", temporal)
    append(
        "provenance_comparison",
        {
            **condition_base,
            "expected_retained_points": expected_total,
            "observed_native_points_including_rejected_tail": seen_points,
            "unmatched_provenance": unmatched,
            "changed_xyzi_points": changed,
            "changed_laser_return_revision": changed_revision,
            "DIFOP_preserved": native.summary["difop"] == zero["difop"],
            "point_accounting_equal": seen_points == expected_total,
        },
    )
    append(
        "scan_membership_changes",
        {
            **condition_base,
            "clean_intervals_split": splits,
            "native_segments_merged": merges,
            "supported_edges": len(edges),
            "clean_interior_without_callback_support": sum(
                not any(a == sid for a, b in callback_edges) for sid in eligible
            ),
        },
    )
    summaries = {arm: aggregate_metrics(rows) for arm, rows in metrics.items()}
    effect = {**condition_base, "scans": len(eligible)}
    for key in summaries["A"]:
        av = summaries["A"][key]
        bv = summaries["B"][key]
        effect["A_" + key] = av
        effect["B_" + key] = bv
        effect["B_minus_A_" + key] = bv - av if av is not None and bv is not None else None
    append("paired_effects_by_take", effect)
    if changed or changed_revision or unmatched or seen_points != expected_total:
        append(
            "failure_inventory",
            {
                **condition_base,
                "reason": "PROVENANCE_OR_POINT_CONSISTENCY",
                "count": changed + changed_revision + unmatched,
            },
        )
    node_resources = process_resources(native.process)
    python_resources = process_resources(SimpleNamespace(_handle=-1))
    append(
        "resource_usage",
        {
            "category": category,
            "condition": name,
            "wall_seconds": time.perf_counter() - start,
            "python_cpu_seconds": time.process_time() - cpu,
            "python_peak_bytes": python_resources["peak_working_set_bytes"],
            "node_cpu_seconds": node_resources["cpu_seconds"],
            "node_peak_bytes": node_resources["peak_working_set_bytes"],
        },
    )
    return {
        "category": category,
        "condition": name,
        "status": "COMPLETE",
        "callbacks": len(native_times),
        "changed_xyzi_points": changed,
        "splits": splits,
        "merges": merges,
        "wall_seconds": time.perf_counter() - start,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    config = load_config(ROOT / "configs/phase_003b.yaml")
    frozen = json.loads((OUT / "FROZEN_PROTOCOL.json").read_text(encoding="utf-8"))
    if config_hash(config) != frozen["canonical_config_sha256"]:
        raise ValueError("Frozen protocol changed")
    if not (ROOT / "docs/decisions/PHASE_003B_AUTHORIZATION.md").is_file():
        raise PermissionError("Scope extension missing")
    if (OUT / "experiment_manifest.csv").exists():
        raise FileExistsError("Preserve experimental run")
    selected = json.loads((ROOT / config["selected_manifest"]).read_text(encoding="utf-8"))[
        "selected"
    ]
    assert len(selected) == 6
    (OUT / "masks").mkdir(exist_ok=True)
    plan = []
    for number, _item in enumerate(selected, 1):
        for model in config["loss_models"]:
            for rate in config["rates"]:
                for seed in config["seeds"]:
                    row = {
                        "category": f"R{number:02d}",
                        "model": model,
                        "rate": rate,
                        "seed": seed,
                        "condition": f"{model}_{round(rate * 100)}_{seed}",
                        "status": "PLANNED",
                    }
                    append("experiment_manifest", row)
                    plan.append(row)
    write_json(
        OUT / "EXECUTION_CODE.json",
        {
            "files": {
                p.relative_to(ROOT).as_posix(): sha256_file(p)
                for p in [
                    ROOT / "scripts/run_phase_003b.py",
                    ROOT / "scripts/native_loss_replay.cjs",
                    *sorted((ROOT / "src/lidar_debias/packet_robustness").glob("*.py")),
                ]
            },
            "protocol_sha256": config_hash(config),
        },
    )
    begin = time.perf_counter()
    completed = []
    for number, item in enumerate(selected, 1):
        category = f"R{number:02d}"
        take = ROOT / "data/raw/WorkLiDAR-201" / item["row"]["take"]
        config["sample_hz"] = float(item["row"]["nominal_sample_hz"])
        inputs = json.loads(
            (ROOT / f"outputs/phase_003a_r1/scratch/{category}/input_hashes_before.json").read_text(
                encoding="utf-8"
            )
        )
        for name, digest in inputs.items():
            if sha256_file(ROOT / name) != digest:
                raise ValueError("Original changed before execution")
        began = time.perf_counter()
        clean = prepare_clean(category, take, config)
        folder, segments, values, owners, lookup, msop, stamps, zero = clean
        roi = roi_metadata(category, item)
        for meta in segments:
            if meta["callback"] and meta["segment"] != 1:
                points = values[meta["start"] : meta["stop"]]
                stats = geometry_metrics(
                    points,
                    points,
                    config["geometry_voxel_sizes_m"],
                    config["azimuth_bin_degrees"],
                    0,
                )
                for width in config["geometry_voxel_sizes_m"]:
                    meta[f"clean_voxels_{width}"] = stats[f"voxels_{width}"]
        print(
            json.dumps(
                {
                    "category": category,
                    "zero_loss": "PASS",
                    "callbacks": zero["callbacks"],
                    "wall_seconds": time.perf_counter() - began,
                }
            ),
            flush=True,
        )
        for condition in [row for row in plan if row["category"] == category]:
            result = run_condition(category, take, condition, config, clean, roi)
            completed.append(result)
            write_json(OUT / "PROGRESS.json", {"completed": completed, "planned": len(plan)})
            print(json.dumps(result), flush=True)
        for name, digest in inputs.items():
            if sha256_file(ROOT / name) != digest:
                raise ValueError("Original changed after execution")
        del clean, values, owners, lookup
    append(
        "failure_inventory",
        {
            "category": "ALL",
            "condition": "ALL",
            "model": "",
            "rate": "",
            "seed": "",
            "reason": "NO_UNACCOUNTED_EXECUTION_FAILURES",
            "count": 0,
        },
    )
    baseline = json.loads((REPORT / "PRESERVATION_BASELINE.json").read_text(encoding="utf-8"))
    write_json(REPORT / "PRESERVATION_RESULT.json", verify_history(ROOT, baseline))
    write_json(
        OUT / "EXECUTION_SUMMARY.json",
        {
            "planned": len(plan),
            "completed": len(completed),
            "wall_seconds": time.perf_counter() - begin,
            "scratch_bytes": sum(
                p.stat().st_size for p in (OUT / "scratch").rglob("*") if p.is_file()
            ),
            "original_inputs_before_after_equal": True,
        },
    )


if __name__ == "__main__":
    with deny_network():
        main()
