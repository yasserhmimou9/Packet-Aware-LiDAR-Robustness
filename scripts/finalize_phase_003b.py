"""Finalize complete paired pilot with nested descriptive summaries and safe review ZIP."""
# ruff: noqa: E501 -- report templates preserve complete prose/table rows.

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from lidar_debias.decoder_validation.review_package import verify_history
from lidar_debias.literature.package import make_manifest, sanitize
from lidar_debias.packet_robustness.masks import packet_mask
from lidar_debias.packet_robustness.reporting import allowed_review_name, recording_summaries
from lidar_debias.reproducibility import code_version, config_hash, load_config, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_003b"
REPORT = ROOT / "reports/phase_003b"
MANIFEST = "reports/phase_003b/FILE_MANIFEST_SHA256.txt"


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def table(name, frame):
    frame.to_csv(REPORT / name, index=False, encoding="utf-8")


def scalar_range(series):
    series = pd.to_numeric(series, errors="coerce").dropna()
    return (
        {"median": float(series.median()), "min": float(series.min()), "max": float(series.max())}
        if len(series)
        else None
    )


def command(arguments):
    run = subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return {
        "command": " ".join([sys.executable, *arguments]),
        "exit_code": run.returncode,
    }, run.stdout + run.stderr


def figures(takes, temporal, membership):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = REPORT / "figures"
    folder.mkdir(exist_ok=True)

    def range_lines(ax, frame, metric, title, ylabel):
        for model, color in [("independent", "#286494"), ("burst", "#b56c24")]:
            group = frame[frame.model == model].groupby("rate")[metric]
            data = group.agg(["median", "min", "max"]).sort_index()
            x = data.index.to_numpy() * 100
            ax.plot(x, data["median"], marker="o", label=model, color=color)
            ax.fill_between(x, data["min"], data["max"], alpha=0.16, color=color)
        ax.set_title(title)
        ax.set_xlabel("Target MSOP loss (%)")
        ax.set_ylabel(ylabel)
        ax.legend(title="Line: median of six takes\nBand: observed take range", fontsize=8)
        ax.grid(alpha=0.2)

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    range_lines(
        ax,
        takes,
        "paired_spatial_coverage_0.1",
        "Structured minus random occupancy at identical point counts",
        "Paired occupied-voxel fraction difference (0.10 m)",
    )
    fig.savefig(folder / "random_structured.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for arm, marker in [("A", "o"), ("B", "s")]:
        ax.scatter(
            takes[f"{arm}_retained_fraction"],
            takes[f"{arm}_spatial_coverage_0.1"],
            marker=marker,
            alpha=0.7,
            label=arm + (" random points" if arm == "A" else " packet masking"),
        )
    ax.set(
        xlabel="Median retained full-scene point fraction",
        ylabel="Median occupied-voxel fraction (0.10 m)",
        title="Seed medians within each recording and condition",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(folder / "budget_coverage.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    range_lines(
        axes[0],
        temporal,
        "export_ratio",
        "Native exported availability",
        "Exports / zero-loss exports",
    )
    range_lines(
        axes[1],
        temporal,
        "callback_ratio",
        "Native scan availability",
        "Callbacks / zero-loss callbacks",
    )
    fig.savefig(folder / "severity_observations.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    range_lines(
        ax,
        takes,
        "paired_directional_nn_mean_m",
        "Structured minus random directional distances",
        "Median paired 128-query mean distance difference (m)",
    )
    fig.savefig(folder / "independent_burst.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    range_lines(
        axes[0],
        membership,
        "native_segments_merged",
        "Native segments spanning clean intervals",
        "Merge count (provenance support)",
    )
    range_lines(
        axes[1],
        temporal,
        "clean_export_intervals_without_native_support",
        "Clean export anchors without native-export support",
        "Missing supported clean anchors",
    )
    fig.savefig(folder / "fixed_native.png", dpi=150)
    plt.close(fig)
    matrix = takes.pivot(
        index="category", columns=["model", "rate"], values="paired_spatial_coverage_0.1"
    )
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    bound = max(float(np.abs(matrix.to_numpy()).max()), 1e-12)
    image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-bound, vmax=bound)
    ax.set_xticks(
        range(len(matrix.columns)), [f"{m}\n{round(r * 100)}%" for m, r in matrix.columns]
    )
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_title("Per-recording median paired occupancy effects;five seeds nested")
    fig.colorbar(image, ax=ax, label="B minus A occupied-voxel fraction (0.10 m)")
    fig.savefig(folder / "recording_effects.png", dpi=150)
    plt.close(fig)


def package():
    target = ROOT / "artifacts/phase_003b_review.zip"
    if target.exists():
        raise FileExistsError("Preserve finalized review")
    candidates = [
        ROOT / n
        for n in [
            "AGENTS.md",
            "pyproject.toml",
            "uv.lock",
            "configs/phase_003b.yaml",
            "docs/decisions/PHASE_003B_AUTHORIZATION.md",
            "scripts/native_loss_replay.cjs",
        ]
    ]
    for folder in ["src", "scripts", "tests", "reports/phase_003b"]:
        candidates.extend((ROOT / folder).rglob("*"))
    payload = {
        p.relative_to(ROOT).as_posix(): p.read_bytes()
        for p in sorted(set(candidates))
        if p.is_file()
        and not p.is_symlink()
        and p.relative_to(ROOT).as_posix() != MANIFEST
        and allowed_review_name(p.relative_to(ROOT).as_posix())
    }
    (ROOT / MANIFEST).write_bytes(make_manifest(payload))
    public = {
        name: content if name.endswith(".png") else sanitize(content)
        for name, content in payload.items()
    }
    public[MANIFEST] = make_manifest(public)
    pending = OUT / "review.pending.zip"
    with zipfile.ZipFile(
        pending, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for name, content in sorted(public.items()):
            archive.writestr(name, content)

    def verify(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or archive.testzip():
                raise ValueError("CRC or duplicate ZIP entry")
            if archive.read(MANIFEST) != make_manifest(
                {n: archive.read(n) for n in names if n != MANIFEST}
            ):
                raise ValueError("Manifest mismatch")
            if not all(n == MANIFEST or allowed_review_name(n) for n in names):
                raise ValueError("Forbidden entry")
            if archive.read("reports/phase_003b/REPORT.md") != (REPORT / "REPORT.md").read_bytes():
                raise ValueError("Separate report mismatch")
        return {
            "files": len(names),
            "manifest_entries": len(names) - 1,
            "crc_ok": True,
            "manifest_ok": True,
            "strict_allowlist_ok": True,
            "separate_report_matches": True,
        }

    verify(pending)
    pending.rename(target)
    result = verify(target)
    digest = sha256_file(target)
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    if target.with_suffix(".zip.sha256").read_text(encoding="utf-8").split()[0] != sha256_file(
        target
    ):
        raise ValueError("Detached checksum mismatch")
    result.update(sha256=digest, bytes=target.stat().st_size, detached_sha256_ok=True)
    write_json(target.with_suffix(".zip.validation.json"), result)
    return result


def main(outcome):
    if (REPORT / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve finalized phase")
    execution = json.loads((OUT / "EXECUTION_SUMMARY.json").read_text(encoding="utf-8"))
    if execution["completed"] != 180 or execution["planned"] != 180:
        raise ValueError("Do not conceal incomplete conditions")
    frozen = json.loads((OUT / "FROZEN_PROTOCOL.json").read_text(encoding="utf-8"))
    config = load_config(ROOT / "configs/phase_003b.yaml")
    if config_hash(config) != frozen["canonical_config_sha256"]:
        raise ValueError("Frozen configuration changed")
    executed = json.loads((OUT / "EXECUTION_CODE.json").read_text(encoding="utf-8"))
    for name, digest in executed["files"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError("Executed source changed")
    logs = []
    checks = []
    check, log = command(["scripts/analyze_phase_003b.py"])
    checks.append(check)
    logs.append(log)
    if check["exit_code"]:
        raise RuntimeError("Anchor cross-check failed")
    paired = pd.read_csv(OUT / "paired_effects_by_take.csv")
    geo = pd.read_csv(OUT / "geometric_metrics.csv")
    temp = pd.read_csv(OUT / "temporal_metrics.csv")
    member = pd.read_csv(OUT / "scan_membership_changes.csv")
    prov = pd.read_csv(OUT / "provenance_comparison.csv")
    controls = pd.read_csv(OUT / "control_results.csv")
    budgets = pd.read_csv(OUT / "retained_information_budgets.csv")
    masks = pd.read_csv(OUT / "packet_mask_summary.csv")
    anchor = pd.read_csv(OUT / "callback_anchor_comparison.csv")
    boundaries = pd.read_csv(OUT / "boundary_accounting.csv")
    if len(controls) != 6 or not controls.zero_loss_equivalent.all():
        raise ValueError("Zero loss controls incomplete")
    if not budgets.equal_count.all() or not (budgets.A_points == budgets.B_points).all():
        raise ValueError("Unpaired point budgets")
    if not prov.DIFOP_preserved.all() or not prov.point_accounting_equal.all():
        raise ValueError("Required provenance controls failed")
    # Retained-value invariance is a tested hypothesis,not a favourable-result gate.
    if not anchor.native_count_trace_validated.all():
        raise ValueError("Native trace inconsistency")
    selected = json.loads(
        (ROOT / "outputs/phase_003a_r1/selected_take_manifest.json").read_text(encoding="utf-8")
    )["selected"]
    activities = {f"R{i:02d}": row["row"]["activity"] for i, row in enumerate(selected, 1)}
    # Recreate the domain independently from capture records without re-decoding geometry.
    from lidar_debias.decoder_validation.pcap_reader import iter_packets

    for number, item in enumerate(selected, 1):
        category = f"R{number:02d}"
        with (ROOT / "data/raw/WorkLiDAR-201" / item["row"]["take"] / "raw.pcap").open(
            "rb"
        ) as stream:
            packet_metadata = [
                (p.ordinal, p.timestamp_ns / 10**6)
                for p in iter_packets(stream)
                if p.payload[:4] == bytes.fromhex("55aa055a")
            ]
            domain = np.asarray([v[0] for v in packet_metadata], dtype="u4")
            host_ms = np.asarray([v[1] for v in packet_metadata], dtype="f8")
        for index, row in masks[masks.category == category].iterrows():
            seed = int(np.random.SeedSequence([int(row.seed), number]).generate_state(1)[0])
            expected = packet_mask(
                domain, float(row.rate), seed, row.model, config["burst_length_msop_packets"]
            )
            path = OUT / f"masks/{category}_{row.condition}.json"
            if (
                not np.array_equal(
                    expected, np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype="u4")
                )
                or sha256_file(path) != row.mask_sha256
            ):
                raise ValueError("Mask reproducibility failure")
            positions = np.flatnonzero(np.isin(domain, expected))
            runs = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
            spans = [float(np.ptp(host_ms[r])) for r in runs if len(r)]
            # Same recorded host spans,without the float-divisor epoch conversion
            # artefact in the private initial scalar logs. No mask changes.
            masks.at[index, "run_host_span_median_ms"] = float(np.median(spans)) if spans else None
            masks.at[index, "run_host_span_max_ms"] = max(spans) if spans else 0.0
    metrics = [
        "spatial_coverage_0.1",
        "spatial_coverage_0.25",
        "directional_nn_mean_m",
        "directional_nn_p95_m",
        "azimuth_coverage_1",
        "largest_unsupported_degrees_1",
        "roi_retained_fraction",
        "retained_fraction",
    ]
    keys = ["category", "condition", "model", "rate", "seed", "scan"]
    left = geo[geo.arm == "A"][keys + metrics]
    right = geo[geo.arm == "B"][keys + metrics]
    joined = left.merge(right, on=keys, suffixes=("_A", "_B"), validate="one_to_one")
    for metric in metrics:
        joined["paired_" + metric] = joined[metric + "_B"] - joined[metric + "_A"]
    effects = (
        joined.groupby(["category", "condition", "model", "rate", "seed"])[
            ["paired_" + m for m in metrics]
        ]
        .median()
        .reset_index()
    )
    paired = paired.merge(
        effects, on=["category", "condition", "model", "rate", "seed"], validate="one_to_one"
    )
    numeric = [c for c in paired if c.startswith(("paired_", "A_", "B_", "B_minus_A_"))]
    takes = recording_summaries(paired, numeric)
    takes["activity"] = takes.category.map(activities)
    if len(takes) != 36 or not (takes.seed_replicates == 5).all():
        raise ValueError("Missing recording/seed support")
    temp["export_ratio"] = temp.observations / temp.zero_exports
    temp["callback_ratio"] = temp.callbacks / temp.zero_callbacks
    temporal_metrics = [
        "observations",
        "callbacks",
        "export_ratio",
        "callback_ratio",
        "longest_gap_ms",
        "empty_B_scans",
        "clean_export_intervals_without_native_support",
        "missing_clean_anchor_duration_ms",
        "native_rejected_closed_segments",
        "tail_points",
    ]
    temporal_takes = recording_summaries(temp, temporal_metrics)
    membership_takes = recording_summaries(
        member,
        [
            "clean_intervals_split",
            "native_segments_merged",
            "clean_interior_without_callback_support",
        ],
    )
    condition_summary = []
    for (model, rate), group in takes.groupby(["model", "rate"]):
        t = temporal_takes[(temporal_takes.model == model) & (temporal_takes.rate == rate)]
        m = membership_takes[(membership_takes.model == model) & (membership_takes.rate == rate)]
        condition_summary.append(
            {
                "model": model,
                "rate": float(rate),
                "recording_count": len(group),
                "paired_occupancy_median": float(group["paired_spatial_coverage_0.1"].median()),
                "paired_occupancy_min": float(group["paired_spatial_coverage_0.1"].min()),
                "paired_occupancy_max": float(group["paired_spatial_coverage_0.1"].max()),
                "paired_directional_distance_median_m": float(
                    group["paired_directional_nn_mean_m"].median()
                ),
                "recordings_with_lower_structured_occupancy": int(
                    (group["paired_spatial_coverage_0.1"] < 0).sum()
                ),
                "recordings_with_higher_structured_NN": int(
                    (group["paired_directional_nn_mean_m"] > 0).sum()
                ),
                "native_callback_ratio_median": float(t.callback_ratio.median()),
                "native_export_ratio_median": float(t.export_ratio.median()),
                "merged_native_segments_median": float(m.native_segments_merged.median()),
            }
        )
    table("CONDITION_SUMMARY.csv", pd.DataFrame(condition_summary))
    activity = takes.groupby(["activity", "model", "rate"])[
        ["paired_spatial_coverage_0.1", "paired_directional_nn_mean_m"]
    ].agg(["median", "min", "max", "count"])
    activity.columns = ["_".join(col) for col in activity.columns]
    table("ACTIVITY_CONSISTENCY.csv", activity.reset_index())
    table("PAIRED_BY_RECORDING.csv", takes)
    distribution = budgets.copy()
    distribution["unaffected_interval_fraction"] = (
        distribution.B_points == distribution.clean_points
    ).astype(float)
    distribution["empty_interval_fraction"] = (distribution.B_points == 0).astype(float)
    distribution["partially_lost_interval_fraction"] = (
        (distribution.B_points > 0) & (distribution.B_points < distribution.clean_points)
    ).astype(float)
    distribution_metrics = [
        "unaffected_interval_fraction",
        "empty_interval_fraction",
        "partially_lost_interval_fraction",
    ]
    seed_distribution = (
        distribution.groupby(["category", "condition", "model", "rate", "seed"])[
            distribution_metrics
        ]
        .mean()
        .reset_index()
    )
    table(
        "RETENTION_DISTRIBUTION_BY_RECORDING.csv",
        recording_summaries(seed_distribution, distribution_metrics),
    )
    table("PAIRED_BY_SEED.csv", paired)
    table("TEMPORAL_BY_RECORDING.csv", temporal_takes)
    table("MEMBERSHIP_BY_RECORDING.csv", membership_takes)
    table("PACKET_MASK_AGGREGATES.csv", masks)
    table("PROVENANCE_AGGREGATES.csv", prov)
    native_budget = []
    for category in sorted(prov.category.unique()):
        zero_segments = json.loads(
            (OUT / f"scratch/{category}/segments.json").read_text(encoding="utf-8")
        )
        clean_total = sum(row["points"] for row in zero_segments)
        clean_export_total = sum(row["points"] for row in zero_segments if row["sampled"])
        for _, p in prov[prov.category == category].iterrows():
            selected_boundaries = boundaries[
                (boundaries.category == category) & (boundaries.condition == p.condition)
            ]
            callback_points = selected_boundaries.loc[selected_boundaries.callback, "points"]
            exported_points = selected_boundaries.loc[selected_boundaries.sampled, "points"]
            native_budget.append(
                {
                    "category": category,
                    "condition": p.condition,
                    "model": p.model,
                    "rate": p.rate,
                    "seed": p.seed,
                    "clean_decoded_points_all_segments": clean_total,
                    "retained_points_all_segments": p.expected_retained_points,
                    "full_scene_retained_fraction": p.expected_retained_points / clean_total,
                    "callback_visible_points": int(callback_points.sum()),
                    "export_visible_points": int(exported_points.sum()),
                    "export_visible_fraction_of_clean_exports": float(
                        exported_points.sum() / clean_export_total
                    ),
                    "median_native_callback_points": float(callback_points.median())
                    if len(callback_points)
                    else None,
                    "median_native_export_points": float(exported_points.median())
                    if len(exported_points)
                    else None,
                }
            )
    table("NATIVE_OBSERVATION_AGGREGATES.csv", pd.DataFrame(native_budget))
    table("CONTROL_AGGREGATES.csv", controls)
    roi_references = geo[geo.arm == "A"][
        ["category", "scan", "roi_state", "clean_roi_points"]
    ].drop_duplicates()
    roi_coverage = []
    for category, group in roi_references.groupby("category"):
        roi_coverage.append(
            {
                "category": category,
                "primary_clean_intervals": len(group),
                "ROI_unavailable": int(group.clean_roi_points.isna().sum()),
                "ROI_available_nonempty": int((group.clean_roi_points > 0).sum()),
                "ROI_available_empty": int((group.clean_roi_points == 0).sum()),
            }
        )
    table("ROI_REFERENCE_COVERAGE.csv", pd.DataFrame(roi_coverage))
    table("CALLBACK_ANCHOR_AGGREGATES.csv", anchor)
    resources = pd.read_csv(OUT / "resource_usage.csv")
    table("RESOURCE_COMMANDS.csv", resources)
    failures = pd.read_csv(OUT / "failure_inventory.csv")
    table("FAILURE_AGGREGATES.csv", failures)
    manifest = pd.read_csv(OUT / "experiment_manifest.csv")
    manifest["status"] = "COMPLETE"
    manifest.to_csv(OUT / "experiment_manifest.csv", index=False, encoding="utf-8")
    table("EXPERIMENT_AGGREGATES.csv", manifest)
    baseline = json.loads((REPORT / "PRESERVATION_BASELINE.json").read_text(encoding="utf-8"))
    preservation = verify_history(ROOT, baseline)
    historical_archives = []
    for name in sorted(baseline):
        if not (name.startswith("artifacts/") and name.endswith(".zip")):
            continue
        path = ROOT / name
        if path.with_suffix(".zip.sha256").read_text(encoding="utf-8").split()[0] != sha256_file(
            path
        ):
            raise ValueError("Historical detached checksum mismatch")
        with zipfile.ZipFile(path) as archive:
            if archive.testzip():
                raise ValueError("Historical CRC error")
            manifests = [n for n in archive.namelist() if n.endswith("/FILE_MANIFEST_SHA256.txt")]
            if len(manifests) != 1:
                raise ValueError("Historical manifest missing/ambiguous")
            lines = archive.read(manifests[0]).decode("utf-8-sig").splitlines()
            for line in lines:
                digest, archive_member = line.split(maxsplit=1)
                if hashlib.sha256(archive.read(archive_member)).hexdigest() != digest:
                    raise ValueError("Historical member hash mismatch")
            historical_archives.append(
                {
                    "archive": name,
                    "manifest_entries": len(lines),
                    "crc_ok": True,
                    "detached_sha256_ok": True,
                    "internal_hashes_ok": True,
                }
            )
    preservation["historical_archives"] = historical_archives
    original_expected = {
        "data/raw/archives/WorkLiDAR-201 Dataset.rar": "2eab58751f37b1db59a8f3e7ab2e7049b4eed49771cb24740471182b9399c0ea",
        "references/WorkLidar201.pdf": "d1bb57d1da3cb6ed7b5786ab0c47b260abc40a8ade242ae2be3d8f407ad7576f",
    }
    if not all(sha256_file(ROOT / name) == digest for name, digest in original_expected.items()):
        raise ValueError("Original archive/manuscript changed")
    preservation["original_archive_manuscript_unchanged"] = True
    write_json(REPORT / "PRESERVATION_RESULT.json", preservation)
    resource = {
        **execution,
        "condition_cpu_python_seconds": float(resources.python_cpu_seconds.sum()),
        "node_cpu_seconds_including_controls": float(resources.node_cpu_seconds.sum()),
        "python_peak_working_set_bytes": int(resources.python_peak_bytes.max()),
        "node_peak_working_set_bytes": int(resources.node_peak_bytes.max()),
        "scope": "Entire experiment wall time;condition Python CPU;Node CPU includes controls;separate process memory peaks,not additive",
        "postprocessing_note": "Supplementary anchor/aggregate/plot/test/packaging time is outside the experimental resource measurements",
        "GPU_used_by_pilot": False,
        "gpu_note": "Existing full-suite reproducibility tests may initialize CUDA;no classifier trained",
        "derivative_clouds_saved": False,
        "scratch": "One clean provenance baseline per take;compact masks and scalar diagnostics",
    }
    write_json(REPORT / "RESOURCE_USAGE.json", resource)
    summary = {
        "scientific_outcome": outcome,
        "recordings": 6,
        "conditions": 180,
        "zero_loss_controls": 6,
        "original_PCD_population": 766,
        "previous_clean_PCD_matches": 760,
        "previous_unmatched_first_frames": 6,
        "primary_clean_interior_callbacks": int(
            budgets[["category", "scan"]].drop_duplicates().shape[0]
        ),
        "paired_scan_conditions": len(budgets),
        "all_A_B_counts_equal": bool(budgets.equal_count.all()),
        "retained_native_points_compared_including_tails": int(
            prov.observed_native_points_including_rejected_tail.sum()
        ),
        "changed_XYZI_points": int(prov.changed_xyzi_points.sum()),
        "unmatched_provenance": int(prov.unmatched_provenance.sum()),
        "changed_channel_return_revision": int(prov.changed_laser_return_revision.sum()),
        "conditions_with_split": int((member.clean_intervals_split > 0).sum()),
        "conditions_with_merge": int((member.native_segments_merged > 0).sum()),
        "conditions_with_callback_loss": int((temp.callbacks < temp.zero_callbacks).sum()),
        "conditions_with_changed_export_count": int((temp.observations != temp.zero_exports).sum()),
        "empty_B_scan_conditions": int(temp.empty_B_scans.sum()),
        "spatial_coverage_B_minus_A_recording_effects": scalar_range(
            takes["paired_spatial_coverage_0.1"]
        ),
        "directional_NN_B_minus_A_recording_effects": scalar_range(
            takes["paired_directional_nn_mean_m"]
        ),
        "native_export_ratio_recording_seed_medians": scalar_range(temporal_takes.export_ratio),
        "callback_shift_ms_min": float(anchor.callback_change_min_ms.min()),
        "callback_shift_ms_max": float(anchor.callback_change_max_ms.max()),
        "missing_roi_scan_references": int(roi_references.clean_roi_points.isna().sum()),
        "empty_clean_roi_references": int((roi_references.clean_roi_points == 0).sum()),
        "physical_channels_and_point_time": "UNVERIFIED",
        "statistical_unit": "recording_take;seeds and frames nested",
        "equivalence_margin": None,
        "meaningful_effect_threshold": None,
        "condition_summary": condition_summary,
        "provisional_ROI_paired_retention_effects": scalar_range(
            takes["paired_roi_retained_fraction"]
        ),
    }
    write_json(REPORT / "RESULT_COUNTS.json", summary)
    figures(takes, temporal_takes, membership_takes)
    for arguments in [
        ["-m", "pytest", "-q"],
        ["-m", "ruff", "check", "src", "scripts", "tests"],
        ["-m", "ruff", "format", "--check", "src", "scripts", "tests"],
    ]:
        check, log = command(arguments)
        checks.append(check)
        logs.append(log)
    text = "\n\n".join(
        "COMMAND: " + c["command"] + "\n" + log + "\nEXIT_CODE: " + str(c["exit_code"])
        for c, log in zip(checks, logs, strict=True)
    )
    development = json.loads((OUT / "DEVELOPMENT_LOG.json").read_text(encoding="utf-8"))
    text += "\n\nDEVELOPMENT CHECKS:\n" + json.dumps(development, indent=2)
    (REPORT / "TEST_RESULTS.txt").write_text(
        text
        + "\nAuthoring Ruff findings were corrected before final checks;initial outputs were truncated in tool logs. No failed scientific observation was replaced.\n",
        encoding="utf-8",
    )
    if any(c["exit_code"] for c in checks):
        raise RuntimeError("Required check failed")
    passed = re.search(r"(\d+) passed", logs[1])
    if not passed:
        raise ValueError("Missing actual pytest result")
    summary["tests_passed"] = int(passed.group(1))
    write_json(REPORT / "RESULT_COUNTS.json", summary)
    node = subprocess.run(["node", "--version"], capture_output=True, text=True, check=False)
    previous_sources = json.loads(
        (ROOT / "reports/phase_003a_r1/RUN_PROVENANCE.json").read_text(encoding="utf-8")
    )["code"]["source_file_sha256"]
    inherited_dependencies = [
        "scripts/finalize_phase_003a.py",
        "src/lidar_debias/reproducibility.py",
        "src/lidar_debias/audit/tracking.py",
        "src/lidar_debias/audit/geometry.py",
        "src/lidar_debias/decoder_validation/governance.py",
        "src/lidar_debias/decoder_validation/pcap_reader.py",
    ]
    dependency_hashes = {name: sha256_file(ROOT / name) for name in inherited_dependencies}
    if any(previous_sources.get(name) != digest for name, digest in dependency_hashes.items()):
        raise ValueError("Inherited runtime dependency differs from approved previous source")
    provenance = {
        "phase": "003b",
        "date": "2026-11-30",
        "timezone": "Africa/Casablanca",
        "finalized_utc": datetime.now(UTC).isoformat(),
        "authorization_provenance": "CONFIRMED_BY_PROJECT_LEADER",
        "code": code_version(ROOT),
        "executed_code_snapshot": executed,
        "config_sha256": config_hash(config),
        "selection_sha256": frozen["selected_manifest_sha256"],
        "checks": checks,
        "experimental_command": [sys.executable, "scripts/run_phase_003b.py"],
        "experimental_exit_code": 0,
        "finalization_command": [
            sys.executable,
            "scripts/finalize_phase_003b.py",
            "--outcome",
            outcome,
        ],
        "node": node.stdout.strip(),
        "python": sys.version,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "scipy", "pandas", "matplotlib", "pytest", "ruff"]
        },
        "reference_commit": "4a098f4474320f103f14cdc08a13ac69ea20862f",
        "reference_decoder_sha256": "3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f",
        "reference_source_numerical_expressions_changed": False,
        "serialization_rule": "recorder.js value||0 before LE float32",
        "new_native_wrapper": "Own local PCAP streaming and callback/count tracing;zero-loss byte/provenance/time controls verify same decoder policy",
        "supplemental_anchor_trace": "Added to log the already required callback changes;deterministic count/azimuth parser cross-checked against every full native segment,not a new corruption design or fitted timing rule",
        "external_transmission": False,
        "third_party_source_redistributed": False,
        "network_modules_loaded": False,
        "host_firewall_changed": False,
        "isolation": "Restricted local workspace;reviewed VM decoder;no require/process/fetch inside VM;not a hostile-code security boundary",
        "training": False,
        "phase_004_started": False,
        "partitions_frozen": False,
        "dataset_scope": "Exactly six previously selected recordings",
        "source_and_config_no_unreported_changes": True,
        "inherited_dependencies_sha256_matched_to_approved_R1_snapshot": dependency_hashes,
        "host_span_reporting": "Public mask host spans recomputed with integer divisor ns-to-ms;avoids initial private scalar-log float-divisor epoch artefact without changing masks or replay",
        "development_checks": development,
    }
    write_json(REPORT / "RUN_PROVENANCE.json", provenance)
    docs(summary, resource, preservation, checks, activities)
    acceptance = {
        "status": "COMPLETE_FOR_SCIENTIFIC_REVIEW",
        "scientific_outcome": outcome,
        "controls": {
            "zero_loss_controls_passed": 6,
            "conditions_completed": 180,
            "matched_point_budgets": True,
            "DIFOP_preserved": True,
            "retained_XYZI_unchanged": summary["changed_XYZI_points"] == 0,
            "native_trace_validated": True,
            "historical_files_unchanged": True,
            "original_inputs_unchanged": True,
            "all_tests_and_Ruff_passed": True,
        },
        "physical_timing_verified": False,
        "population_equivalence_claimed": False,
        "phase_004_authorized": False,
        "artifact_validation": "artifacts/phase_003b_review.zip.validation.json",
    }
    write_json(REPORT / "ACCEPTANCE.json", acceptance)
    artifact = package()
    artifact.update(verify_history(ROOT, baseline))
    write_json(ROOT / "artifacts/phase_003b_review.zip.validation.json", artifact)
    print(json.dumps({"summary": summary, "artifact": artifact}, indent=2))


def docs(s, resource, preservation, checks, activities):
    invariance = (
        "Les valeurs retenues ne subissent pas de déformation intrinsèque dans ce pilote."
        if s["changed_XYZI_points"] == 0
        else "L'hypothèse d'invariance est contredite ; les changements doivent être investigués."
    )
    condition_table = "| Modèle | Perte cible | Δ couverture voxels | Δ distance directionnelle | Ratio callbacks | Ratio exports |\n|---|---:|---:|---:|---:|---:|\n"
    for row in s["condition_summary"]:
        condition_table += f"| {row['model']} | {row['rate'] * 100:.0f}% | {row['paired_occupancy_median'] * 100:.2f} points % | {row['paired_directional_distance_median_m'] * 1000:.2f} mm | {row['native_callback_ratio_median']:.3f} | {row['native_export_ratio_median']:.3f} |\n"
    protocol = """# Experimental protocol

Exactly the six approved Phase003A-R1 takes,with no replacement. Frozen YAML/hash in
PROTOCOL_FREEZE.json precedes participant corruptions. Three rates10/25/50%,five seeds,
independent Bernoulli and whole32-MSOP block bursts:180 conditions plus6 zero controls.
Original packets are read-only;DIFOP intact. No classifier,training split or full dataset.

All clean callbacks after the initial segment are primary fixed-membership intervals.
Initial pre-roll and EOF tail remain explicit boundaries. The six unmatched original
first PCDs remain in clean-PCD coverage766/760,not assumed to have recovered ownership.
All corrupted empties,rejected callbacks and tail observations remain in accounting.

A samples points uniformly without replacement to B's exact retained count in each
clean interval. B filters whole packet provenance with clean anchors fixed. C removes
the same whole MSOP records and lets the unchanged pinned decoder reconstruct freely.
Packets may contribute to multiple scans. Software identity is packet/block/slot plus
laser/return/revision;scan ordinal is grouping,not an identity match constraint.
Provenance-supported many-to-many grouping is reported;no nearest geometry/time fit.

Geometry uses0.10/0.25m voxel grids and1/2degree azimuth bins. Coverage is relative to
the clean full scene. Unsupported sectors are geometric proxies,not physical beam loss.
Directional distances use128 fixed evenly spaced clean row queries per scan,not all
clean points or a full Hausdorff distance. Median range,xyz extents and points/occupied
voxel are descriptive proxies. ROI bounds are fixed clean center+/-size/2 for the
operator-selected automatic track on previously matched exports only. They are not
verified body masks or tracking under corruption. Missing/empty ROI remain explicit.

Primary paired effects:median B-A differences across matched clean-scan pairs inside
one take/seed/condition;median across the five seeds within each take;then six-take
median and observed range. Difference of arm medians is also retained as a labelled
diagnostic. Frames/seeds are nested observations,not participants. No significance,
equivalence margin or data-tuned effect threshold is used. Activity summaries are pilot
descriptions with unequal take counts,not class generalization evidence.
"""
    corruption = """# Corruption specification

Independent losses are Bernoulli draws on ordered MSOP ordinals at the target rate;
realized counts/fractions are reported. RNG NumPy default_rng,seed derived from
SeedSequence([configured_seed,recording_category_number]). Burst losses partition
the MSOP sequence into fixed nonoverlapping32-packet blocks,randomly permute blocks
and select whole blocks nearest to the target count. Only the EOF block can be shorter.
Adjacent selected blocks coalesce into longer runs. This is simulated block-burst
loss,not a measured sensor error probability or a general Gilbert-Elliott process.
Run host spans use max-min recorded timestamps. DIFOP may occur between MSOP members
and is always retained. No packet is partially removed to match point budgets.

A's RNG substream uses SeedSequence([seed,category_number,clean_segment,77]) and
samples without replacement. B and C read the exact same retained packet-mask file,
with masks compactly saved locally and hashes reported. All source order/timestamp
ties and reversals remain in capture order. The actual128-query distance design,
grid/bins and seeds are frozen in YAML;no post-outcome parameter reduction occurred.
"""
    report = f"""# Phase 003B — pilote apparié de pertes de paquets et de points

Décision scientifique unique : **{s["scientific_outcome"]}**.
L'extension interne aux dégradations simulées est explicitement confirmée par le
responsable du projet : **CONFIRMED_BY_PROJECT_LEADER**. Aucun droit de redistribution,
certificat éthique ou licence nouvelle n'est inventé.

## Population,contrôles et protocole

Les six mêmes prises ont fourni180 conditions (deux modèles,trois taux,cinq graines)
et six contrôles sans perte. Tous les contrôles reproduisent exactement les points,
la provenance,l'ordre et les horodatages des callbacks propres de003A-R1.
Référence :{s["primary_clean_interior_callbacks"]} callbacks propres intérieurs.
La couverture PCD propre antérieure reste760/766 ; les six premières trames non
appariées restent visibles. Les premières frontières inconnues et queues incomplètes
sont comptabilisées et exclues du seul domaine géométrique principal avant simulation.

Les bras A (points aléatoires) et B (masquage par paquets à appartenance fixe) ont
exactement le même nombre de points dans chacune des{s["paired_scan_conditions"]} paires.
Le bras C utilise le même masque MSOP,conserve les DIFOP et reconstruit ses frontières
et exports librement. Les taux10/25/50% sont des objectifs de simulation ; les pertes
réalisées et durées hôte des rafales sont rapportées. Les blocs de rafale font32 MSOP.
NATIVE_OBSERVATION_AGGREGATES.csv distingue le budget retenu sur tous les segments,
les points effectivement visibles dans les callbacks et ceux sélectionnés pour export.
Le nombre de points d'un scan natif peut changer par regroupement sans changer les
valeurs retenues ; il n'est pas forcé à égaler celui d'un intervalle propre fixe.
Entre pertes indépendantes et rafales,un même taux nominal de paquets ne garantit pas
un même nombre global de points retenus. Les fractions réalisées sont rapportées ;
la comparaison entre modèles de perte reste descriptive,sans suppression partielle
de paquets pour fabriquer une égalité supplémentaire.

## Résultats mécanistes et géométriques

{condition_table}

Ces valeurs sont les médianes des six prises après agrégation des cinq graines dans
chaque prise/condition. Les écarts sont B-A à budget exact égal ; les rapports natifs
sont relatifs au contrôle sans perte. Les plages entre prises et les effets individuels
figurent dans CONDITION_SUMMARY.csv et PAIRED_BY_RECORDING.csv.
Les intervalles non affectés restent dans les comparaisons : un effet médian nul
n'est pas remplacé par une analyse filtrée plus favorable. Les proportions d'intervalles
intacts,partiellement perdus et vides sont rapportées dans
RETENTION_DISTRIBUTION_BY_RECORDING.csv. La médiane des fractions par intervalle
ne doit pas être confondue avec la fraction globale de points retenus sur une prise.

Sur{s["retained_native_points_compared_including_tails"]} points natifs retenus,y compris
les segments rejetés et les queues,{s["changed_XYZI_points"]} valeurs XYZI changées,
{s["unmatched_provenance"]} provenances sans référence et{s["changed_channel_return_revision"]}
changements d'interprétation laser/retour/révision ont été observés.
{invariance} Les pertes structurées enlèvent de l'information et peuvent changer
son groupement temporel.

Effets par prise B-A sur la couverture de voxels de0,10m :
{json.dumps(s["spatial_coverage_B_minus_A_recording_effects"], ensure_ascii=False)}.
Effets B-A sur la moyenne des distances directionnelles estimée par128 requêtes fixes :
{json.dumps(s["directional_NN_B_minus_A_recording_effects"], ensure_ascii=False)} m.
Ces plages portent sur les médianes des graines au sein des prises/conditions,
et ne sont ni des intervalles de confiance ni des participants indépendants.
Les sensibilités0,25m et2degrés,les étendues,les densités et ROI provisoires restent
dans les tables agrégées. Une zone angulaire vide ne prouve pas un faisceau physique absent.
Effets appariés sur la rétention des ROI provisoires :
{json.dumps(s["provisional_ROI_paired_retention_effects"], ensure_ascii=False)}.
Les effets de signe opposé ou nuls restent dans les tables ; aucune domination
universelle des pertes par paquets sur les pertes par points n'est postulée.

## Reconstruction et temporalité

{s["conditions_with_split"]} conditions montrent des intervalles propres répartis
sur plusieurs segments natifs ;{s["conditions_with_merge"]} montrent des regroupements
de plusieurs intervalles propres dans un segment natif.
{s["conditions_with_callback_loss"]} conditions réduisent le nombre de callbacks et
{s["conditions_with_changed_export_count"]} changent le nombre d'exports.
Rapports d'exports natifs/contrôle après agrégation des graines dans les prises :
{json.dumps(s["native_export_ratio_recording_seed_medians"], ensure_ascii=False)}.
Les différences d'ancrage des callbacks appuyés par provenance vont de
{s["callback_shift_ms_min"]} à{s["callback_shift_ms_max"]} ms. Aucun temps n'est attribué
aux scans absents. Les durées manquantes utilisent les intervalles attendus du contrôle
propre,distincts de l'étendue des observations réellement disponibles.
Une durée d'ancrages propres non couverts n'est pas une durée d'aveuglement du capteur :
un autre export natif peut se situer à proximité. Les écarts réels entre exports sont
rapportés séparément.

Le contrôle supplémentaire des ancrages est dérivé des azimuts,comptages et horloges
hôte des paquets ; tous ses segments,queues,comptages de callbacks et exports sont
comparés aux replays natifs complets. Il n'applique aucun décalage ajusté. Les données
restent dans l'ordre PCAP,y compris les égalités et inversions d'horodatage.

## Interprétation et limites

{s["empty_B_scan_conditions"]} observations fixes B vides sont conservées. Les distances
et étendues non définies restent manquantes,avec disponibilité rapportée séparément ;
elles ne deviennent pas des distances nulles dans les médianes.

Les prises constituent les unités expérimentales ; les scans et les cinq graines sont
imbriqués. Les différences sont descriptives : aucune marge d'équivalence ni seuil
d'effet pertinent n'a été justifié à l'avance. Aucun résultat nul n'est supprimé.
La pertinence pour un futur HAR est une hypothèse à discuter,aucune exactitude de
classification ni risque de prédiction n'étant mesuré. Ce pilote n'établit aucune
originalité méthodologique,probabilité de panne physique ou généralisation de population.
Les identités de canal et le temps physique par point restent non vérifiés.
Les effets temporels dépendent de la distribution des horodatages de réception hôte
et de la politique d'export du logiciel épinglé. Ils ne constituent pas une validation
indépendante de la chronologie physique du capteur. Le nombre de prises n'est pas un
effectif de participants indépendants.

La cohérence exacte des valeurs retenues est un résultat nul important : l'accès aux
paquets n'introduit pas à lui seul une déformation géométrique nouvelle. Une représentation
déjà décodée,munie de provenance et de la même logique de regroupement,pourrait représenter
ces mêmes effets logiciels. Le contraste étudié porte sur le masquage aléatoire simple,
la structure des pertes et la chaîne de reconstruction/export,sans revendication de nouveauté.

Les ROI issues des régions propres sélectionnées par l'opérateur sont des propositions
géométriques automatiques ; elles ne sont ni masques corporels vérifiés ni suivi fonctionnel
sous corruption. Les distances directionnelles sont estimées sur128 lignes fixes et
ne représentent pas une distance de Hausdorff complète. Les points répétés et leurs
multiplicités sont conservés ; aucune identité unique des lignes PCD originales n'est déduite.
{s["missing_roi_scan_references"]} références de ROI sont indisponibles et
{s["empty_clean_roi_references"]} sont disponibles mais vides avant dégradation.
Ces cas restent distincts d'une ROI initialement non vide devenue vide sous un masque.

## Ressources,vérifications et remise

Temps mural total du pilote :{resource["wall_seconds"]:.3f}s. CPU Python mesuré sur les
conditions :{resource["condition_cpu_python_seconds"]:.3f}s ; CPU Node avec contrôles :
{resource["node_cpu_seconds_including_controls"]:.3f}s. Pics de mémoire de travail :
Python{resource["python_peak_working_set_bytes"] / 2**20:.1f}Mio et Node
{resource["node_peak_working_set_bytes"] / 2**20:.1f}Mio,mesures de processus séparées.
Ces mesures expérimentales excluent les post-traitements agrégés,figures,tests et archivage.
Scratch propre réutilisable :{resource["scratch_bytes"]}octets. Aucun nuage corrompu
n'est conservé durablement ; seuls masques,références propres et diagnostics locaux le sont.

La suite complète comporte{s["tests_passed"]} tests réussis ; Ruff lint et format passent.
Les commandes complètes et résultats sont dans TEST_RESULTS.txt.
{preservation["historical_files_verified"]} fichiers historiques sont inchangés ; les
entrées sélectionnées,le RAR original et le manuscrit conservent leurs empreintes.
L'archive contient exclusivement code du projet,configuration,agrégats et figures non
spatiales. Aucun entraînement,partition figée,publication de dérivés ou Phase004.
"""
    decision = f"""# Scientific decision

Exactly one primary outcome: **{s["scientific_outcome"]}**.
RQ1: Exact A/B count pairing holds for{s["paired_scan_conditions"]} clean-interval
conditions. Recording-level paired occupancy effects (0.10m) are
{json.dumps(s["spatial_coverage_B_minus_A_recording_effects"])};directional distance
effects in metres are{json.dumps(s["directional_NN_B_minus_A_recording_effects"])}.
Both grid/bin resolutions and counterexamples are retained in the complete tables.

RQ2: Native reconstruction produces supported merges in{s["conditions_with_merge"]}
conditions,splits in{s["conditions_with_split"]},callback-count losses in
{s["conditions_with_callback_loss"]} and changed export counts in
{s["conditions_with_changed_export_count"]}. The same retained software measurements
have{s["changed_XYZI_points"]} XYZI changes. Distinction is in missing geometry,
group membership and observation availability,not an invented intrinsic point deformation.

RQ3: CONDITION_SUMMARY.csv reports all six loss-model/severity combinations with
actual retained budgets and host spans. Random-point counts match within each A/B pair;
independent and burst models are not forced to identical global point budgets.

RQ4: All six takes and five nested seeds are retained. Individual recording effects
and activity-level descriptive consistency are available;activity groups are small
and unbalanced,and take counts are not independent participant counts.

RQ5: The observed software mechanisms motivate scientific discussion of a bounded
future robustness study. They do not demonstrate HAR accuracy effects or prediction risk.
No training,methodological novelty or Phase004 is authorized by this decision.

Evidence is in RESULT_COUNTS.json,PAIRED_BY_RECORDING.csv,TEMPORAL_BY_RECORDING.csv
and REPORT.md. Interpretation is bounded to these six takes and this pinned pipeline.
No meaningful-effect threshold or equivalence margin is retrofitted. A future HAR
study requires scientific reassessment and explicit authorization;no Phase004 follows.
Retained XYZI consistency establishes software-local invariance,not physical accuracy.
The decision does not establish methodological originality or HAR prediction effects.
"""
    docs_map = {
        "REPORT.md": report,
        "EXECUTIVE_SUMMARY.md": f"""# Executive summary

Primary scientific outcome: **{s["scientific_outcome"]}**.
All 180 loss conditions and 6 zero controls on the same 6 recordings completed.
Every zero control matches the approved clean point/provenance/clock/order baseline.
Exactly paired A/B point counts hold in{s["paired_scan_conditions"]} scan conditions.

Across{s["retained_native_points_compared_including_tails"]} retained native point
comparisons,there are{s["changed_XYZI_points"]} XYZI changes and
{s["unmatched_provenance"]} unmatched software identities. This important null result
does not support intrinsic deformation of retained measurements in the pinned decoder.

Native reconstruction exhibits merges in{s["conditions_with_merge"]} conditions,
splits in{s["conditions_with_split"]},callback losses in{s["conditions_with_callback_loss"]}
and changed export counts in{s["conditions_with_changed_export_count"]}.
CONDITION_SUMMARY.csv and per-recording tables separate these pipeline effects from
the structured geometry effects at exactly equal A/B point budgets.

Five seeds and frames are nested inside each recording. Six takes are not six independent
participants. No equivalence margin,significance claim or retrospective meaningful-effect
threshold is used. Actual full-scene budgets,ROI availability,empty observations and
counterexamples remain explicit. Physical channel/time accuracy and HAR prediction
effects are unverified. No training,publication,split freezing or Phase004 occurred.
""",
        "EXPERIMENTAL_PROTOCOL.md": protocol,
        "CORRUPTION_SPECIFICATION.md": corruption,
        "SCIENTIFIC_DECISION.md": decision,
        "CONTROL_VALIDATION.md": """# Controls\n\nSix byte/provenance/clock/order zero controls pass. Mask regeneration is exact;DIFOP and original order are preserved. Every A/B scan has equal point counts. Every B/C mask is the same file. Point/revision/return consistency and total accounting include rejected segments and tails. Packet-derived anchor traces match every actual native segment count,callback/export count and tail. Historical/input hashes remain equal. Empty observations and unknown boundaries remain explicit. See CONTROL_AGGREGATES.csv,PROVENANCE_AGGREGATES.csv and TEST_RESULTS.txt.\n""",
        "GEOMETRIC_RESULTS.md": """# Geometry\n\nPAIRED_BY_RECORDING.csv contains seed-collapsed take effects with both grid/bin sensitivities,xyz extents,range,density proxies and provisional ROI retention. Primary effects are medians of within-scan B-A differences,then seed medians within take. Distance queries use128 fixed clean row indices,not all points. Raw coordinates,maps and frame-level records remain local. An empty observation has zero count/coverage and undefined NN/range/extent metrics,not fabricated zero distance.\n""",
        "TEMPORAL_RESULTS.md": """# Temporal results\n\nTEMPORAL_BY_RECORDING.csv separates callback counts,exports,actual inter-export gaps,duration and clean export-anchor support. A missing clean export anchor need not mean absence of another nearby native observation;clean-anchor unsupported duration is not sensor blind time. CALLBACK_ANCHOR_AGGREGATES.csv additionally reports sum(max(actual inter-export interval minus configured export period,0)),a descriptive excess-duration proxy without assigning timestamps to absent scans. MEMBERSHIP_BY_RECORDING.csv reports split/merge support,without forced1:1 alignment. Native-minus-clean callback changes use provenance-supported edges. Many-to-many edges and exact host anchors are retained locally. The deterministic anchor parser is cross-checked against every full native segment count,callback/export count,tail and maximum inter-export interval;it is not independent physical timing validation.\n""",
        "PROVENANCE_RESULTS.md": """# Provenance\n\nCompare packet/block/slot identities and native laser/return/revision values,with scan membership separate. Duplicate XYZI remain distinct measurements and multiplicity is conserved. Retained-point equality is exact float32 XYZI after the validated recorder value||0 serialization. Native callbacks,rejected segments and buffered tail all enter accounting. A coordinate invariant/null result is retained explicitly. No original-row identity or physical channel validation is claimed.\n""",
        "PAIRED_ANALYSIS.md": """# Paired analysis\n\nA/B pairs share the same clean interval and exact point count. Report median paired frame differences inside each take/seed/condition;collapse five seeds inside the take;report six-take median/range. The raw difference of arm medians is separately retained. Paired recording tables include activity labels solely for descriptive consistency inspection. Six takes do not support strong population claims;there are no p-values or significance-based equivalence claims. Masks and repeated frames do not increase the number of participants.\n""",
        "LIMITATIONS.md": """# Limitations\n\nSix selected takes,single dataset and environment;unequal activity take counts. Synthetic packet failures are not calibrated physical probabilities. Thirty-two-MSOP block bursts are one chosen correlation scale. Geometry is full-scene and grid/bin dependent;sensitivity scales are reported. Nearest distances use128 fixed query rows and can miss local extremes. ROI is an automatic fixed clean proposal with missing/empty support,not a verified person mask or live tracker. Native grouping and export state may dominate apparent frame-level severity. No physical point timing/channel truth,classification risk,training,new methodology or population equivalence is established. Native geometry comparisons establish retained-value invariance;primary coverage/distance comparisons use fixed clean intervals. Scratch is a clean temporary reference,not a permanent training dataset.\n""",
        "HANDOFF.md": """# Phase003B handoff\n\nReview REPORT.md,RESULT_COUNTS.json,protocol,controls and nested take summaries. Verify detached SHA,CRC and every internal manifest entry. Preserve all preceding artifacts and this phase. Masks and detailed per-frame/provenance records remain local under outputs/phase_003b;no corrupted clouds are published. General permissions and this specific internal degradation extension are confirmed by the project leader;do not reopen them. No HAR training,partitions,publication,expansion or Phase004 is authorized.\n""",
    }
    for name, text in docs_map.items():
        text = re.sub(r"([,;])(?=[A-Za-zÀ-ÿ])", r"\1 ", text)
        text = re.sub(
            r"\b(fourni|de|reste|des|taux|font|Sur|et|par|sensibilités|à|sur|Python|Node|comporte|Phase|uses|use|nonoverlapping|actual|rates|plus)(?=\d)",
            r"\1 ",
            text,
        )
        text = re.sub(r"(?<=\d)(?=(?:Mio|octets|ms|s|degrés|m)\b)", " ", text)
        text = re.sub(r"(?<=\d)(?=%)", " ", text)
        text = re.sub(r" :(?=\S)", " : ", text)
        (REPORT / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outcome",
        required=True,
        choices=[
            "DISTINCT_MECHANISMS_SUPPORTED",
            "STRUCTURED_GEOMETRY_ONLY",
            "NO_CLEAR_DISTINCTION",
            "INCONCLUSIVE_OR_BLOCKED",
        ],
    )
    main(parser.parse_args().outcome)
