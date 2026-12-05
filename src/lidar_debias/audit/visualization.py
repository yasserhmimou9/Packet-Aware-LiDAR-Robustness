"""Reproducible descriptive figures. Detailed chronology, spatial maps and ROIs stay local."""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from .common import ACTIVITIES, write_json
from .geometry import roi_statistics
from .pcd_reader import read_pcd

COLORS = dict(zip(ACTIVITIES, ["#24527a", "#178582", "#d99032", "#8a638f"], strict=True))
SAFE_FIGURES = {
    "anomaly_summary",
    "activity_frames",
    "activity_takes",
    "recording_durations",
    "sampling_intervals",
    "point_counts",
    "tracking_activity",
    "spatial_overlap",
    "missingness_summary",
}


def generate_figures(root: Path, config: dict, frames, takes, intervals, facts):
    output, reports = root / config["output_root"], root / config["report_root"]
    local = output / "figures"
    local.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )
    captions = {}

    def save(fig, name, caption):
        fig.text(
            0.01,
            0.012,
            textwrap.fill(caption, width=int(fig.get_figwidth() * 16)),
            ha="left",
            va="bottom",
            fontsize=8,
        )
        if name.startswith("spatial_occupancy"):
            fig.subplots_adjust(
                left=0.06, right=0.88, bottom=0.10, top=0.95, hspace=0.35, wspace=0.25
            )
        elif name == "tracking_activity":
            fig.tight_layout(rect=(0, 0.10, 1, 0.83))
        else:
            fig.tight_layout(rect=(0, 0.10, 1, 1))
        for suffix in ("png", "pdf"):
            fig.savefig(local / f"{name}.{suffix}", bbox_inches="tight")
            if name in SAFE_FIGURES:
                target = reports / f"figures/{name}.{suffix}"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((local / f"{name}.{suffix}").read_bytes())
        captions[name] = {
            "caption": caption,
            "review_approved_nonidentifying_aggregate": name in SAFE_FIGURES,
        }
        plt.close(fig)

    for kind, field in (("frames", "frames"), ("takes", "takes")):
        rows = {r["activity"]: r for r in facts["classes"]}
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        values = [rows.get(a, {}).get(field, 0) for a in ACTIVITIES]
        bars = ax.bar(ACTIVITIES, values, color=[COLORS[a] for a in ACTIVITIES], width=0.62)
        ax.bar_label(bars, fmt="%d", padding=5)
        ax.set_ylim(0, max(values) * 1.15)
        ax.set_ylabel(f"Number of {kind}")
        ax.set_title(f"Activity coverage by {kind}")
        save(
            fig,
            f"activity_{kind}",
            f"All {len(frames):,} PCD frames / {len(takes)} takes. "
            "Operator activity labels; no independent label validation.",
        )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.arange(0, max(takes.duration_session_s.max(), takes.observed_duration_s.max()) + 2, 1)
    ax.hist(
        takes.duration_session_s,
        bins=bins,
        alpha=0.65,
        label="Session-reported duration",
        color="#24527a",
    )
    ax.hist(
        takes.observed_duration_s,
        bins=bins,
        histtype="step",
        linewidth=2,
        label="First-to-last frame span",
        color="#d99032",
    )
    ax.set(
        xlabel="Duration (s)",
        ylabel="Number of takes",
        title="Recording duration: separate definitions",
    )
    ax.legend()
    save(
        fig,
        "recording_durations",
        f"n={len(takes)} takes. Session durations and sampled-frame spans differ; "
        "planned duration is not observed duration.",
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    values = intervals.interval_ms.dropna().to_numpy()
    ax.hist(
        values,
        bins=np.arange(np.floor(values.min()) - 1, np.ceil(values.max()) + 2),
        color="#24527a",
    )
    ax.axvline(200, color="#d99032", linestyle="--", label="Requested interval: 200 ms")
    ax.set_yscale("log")
    ax.set(
        xlabel="Consecutive frame interval (ms)",
        ylabel="Interval count (log scale)",
        title="Observed temporal sampling",
    )
    ax.legend()
    save(
        fig,
        "sampling_intervals",
        f"n={len(values):,} within-take intervals. Frames are temporally dependent; "
        "a longer interval does not by itself establish a missing frame.",
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    groups = [frames.loc[frames.activity.eq(a), "points"].dropna().to_numpy() for a in ACTIVITIES]
    violins = ax.violinplot(groups, showmedians=True, showextrema=True)
    for body, activity in zip(violins["bodies"], ACTIVITIES, strict=True):
        body.set_facecolor(COLORS[activity])
        body.set_alpha(0.7)
    ax.set_xticks(
        range(1, 5), [f"{a}\nn={len(v):,}" for a, v in zip(ACTIVITIES, groups, strict=True)]
    )
    ax.set(ylabel="Full-scene points per PCD frame", title="Full-scene point-count distributions")
    save(
        fig,
        "point_counts",
        (
            "All valid PCD files; counts include people, furniture and "
            "room surfaces. They are not person-focused point counts."
        ),
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    tracking = {r["activity"]: r for r in facts["tracking"]}
    bottom = np.zeros(4)
    for state, color in (
        ("MATCHED", "#178582"),
        ("SELECTED_ABSENT", "#d99032"),
        ("NO_SELECTION", "#8a638f"),
        ("MALFORMED_OR_UNAVAILABLE", "#ba4a4a"),
    ):
        values = np.array([tracking[a][state] / tracking[a]["frames"] for a in ACTIVITIES])
        ax.bar(ACTIVITIES, values, bottom=bottom, color=color, label=state.replace("_", " "))
        bottom += values
    ax.set(
        ylabel="Fraction of all frames", ylim=(0, 1.12), title="Selected-track binding availability"
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        fontsize=8,
        frameon=False,
    )
    save(
        fig,
        "tracking_activity",
        f"All {len(frames):,} frames retained. A matching automatic track measures availability, "
        "never tracking or localization accuracy.",
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for activity in ACTIVITIES:
        subset = takes[takes.activity.eq(activity)]
        stamps = pd.to_datetime(subset.first_timestamp_ms, unit="ms", utc=True)
        ax.scatter(stamps, subset.acquisition_order, s=20, color=COLORS[activity], label=activity)
    ax.set(
        xlabel="First sampled-frame host timestamp (UTC)",
        ylabel="Recording order",
        title="Acquisition chronology - internal only",
    )
    ax.legend(ncol=4)
    save(
        fig,
        "acquisition_chronology",
        (
            "Detailed acquisition timing remains local. Recording order "
            "and date can be associated with activity; takes are not "
            "proven independent."
        ),
    )

    fig, ax = plt.subplots(figsize=(11, 4.5))
    availability = (
        frames.assign(present=frames.tracking_state.eq("MATCHED"))
        .groupby("take", sort=False)
        .present.mean()
    )
    values = takes["take"].map(availability)
    ax.bar(takes.acquisition_order, values, color=takes.activity.map(COLORS), width=1)
    ax.set(
        xlabel="Recording order",
        ylabel="Matching-track fraction",
        ylim=(0, 1.05),
        title="Track availability across all recordings - internal only",
    )
    save(
        fig,
        "track_availability_recordings",
        (
            "All takes, including zero-availability recordings. Bars "
            "summarize dependent frames within each take; automatic "
            "binding availability is not accuracy."
        ),
    )

    spatial = frames.dropna(subset=["center_x_m", "center_y_m"])
    xmin, xmax = np.floor(spatial.center_x_m.min()), np.ceil(spatial.center_x_m.max())
    ymin, ymax = np.floor(spatial.center_y_m.min()), np.ceil(spatial.center_y_m.max())
    for weighting in ("frame", "take"):
        fig, axes = plt.subplots(3, 4, figsize=(13, 9), sharex=True, sharey=True)
        for r, resolution in enumerate(config["spatial_grid_m"]):
            xedges, yedges = (
                np.arange(xmin, xmax + resolution, resolution),
                np.arange(ymin, ymax + resolution, resolution),
            )
            for c, activity in enumerate(ACTIVITIES):
                subset = spatial[spatial.activity.eq(activity)]
                weights = np.ones(len(subset))
                if weighting == "take":
                    weights = 1 / subset.groupby("take")["take"].transform("size").to_numpy()
                hist, _, _ = np.histogram2d(
                    subset.center_x_m, subset.center_y_m, bins=(xedges, yedges), weights=weights
                )
                mass = hist / hist.sum()
                ax = axes[r, c]
                image = ax.pcolormesh(
                    xedges,
                    yedges,
                    np.ma.masked_equal(mass.T, 0),
                    cmap="viridis",
                    norm=LogNorm(vmin=1e-5, vmax=1),
                    shading="flat",
                )
                ax.plot(0, 0, "*", color="black", markersize=7)
                ax.set_title(
                    f"{activity} | {resolution:.2f} m\n"
                    f"n={len(subset):,}, takes={subset['take'].nunique()}",
                    fontsize=9,
                )
                ax.set_aspect("equal")
                if r == 2:
                    ax.set_xlabel("Sensor-frame X (m)")
                if c == 0:
                    ax.set_ylabel("Sensor-frame Y (m)")
        fig.colorbar(
            image,
            ax=axes.ravel().tolist(),
            label="Within-class normalized cell mass",
            fraction=0.015,
            pad=0.015,
        )
        save(
            fig,
            f"spatial_occupancy_{weighting}",
            f"INTERNAL ONLY. Unverified selected-track centres; {weighting}-weighted. "
            "Common bounds/log colour scale; missing positions excluded only from this map.",
        )

    fig, axes = plt.subplots(3, 2, figsize=(9, 10))
    for r, resolution in enumerate(config["spatial_grid_m"]):
        for c, weighting in enumerate(("frame", "take")):
            matrix = np.eye(4)
            for row in facts["spatial_overlap"]:
                if row["grid_m"] == resolution and row["weighting"] == weighting:
                    i, j = ACTIVITIES.index(row["activity_a"]), ACTIVITIES.index(row["activity_b"])
                    matrix[i, j] = matrix[j, i] = row["overlap_coefficient"]
            ax = axes[r, c]
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu")
            ax.set_xticks(range(4), ACTIVITIES, rotation=35, ha="right")
            ax.set_yticks(range(4), ACTIVITIES)
            ax.set_title(f"{weighting}-weighted | grid {resolution:.2f} m", fontsize=10)
            for i in range(4):
                for j in range(4):
                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:.2f}",
                        ha="center",
                        va="center",
                        color="white" if matrix[i, j] > 0.6 else "black",
                        fontsize=9,
                    )
    save(
        fig,
        "spatial_overlap",
        (
            "Overlap = sum of minimum normalized class cell masses (0 "
            "disjoint, 1 identical). Unverified track proxies; grid "
            "sensitivity is descriptive, not evidence of model shortcut "
            "use."
        ),
    )

    fig, axes = plt.subplots(1, 4, figsize=(13, 4.5), sharey=True)
    for ax, activity in zip(axes, ACTIVITIES, strict=True):
        subset = frames[frames.activity.eq(activity) & (frames.roi_density_points_m3 > 0)].dropna(
            subset=["sensor_distance_m"]
        )
        ax.hexbin(
            subset.sensor_distance_m,
            subset.roi_density_points_m3,
            gridsize=24,
            mincnt=1,
            bins="log",
            yscale="log",
            cmap="viridis",
        )
        ax.set(xlabel="Estimated sensor distance (m)", title=f"{activity}\nn={len(subset):,}")
    axes[0].set_ylabel("Provisional ROI points / m³ (log)")
    save(
        fig,
        "sensor_distance_density",
        (
            "INTERNAL ONLY. Hexbin counts summarize unverified symmetric "
            "track ROIs. Zero/invalid ROI densities omitted from this log"
            " plot only; all frames remain in inventories."
        ),
    )

    fig, axes = plt.subplots(4, 5, figsize=(14, 10), squeeze=False)
    examples = []
    for r, activity in enumerate(ACTIVITIES):
        subset = frames[frames.activity.eq(activity)]
        valid = subset[subset.roi_points.notna()]
        selected = (
            [
                valid.iloc[0],
                valid.iloc[len(valid) // 2],
                valid.iloc[-1],
                valid.loc[valid.roi_points.idxmin()],
            ]
            if len(valid)
            else []
        )
        missing = subset[subset.roi_points.isna()]
        selected += [missing.iloc[0] if len(missing) else None]
        for c, label in enumerate(
            ("first valid", "median valid", "last valid", "minimum ROI points", "first missing ROI")
        ):
            ax = axes[r, c]
            row = selected[c] if c < len(selected) else None
            if row is None:
                ax.text(0.5, 0.5, "No matching example", ha="center", transform=ax.transAxes)
                ax.set_title(f"{activity} | {label}", fontsize=8)
                continue
            examples.append(
                {
                    "activity": activity,
                    "rule": label,
                    "take": row["take"],
                    "frame_id": int(row.frame_id),
                    "roi_points": None if pd.isna(row.roi_points) else int(row.roi_points),
                }
            )
            if pd.isna(row.roi_points):
                ax.text(
                    0.5, 0.5, row.tracking_state, ha="center", transform=ax.transAxes, fontsize=8
                )
            else:
                pcd = read_pcd(root / row.pcd_path)
                xyz = np.column_stack([pcd.points[a] for a in "xyz"])
                center = np.array([row[f"center_{a}_m"] for a in "xyz"])
                size = np.array([row[f"roi_bbox_{a}_m"] for a in "xyz"])
                _, points = roi_statistics(xyz, center - size / 2, center + size / 2)
                ax.scatter(
                    points[:, 0] - center[0],
                    points[:, 2],
                    c=points[:, 2],
                    s=2,
                    cmap="viridis",
                    rasterized=True,
                )
            ax.set_title(
                f"{activity}: {label}\n{row['take']}, frame {int(row.frame_id)} "
                f"| n={row.roi_points:g}",
                fontsize=7,
            )
            ax.set_xlabel("X - track centre (m)", fontsize=7)
            if c == 0:
                ax.set_ylabel("Sensor Z (m)", fontsize=8)
    save(
        fig,
        "representative_geometry",
        (
            "INTERNAL ONLY. Deterministic "
            "first/median/last/minimum-count/first-missing examples. "
            "Symmetric centre +/- size/2, no padding. Automatic regions "
            "are not body masks or geometric ground truth."
        ),
    )
    write_json(output / "GEOMETRY_EXAMPLE_SELECTION.json", examples)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = [
        "Matching selected track",
        "Valid provisional ROI",
        "ROI with >=32 points",
        "Populated destination",
        "Finite valid PCD",
    ]
    values = [
        facts["matched_selected_track_frames"],
        facts["valid_roi_frames"],
        facts["roi_frames_at_least32"],
        facts["intended_destination_populated_frames"],
        facts["pcd_valid"],
    ]
    bars = ax.barh(
        labels,
        np.array(values) / len(frames),
        color=["#178582", "#24527a", "#24527a", "#d99032", "#178582"],
    )
    ax.bar_label(bars, labels=[f"{n:,}/{len(frames):,}" for n in values], padding=3, fontsize=9)
    ax.set(
        xlabel="Fraction of all PCD frames",
        xlim=(0, 1.28),
        title="Data availability and quality summary",
    )
    save(
        fig,
        "missingness_summary",
        (
            "All-frame denominators; absent destinations are missing "
            "metadata, not inferred negatives. Technical validity and "
            "automatic-ROI availability do not establish label or "
            "geometry accuracy."
        ),
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = [
        "Malformed PCD files",
        "Nonfinite XYZI values",
        "Truncated PCAP records",
        "Large proxy steps at ID changes",
        "Empty provisional ROIs",
    ]
    values = [
        facts["pcd_failures"],
        facts["nonfinite_values"],
        facts["pcap_truncated_records"],
        sum(row["count"] for row in facts["issues"] if row["category"] == "provisional_track_jump"),
        facts.get("roi_zero_point_frames", 0),
    ]
    bars = ax.barh(labels, values, color="#d99032")
    ax.bar_label(bars, padding=4)
    ax.set(
        xlabel="Count (object/event type stated in each label)",
        title="Technical and provisional-geometry findings",
        xlim=(0, max(values) + 1.5),
    )
    save(
        fig,
        "anomaly_summary",
        (
            "All accessible files audited. Proxy steps at selected-ID "
            "changes do not establish physical motion or tracking "
            "error; automatic ROI geometry is unverified."
        ),
    )
    write_json(output / "FIGURE_CAPTIONS.json", captions)
    write_json(
        reports / "FIGURE_DISCLOSURE.json",
        {
            "approved_aggregate_figures": sorted(SAFE_FIGURES),
            "excluded_local_figures": sorted(set(captions) - SAFE_FIGURES),
            "basis": (
                "Only non-identifying class/global aggregate figures copied; "
                "all detailed spatial, chronological and geometry views stay "
                "local"
            ),
        },
    )
