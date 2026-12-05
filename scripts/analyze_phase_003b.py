"""Deterministic anchor/count trace supplement;cross-check every native segment count."""

import csv
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from lidar_debias.decoder_validation.pcap_reader import iter_packets
from lidar_debias.packet_robustness.temporal import segment_anchors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_003b"


def main():
    selected = json.loads(
        (ROOT / "outputs/phase_003a_r1/selected_take_manifest.json").read_text(encoding="utf-8")
    )["selected"]
    plan = pd.read_csv(OUT / "packet_mask_summary.csv")
    observed = pd.read_csv(OUT / "boundary_accounting.csv")
    temporal = pd.read_csv(OUT / "temporal_metrics.csv")
    edges = []
    summaries = []
    for number, item in enumerate(selected, 1):
        category = f"R{number:02d}"
        if not (plan.category == category).any():
            continue
        take = ROOT / "data/raw/WorkLiDAR-201" / item["row"]["take"]
        rows = []
        with (take / "raw.pcap").open("rb") as stream:
            for packet in iter_packets(stream):
                if packet.payload[:4] != bytes.fromhex("55aa055a"):
                    continue
                for block in range(12):
                    offset = 42 + 100 * block
                    if packet.payload[offset : offset + 2] != b"\xff\xee":
                        raise ValueError("Unsupported malformed block")
                    azimuth = struct.unpack_from(">H", packet.payload, offset + 2)[0]
                    raw = np.frombuffer(
                        packet.payload[offset + 4 : offset + 100], dtype="u1"
                    ).reshape(32, 3)
                    distance = raw[:, 0].astype("u4") * 256 + raw[:, 1]
                    count = int(np.count_nonzero(distance * 0.0025 >= 0.1))
                    rows.append((packet.ordinal, azimuth, count, packet.timestamp_ns / 10**6))
        data = np.asarray(rows, dtype="f8")
        ordinals = data[:, 0].astype("u4")
        clean = segment_anchors(
            ordinals,
            data[:, 1],
            data[:, 2].astype("i4"),
            data[:, 3],
            rate=float(item["row"]["nominal_sample_hz"]),
        )
        for _, condition in plan[plan.category == category].iterrows():
            name = condition["condition"]
            dropped = json.loads(
                (OUT / f"masks/{category}_{name}.json").read_text(encoding="utf-8")
            )
            native = segment_anchors(
                ordinals,
                data[:, 1],
                data[:, 2].astype("i4"),
                data[:, 3],
                dropped,
                rate=float(item["row"]["nominal_sample_hz"]),
            )
            measured = observed[(observed.category == category) & (observed.condition == name)]
            actual = temporal[(temporal.category == category) & (temporal.condition == name)].iloc[
                0
            ]
            assert list(measured.points) == [r["points"] for r in native["segments"]]
            assert (
                native["callbacks"] == actual.callbacks and native["exports"] == actual.observations
            )
            assert native["tail_points"] == actual.tail_points
            exported_times = [r["timestamp"] for r in native["segments"] if r["sampled"]]
            intervals = np.diff(exported_times)
            if len(intervals):
                assert float(np.max(intervals)) == actual.longest_gap_ms
            excess = float(
                np.maximum(intervals - 1000 / float(item["row"]["nominal_sample_hz"]), 0).sum()
            )
            left = clean["block_segment"][native["kept"]]
            right = native["block_segment"]
            weights = data[:, 2][native["kept"]].astype("i8")
            positive = weights > 0
            codes = left[positive].astype("i8") * 100000 + right[positive]
            unique, inverse = np.unique(codes, return_inverse=True)
            counts = np.bincount(inverse, weights=weights[positive]).astype("i8")
            changes = []
            for code, count in zip(unique, counts, strict=True):
                a = int(code // 100000)
                b = int(code % 100000)
                ca = clean["segments"][a - 1]
                na = native["segments"][b - 1]
                delta = (
                    na["timestamp"] - ca["timestamp"] if ca["callback"] and na["callback"] else None
                )
                if delta is not None:
                    changes.append(delta)
                edges.append(
                    {
                        "category": category,
                        "condition": name,
                        "clean_segment": a,
                        "native_segment": b,
                        "retained_point_support": int(count),
                        "clean_callback": ca["callback"],
                        "native_callback": na["callback"],
                        "callback_timestamp_change_ms": delta,
                        "clean_exported": ca["sampled"],
                        "native_exported": na["sampled"],
                    }
                )
            summaries.append(
                {
                    "category": category,
                    "condition": name,
                    "model": condition["model"],
                    "rate": condition["rate"],
                    "seed": int(condition["seed"]),
                    "native_count_trace_validated": True,
                    "supported_callback_edges": len(changes),
                    "changed_callback_edges": sum(v != 0 for v in changes),
                    "callback_change_abs_median_ms": float(np.median(np.abs(changes)))
                    if changes
                    else None,
                    "callback_change_min_ms": min(changes) if changes else None,
                    "callback_change_max_ms": max(changes) if changes else None,
                    "inter_export_excess_over_nominal_period_ms": excess,
                }
            )
    for name, records in [
        ("native_temporal_correspondence.csv", edges),
        ("callback_anchor_comparison.csv", summaries),
    ]:
        with (OUT / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(
        json.dumps({"native_conditions_validated": len(summaries), "supported_edges": len(edges)})
    )


if __name__ == "__main__":
    main()
