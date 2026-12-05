"""Realized contiguous MSOP-loss runs under the frozen mask algorithm."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.development.pipeline import index_capture
from lidar_debias.final_benchmark.access import FinalScope

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"


def main():
    assert (OUT / "execution_complete.json").exists()
    assignments = json.loads((ROOT / "outputs/phase_005/partition.local.json").read_text())
    scope = FinalScope(ROOT, assignments)
    detailed = []
    for row in assignments:
        if row["role"] != "test":
            continue
        directory = scope.directory(row["take"])
        times, ordinals, _, _ = index_capture(directory / "raw.pcap")
        folder = OUT / "predictions" / row["take"]
        for mask in folder.glob("*.mask.local.json"):
            base = mask.name.removesuffix(".mask.local.json")
            if base == "clean":
                continue
            dropped = np.array(json.loads(mask.read_text()), dtype="u4")
            positions = np.searchsorted(ordinals, dropped)
            assert np.array_equal(ordinals[positions], dropped)
            splits = np.flatnonzero(np.diff(positions) > 1) + 1
            groups = np.split(positions, splits) if len(positions) else []
            lengths = np.array([len(g) for g in groups])
            durations = np.array(
                [max(0.0, times[ordinals[g[-1]]] - times[ordinals[g[0]]]) for g in groups]
            )
            mechanism, rate, seed = base.split("_")
            detailed.append(
                {
                    "take": row["take"],
                    "mechanism": mechanism,
                    "rate": int(rate[1:]) / 100,
                    "corruption_seed": int(seed[1:]),
                    "msop_packets": len(ordinals),
                    "dropped_msop": len(dropped),
                    "realized_loss": len(dropped) / len(ordinals),
                    "contiguous_runs": len(groups),
                    "mean_run_length_msop": float(lengths.mean()) if len(lengths) else 0.0,
                    "maximum_run_length_msop": int(lengths.max()) if len(lengths) else 0,
                    "maximum_run_receipt_span_ms": float(durations.max())
                    if len(durations)
                    else 0.0,
                }
            )
    assert len(detailed) == 960
    df = pd.DataFrame(detailed)
    df.to_csv(OUT / "mask_run_statistics.local.csv", index=False)
    summary = df.groupby(["mechanism", "rate", "corruption_seed"]).agg(
        takes=("take", "size"),
        mean_realized_loss=("realized_loss", "mean"),
        minimum_realized_loss=("realized_loss", "min"),
        maximum_realized_loss=("realized_loss", "max"),
        mean_contiguous_runs=("contiguous_runs", "mean"),
        mean_run_length_msop=("mean_run_length_msop", "mean"),
        mean_maximum_run_length_msop=("maximum_run_length_msop", "mean"),
        maximum_run_length_msop=("maximum_run_length_msop", "max"),
        mean_maximum_run_receipt_span_ms=("maximum_run_receipt_span_ms", "mean"),
    )
    summary.to_csv(ROOT / "reports/phase_009/REALIZED_PACKET_RUNS.csv")
    (OUT / "mask_run_audit.json").write_text(
        json.dumps(
            {
                "masks": 960,
                "guard": scope.audit(),
                "meaning": (
                    "Burst32 uses32-MSOP blocks; adjacent blocks can coalesce. "
                    "A final block can be shorter."
                ),
            },
            indent=2,
        )
    )
    print("Realized loss-run statistics completed for960 masks")


if __name__ == "__main__":
    with deny_network():
        main()
