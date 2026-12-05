"""Independent block-count reconstruction of budgets,merging and causal availability."""

import argparse
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from finalize_phase_003a import process_resources

from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.development.pipeline import ReusableReplay, index_capture, stable_seed
from lidar_debias.final_benchmark.access import FinalScope
from lidar_debias.packet_robustness.masks import membership_relations
from lidar_debias.packet_robustness.native import NativeReplay
from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"


def read(path):
    return json.loads(path.read_text())


def events(mapping, segments, counts, block_times, keep):
    result = []
    clock, last = 0.0, 0.0
    for segment in segments:
        if not segment["callback"]:
            continue
        stamp = segment["timestamp"]
        clock = max(clock, stamp)
        if stamp - last < 195:
            continue
        last = stamp
        chosen = (mapping == segment["segment"]) & keep & (counts > 0)
        ts = block_times[chosen]
        ns = counts[chosen]
        order = np.argsort(ts, kind="stable")
        result.append((clock, ts[order], np.r_[0, np.cumsum(ns[order])]))
    return result


def window_summary(events, anchors):
    budgets, observations, clipped, gaps = [], [], [], []
    for anchor in anchors:
        total, available, before = 0, 0, 0
        delivered = []
        for delivery, ts, prefix in events:
            if anchor - 2000 <= delivery <= anchor:
                count = int(
                    prefix[np.searchsorted(ts, anchor, side="right")]
                    - prefix[np.searchsorted(ts, anchor - 2000)]
                )
                total += count
                available += bool(count)
                before += int(prefix[-1])
                delivered.append(delivery)
        budgets.append(total)
        observations.append(available)
        clipped.append(before - total)
        gaps.append(float(np.diff(np.r_[anchor - 2000, sorted(delivered), anchor]).max()))
    return {
        "budgets": budgets,
        "available_observations": observations,
        "causally_clipped_points": clipped,
        "maximum_export_gap_ms": gaps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if not args.partial:
        assert (OUT / "execution_complete.json").exists()
    rows = read(ROOT / "outputs/phase_005/partition.local.json")
    scope = FinalScope(ROOT, rows)
    for row in sorted([r for r in rows if r["role"] == "test"], key=lambda r: r["take"]):
        folder = OUT / "predictions" / row["take"]
        if not (folder / "complete.json").exists():
            continue
        output = folder / "independent_audit.local.json"
        if output.exists():
            if read(output).get("seeded_masks_reproduced"):
                continue
            previous = folder / "independent_audit.pre_seed_validation.local.json"
            if not previous.exists():
                shutil.copyfile(output, previous)
        started = time.perf_counter()
        directory = scope.directory(row["take"])
        times, ordinals, blocks, az = index_capture(directory / "raw.pcap")
        reference = NativeReplay(ROOT, directory, folder / "clean.mask.local.json")
        original = list(reference)
        points = np.concatenate([r[1] for r in original])
        owners = np.concatenate([r[2] for r in original])
        replay = ReusableReplay(points, owners, blocks, az, times)
        clean_map = np.zeros(len(blocks), dtype="i4")
        np.maximum.at(clean_map, replay.point_blocks, owners[:, 5])
        clean_meta, _, _ = replay.reconstruct([])
        session = read(directory / "session.json")
        anchors = np.arange(session["startedAt"] + 3000, session["endedAt"] + 1, 1000)
        results = {}
        for maskpath in sorted(folder.glob("*.mask.local.json")):
            base = maskpath.name.removesuffix(".mask.local.json")
            dropped = np.array(read(maskpath), dtype="u4")
            assert np.all(np.isin(dropped, ordinals)), "Only MSOP packets may be dropped"
            if base != "clean":
                mechanism, rate_text, seed_text = base.split("_")
                rate = int(rate_text[1:]) / 100
                rng = np.random.default_rng(stable_seed(int(seed_text[1:]), row["take"]))
                if mechanism == "independent":
                    expected = ordinals[rng.random(len(ordinals)) < rate]
                else:
                    groups = [ordinals[i : i + 32] for i in range(0, len(ordinals), 32)]
                    selected = []
                    count = 0
                    for group_index in rng.permutation(len(groups)):
                        group = groups[group_index]
                        if abs(count + len(group) - rate * len(ordinals)) <= abs(
                            count - rate * len(ordinals)
                        ):
                            selected.append(group)
                            count += len(group)
                        if count >= rate * len(ordinals):
                            break
                    expected = (
                        np.sort(np.concatenate(selected)) if selected else np.empty(0, dtype="u4")
                    )
                assert np.array_equal(expected, dropped), "Independent seeded-mask reproduction"
            meta, _, _ = replay.reconstruct(dropped)
            mapping = np.zeros(len(blocks), dtype="i4")
            mapping[meta["kept"]] = meta["block_segment"]
            supported = meta["kept"] & (replay.counts > 0)
            relation = membership_relations(clean_map[supported], mapping[supported])
            native_events = events(
                mapping, meta["segments"], replay.counts, times[blocks // 12], meta["kept"]
            )
            fixed_events = events(
                clean_map,
                clean_meta["segments"],
                replay.counts,
                times[blocks // 12],
                ~np.isin(blocks // 12, dropped),
            )
            native = window_summary(native_events, anchors)
            fixed = window_summary(fixed_events, anchors)
            for arm, summary in (
                [("C", native)] if base == "clean" else [("A", fixed), ("B", fixed), ("C", native)]
            ):
                recorded = read(folder / f"{base}_{arm}.json")
                assert recorded["mask_sha256"] == sha256_file(maskpath)
                assert recorded["full_window_point_budgets"] == summary["budgets"]
                actual = np.load(folder / f"{base}_{arm}.npz")["available"]
                assert np.array_equal(actual, np.array(summary["available_observations"]) > 0)
            results[base] = {
                "relation": relation,
                "fixed": fixed,
                "native": native,
                "packet_count": len(ordinals),
                "dropped_packets": len(dropped),
                "positive": base != "clean",
                "same_mask_verified": True,
                "ab_budget_verified": True,
            }
        assert len(results) == 31
        output.write_text(
            json.dumps(
                {
                    "results": results,
                    "seconds": time.perf_counter() - started,
                    "passed": True,
                    "seeded_masks_reproduced": True,
                    "audit_process_resources": process_resources(SimpleNamespace(_handle=-1)),
                },
                indent=2,
            )
        )
        print("Independent budget/scan/timing audit completed one test take", flush=True)
    completed = len(list((OUT / "predictions").glob("*/independent_audit.local.json")))
    if completed != 32:
        assert args.partial
        print("Partial independent audits completed:", completed, flush=True)
        return
    (OUT / "independent_pipeline_audit.json").write_text(
        json.dumps(
            {
                "takes": 32,
                "masks": 960,
                "all_budgets_and_availability_verified": True,
                "audit": scope.audit(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    with deny_network():
        main()
