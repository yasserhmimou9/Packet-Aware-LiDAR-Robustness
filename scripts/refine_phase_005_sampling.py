"""Preserve initial smoke evidence and verify common-seed clean tensor controls."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from run_phase_005 import fit_smoke

from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.development.access import TrainingScope
from lidar_debias.development.pipeline import (
    ObservationDataset,
    ReusableReplay,
    TrainNormalizer,
    clocked_exports,
    index_capture,
    stable_seed,
    timed_window,
)
from lidar_debias.packet_robustness.native import NativeReplay
from lidar_debias.protocol.design import CLASSES
from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_005"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    previous = OUT / "initial_arm_specific_sampling"
    previous.mkdir(exist_ok=False)
    for name in [
        "results.json",
        "gpu.json",
        "bounded_windows.local.pt",
        "normalizer.local.json",
        "window_index.local.json",
    ]:
        shutil.copy2(OUT / name, previous / name)
    frozen = read(OUT / "scope_lock.json")
    assert all(sha256_file(ROOT / p) == h for p, h in frozen["paths"].items())
    config = read(ROOT / "configs/phase_005.json")
    policy = dict(
        policy="Common sampling seed across A/B/C for each take,condition,anchor",
        reason=(
            "Strengthen exact zero-loss tensor equivalence and paired controls "
            "before recognition experiments"
        ),
        original_config_sha256=sha256_file(ROOT / "configs/phase_005.json"),
        previous_results_sha256=sha256_file(previous / "results.json"),
        no_selection_based_on_recognition_outcomes=True,
    )
    write(ROOT / "configs/phase_005_sampling_revision.json", policy)
    rows = read(OUT / "partition.local.json")
    selected = read(OUT / "selected_takes.local.json")
    scope = TrainingScope(
        ROOT, {r["take"]: r["role"] for r in rows}, [r["take"] for r in selected], True
    )
    windows = []
    labels = []
    clean_windows = []
    index = []
    audits = []
    seconds = 0.0
    rebuild_seconds = []
    controls = []
    begin = time.perf_counter()
    input_hashes = read(OUT / "selected_input_hashes.local.json")
    for take_index, row in enumerate(selected):
        directory = scope.directory(row["take"])
        assert all(
            sha256_file(directory / name) == h for name, h in input_hashes[row["take"]].items()
        )
        start = time.perf_counter()
        times, _, blocks, az = index_capture(directory / "raw.pcap")
        replay = NativeReplay(ROOT, directory, OUT / f"mask_{take_index}_clean.local.json")
        clean = list(replay)
        points = np.concatenate([r[1] for r in clean])
        owners = np.concatenate([r[2] for r in clean])
        reusable = ReusableReplay(points, owners, blocks, az, times)
        clean_events = clocked_exports([(r[1], r[2]) for r in clean], [r[0] for r in clean])
        origin = read(directory / "session.json")["startedAt"]
        rebuild_seconds.append(time.perf_counter() - start)
        lookup = {}
        for rate in config["conditions"]:
            dropped = np.array(read(OUT / f"mask_{take_index}_{rate}.local.json"), dtype="u4")
            anchors, retained, cuts = reusable.reconstruct(dropped)
            # All segment availability is derived from retained callbacks,not clean packets.
            metas = []
            segments = []
            clock = 0.0
            for i, meta in enumerate(anchors["segments"]):
                if meta["callback"]:
                    clock = max(clock, meta["timestamp"])
                if meta["callback"] and origin + 1000 <= clock <= origin + 4000:
                    segments.append(reusable.segment(anchors, retained, cuts, i))
                else:
                    segments.append((np.empty((0, 4), dtype="f4"), np.empty((0, 7), dtype="u4")))
                metas.append(meta)
            events = clocked_exports(segments, metas)
            for arm in ["A", "B", "C"]:
                for offset in config["anchor_offsets_ms"]:
                    features, audit, elapsed = timed_window(
                        events if arm == "C" else clean_events,
                        origin + offset,
                        arm,
                        dropped,
                        times,
                        stable_seed(config["point_seed"], take_index, rate, offset),
                    )
                    seconds += elapsed
                    lookup[rate, arm, offset] = features
                    if rate == 0 and arm == "C":
                        clean_windows.append(features)
                    windows.append(features)
                    labels.append(CLASSES.index(row["activity"]))
                    index.append(dict(take=row["take"], rate=rate, arm=arm, anchor_offset=offset))
                    audits.append(dict(activity=row["activity"], rate=rate, arm=arm, **audit))
            for offset in config["anchor_offsets_ms"]:
                assert np.array_equal(
                    lookup[rate, "A", offset]["point_valid"],
                    lookup[rate, "B", offset]["point_valid"],
                )
                if rate == 0:
                    for key in lookup[rate, "C", offset]:
                        assert all(
                            np.array_equal(
                                lookup[rate, arm, offset][key],
                                lookup[rate, "C", offset][key],
                                equal_nan=True,
                            )
                            for arm in ["A", "B"]
                        )
            controls.append(
                dict(
                    take_index=take_index,
                    rate=rate,
                    ab_exact_sampled_budget=True,
                    zero_loss_all_tensor_fields_exact=rate == 0,
                )
            )
        assert all(
            sha256_file(directory / name) == h for name, h in input_hashes[row["take"]].items()
        )
        print(
            json.dumps(dict(rebuilt_take_index=take_index, common_seed_controls=True)), flush=True
        )
        del clean, points, owners, reusable, clean_events, segments, events, lookup
    normalizer = TrainNormalizer().fit(clean_windows, ["train"] * len(clean_windows))
    dataset = ObservationDataset(windows, labels, normalizer)
    clean_dataset = ObservationDataset(clean_windows, [0] * len(clean_windows), normalizer)
    write(
        OUT / "normalizer.local.json",
        dict(
            mean=normalizer.mean.tolist(),
            std=normalizer.std.tolist(),
            fit_role="train",
            fit_condition="clean",
            fit_windows=len(clean_windows),
        ),
    )
    write(OUT / "window_index.local.json", index)
    torch.save(dict(windows=windows, labels=labels), OUT / "bounded_windows.local.pt")
    gpu = fit_smoke(dataset, config, clean_dataset)
    write(OUT / "gpu.json", gpu)
    result = read(previous / "results.json")
    result["initial_execution_wall_seconds"] = result["all_seconds"]
    result["all_seconds"] += time.perf_counter() - begin
    result["window_descriptor_seconds"] = seconds
    result["audits"] = audits
    result["sampling_revision"] = policy
    result["clean_tensor_controls"] = controls
    result["additional_clean_reference_rebuild_runs"] = 12
    result["additional_clean_reference_rebuild_seconds"] = rebuild_seconds
    write(OUT / "results.json", result)


if __name__ == "__main__":
    with deny_network():
        main()
