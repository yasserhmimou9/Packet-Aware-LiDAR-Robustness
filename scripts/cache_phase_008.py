"""Validate 103 clean recordings,representative losses,and cache all causal anchors."""

import json
import time
from pathlib import Path

import numpy as np
import yaml

from lidar_debias.calibration.access import CalibrationScope as DevelopmentScope
from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.development.pipeline import (
    ReusableReplay,
    clocked_exports,
    index_capture,
    stable_seed,
    timed_window,
)
from lidar_debias.packet_robustness.masks import packet_mask, provenance_keys
from lidar_debias.packet_robustness.native import NativeReplay
from lidar_debias.protocol.design import CLASSES, validate_partition
from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_008"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase_008.yaml").read_text())
    assignments = read(ROOT / cfg["partition_source"])
    historical_lock = read(ROOT / "outputs/phase_005/scope_lock.json")
    source_hash = historical_lock["paths"]["outputs/phase_005/partition.local.json"]
    assert sha256_file(ROOT / cfg["partition_source"]) == source_hash
    pilot = {
        r["row"]["take"]
        for r in read(ROOT / "outputs/phase_003a_r1/selected_take_manifest.json")["selected"]
    }
    validate_partition(assignments, pilot, True)
    scope = DevelopmentScope(ROOT, assignments)
    scope.audit()
    allowed = sorted(
        [r for r in assignments if r["role"] in {"calibration"}],
        key=lambda r: (r["role"], r["take"]),
    )
    representatives = {
        min(r["take"] for r in allowed if r["role"] == role and r["activity"] == activity)
        for role in ["calibration"]
        for activity in CLASSES
    }
    gate = dict(
        config_sha256=sha256_file(ROOT / "configs/phase_008.yaml"),
        partition_sha256=source_hash,
        code_sha256={
            p.relative_to(ROOT).as_posix(): sha256_file(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "src/lidar_debias/training/access.py",
                ROOT / "src/lidar_debias/development/pipeline.py",
                ROOT / "scripts/native_loss_replay.cjs",
            ]
        },
        positive_representative_takes=sorted(representatives),
        roles=scope.audit(),
    )
    gatepath = OUT / "cache_gate.local.json"
    if gatepath.exists():
        assert read(gatepath) == gate
    else:
        write(gatepath, gate)
    for take_index, row in enumerate(allowed):
        folder = OUT / "cache" / row["take"]
        meta_path = folder / "index.local.json"
        if meta_path.exists():
            print(json.dumps(dict(resumed_take_index=take_index)), flush=True)
            continue
        directory = scope.directory(row["take"])
        folder.mkdir(exist_ok=True)
        t0 = time.perf_counter()
        inputs = {
            name: sha256_file(directory / name)
            for name in ["raw.pcap", "calibration.json", "session.json"]
        }
        session = read(directory / "session.json")
        origin = session["startedAt"]
        end = session["endedAt"]
        assert isinstance(end, (int, float)) and end >= origin
        anchors_grid = np.arange(
            origin + cfg["initial_prefix_ms"], end + 1, cfg["decision_stride_ms"]
        )
        empty = folder / "mask_clean.local.json"
        write(empty, [])
        times, ordinals, blocks, az = index_capture(directory / "raw.pcap")
        native = NativeReplay(ROOT, directory, empty)
        clean = list(native)
        points = np.concatenate([r[1] for r in clean])
        owners = np.concatenate([r[2] for r in clean])
        keys = provenance_keys(owners)
        assert (
            np.all(keys[1:] > keys[:-1]) and np.all(owners[:, 1] < 12) and np.all(owners[:, 2] < 32)
        )
        assert np.all(np.isin(owners[:, 0], ordinals)) and np.all(owners[:, 6] >= 1)
        reusable = ReusableReplay(points, owners, blocks, az, times)
        clean_events = clocked_exports([(r[1], r[2]) for r in clean], [r[0] for r in clean])
        windows = []
        window_rows = []
        audits = []
        checks = []
        diagnostics = []
        descriptor_seconds = 0.0
        condition_offsets = {}
        for rate in cfg["rates"]:
            seed = stable_seed(
                cfg["mask_seed_calibration"],
                row["take"],
            )
            dropped = packet_mask(ordinals, rate, seed, "independent")
            mask_path = folder / f"mask_{rate}.local.json"
            write(mask_path, dropped.tolist())
            segments_meta, retained, cuts = reusable.reconstruct(dropped)
            segments = [
                reusable.segment(segments_meta, retained, cuts, i)
                for i in range(len(segments_meta["segments"]))
            ]
            reference = (
                clean
                if rate == 0
                else NativeReplay(ROOT, directory, mask_path)
                if row["take"] in representatives
                else None
            )
            checked_points = 0
            if reference is not None:
                direct_count = 0
                for i, (meta, p, o) in enumerate(reference):
                    direct_count += 1
                    pred, owner = segments[i]
                    expected = segments_meta["segments"][i]
                    assert pred.tobytes() == p.tobytes() and owner.tobytes() == o.tobytes()
                    assert (
                        meta["callback"] == expected["callback"]
                        and meta["tail"] == expected["tail"]
                    )
                    if meta["callback"]:
                        assert meta["timestamp"] == expected["timestamp"]
                    checked_points += len(p)
                assert direct_count == len(segments)
                if rate:
                    assert (
                        reference.summary["difop"] == native.summary["difop"]
                        and reference.summary["invalidCalibration"] == 0
                    )
            events = clocked_exports(segments, segments_meta["segments"])
            arm_windows = {}
            for arm in ["A", "B", "C"]:
                current = []
                for anchor_index, anchor in enumerate(anchors_grid):
                    features, audit, elapsed = timed_window(
                        events if arm == "C" else clean_events,
                        float(anchor),
                        arm,
                        dropped,
                        times,
                        stable_seed(
                            cfg["sampling_seed"], row["role"], row["take"], rate, anchor_index
                        ),
                    )
                    descriptor_seconds += elapsed
                    current.append(features)
                    assert audit["ab_equal"]
                arm_windows[arm] = current
            for anchor_index in range(len(anchors_grid)):
                assert np.array_equal(
                    arm_windows["A"][anchor_index]["point_valid"],
                    arm_windows["B"][anchor_index]["point_valid"],
                )
                if rate == 0:
                    assert all(
                        np.array_equal(
                            arm_windows[a][anchor_index][key],
                            arm_windows["C"][anchor_index][key],
                            equal_nan=True,
                        )
                        for a in ["A", "B"]
                        for key in arm_windows["C"][anchor_index]
                    )
            for arm in ["C"] if rate == 0 else ["A", "B", "C"]:
                condition = "clean" if rate == 0 else f"{arm}{round(rate * 100)}"
                condition_offsets[condition] = len(windows)
                for anchor_index, (anchor, features) in enumerate(
                    zip(anchors_grid, arm_windows[arm], strict=True)
                ):
                    windows.append(features)
                    present = features["observation_mask"]
                    valid = features["point_valid"]
                    slots = int(
                        np.count_nonzero(present | np.any(features["temporal"] != 0, axis=1))
                    )
                    counts = []
                    positions = []
                    for event in events if arm == "C" else clean_events:
                        if not anchor - 2000 <= event["delivery"] <= anchor:
                            continue
                        owner = event["owner"]
                        eligible = (times[owner[:, 0]] >= anchor - 2000) & (
                            times[owner[:, 0]] <= anchor
                        )
                        if arm in {"A", "B"}:
                            eligible &= ~np.isin(owner[:, 0], dropped)
                        counts.append(int(eligible.sum()))
                        if rate == 0 and eligible.any():
                            positions.append(np.median(event["points"][eligible, :3], axis=0))
                    counts = np.array(counts, dtype=float)
                    position = np.mean(positions, axis=0).tolist() if positions else [0.0, 0.0, 0.0]
                    diagnostics.append(
                        [
                            float(np.mean(counts)) if len(counts) else 0.0,
                            float(np.std(counts)) if len(counts) else 0.0,
                            float(np.min(counts)) if len(counts) else 0.0,
                            float(np.max(counts)) if len(counts) else 0.0,
                            float(present.sum()),
                            float(features["temporal"][:, 3].max()),
                            *position,
                        ]
                    )
                    window_rows.append(
                        dict(
                            anchor=anchor_index,
                            condition=condition,
                            label=CLASSES.index(row["activity"]),
                        )
                    )
                    audits.append(
                        dict(
                            anchor_index=anchor_index,
                            condition=condition,
                            unavailable=not bool(present.any()),
                            sampled_points=int(valid.sum()),
                            sparse_observations=int(
                                ((valid.sum(1) > 0) & (valid.sum(1) < 1024)).sum()
                            ),
                            slots=slots,
                            truncated=max(
                                0,
                                len(
                                    [
                                        e
                                        for e in (events if arm == "C" else clean_events)
                                        if anchor - 2000 <= e["delivery"] <= anchor
                                    ]
                                )
                                - 32,
                            ),
                        )
                    )
            checks.append(
                dict(
                    rate=rate,
                    mask_sha256=sha256_file(mask_path),
                    msop_packets=len(ordinals),
                    dropped_packets=len(dropped),
                    realized_fraction=len(dropped) / len(ordinals),
                    reference_compared=reference is not None,
                    compared_points=checked_points,
                    segments=len(segments),
                    callback_count=segments_meta["callbacks"],
                    exports=segments_meta["exports"],
                    exact=reference is not None,
                    ab_budgets=True,
                    bc_mask_identical=True,
                    difop_retained=native.summary["difop"],
                    zero_loss_tensor_equality=rate == 0,
                )
            )
            del segments, arm_windows, reference, events
        max_slots = max((a["slots"] for a in audits), default=1)
        for key in ["points", "point_valid", "observation_mask", "spatial", "temporal"]:
            array = np.stack([w[key][:max_slots] for w in windows])
            np.save(folder / f"{key}.npy", array, allow_pickle=False)
            assert np.array_equal(
                np.load(folder / f"{key}.npy", mmap_mode="r"), array, equal_nan=True
            )
        np.save(folder / "diagnostics.npy", np.array(diagnostics, dtype="f4"), allow_pickle=False)
        assert inputs == {name: sha256_file(directory / name) for name in inputs}
        hashes = {p.name: sha256_file(p) for p in folder.glob("*.npy")}
        meta = dict(
            take_index=take_index,
            take=row["take"],
            role=row["role"],
            activity=row["activity"],
            label=CLASSES.index(row["activity"]),
            origin=origin,
            end=end,
            anchor_offsets_ms=(anchors_grid - origin).tolist(),
            anchors=len(anchors_grid),
            windows=window_rows,
            conditions=condition_offsets,
            max_slots=max_slots,
            inputs_sha256=inputs,
            cache_sha256=hashes,
            checks=checks,
            audits=audits,
            descriptor_seconds=descriptor_seconds,
            wall_seconds=time.perf_counter() - t0,
            original_inputs_unchanged=True,
        )
        write(meta_path, meta)
        write(
            OUT / "cache_progress.json",
            dict(
                completed=take_index + 1,
                total=len(allowed),
                last_role=row["role"],
                last_seconds=meta["wall_seconds"],
                last_anchors=len(anchors_grid),
            ),
        )
        print(
            json.dumps(
                dict(
                    take_index=take_index,
                    role=row["role"],
                    anchors=len(anchors_grid),
                    seconds=meta["wall_seconds"],
                    reference_positive=row["take"] in representatives,
                )
            ),
            flush=True,
        )
        del clean, points, owners, reusable, windows, clean_events
    write(
        OUT / "cache_complete.json",
        dict(
            takes=len(allowed),
            audit=scope.audit(),
            config_sha256=sha256_file(ROOT / "configs/phase_008.yaml"),
        ),
    )


if __name__ == "__main__":
    with deny_network():
        main()
