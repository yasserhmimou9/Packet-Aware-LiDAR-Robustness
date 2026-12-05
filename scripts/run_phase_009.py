"""Incremental locked replay and inference; raw corruption geometry is ephemeral."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"

import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.development.pipeline import (
    ReusableReplay,
    clocked_exports,
    index_capture,
    stable_seed,
    timed_window,
)
from lidar_debias.final_benchmark.access import FinalScope
from lidar_debias.final_benchmark.inference_r1 import FrozenInference
from lidar_debias.packet_robustness.masks import packet_mask, provenance_keys
from lidar_debias.packet_robustness.native import NativeReplay
from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase_009.yaml").read_text())
    gate = read(OUT / "execution_manifest.json")
    assert (
        gate["pre_access_checks_passed"]
        and sha256_file(ROOT / "configs/phase_009.yaml") == gate["config_sha256"]
    )
    lock = read(ROOT / "reports/phase_008/FINAL_BENCHMARK_LOCK.json")
    assert all(sha256_file(ROOT / p) == h for p, h in lock["components"].items())
    for model in read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")["models"]:
        assert all(sha256_file(ROOT / p) == h for p, h in model["paths"].items())
    paths = [Path(__file__), *list((ROOT / "src/lidar_debias/final_benchmark").glob("*.py"))]
    source = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths}
    source_lock = OUT / "execution_source_lock.json"
    if source_lock.exists():
        assert read(source_lock) == source
    else:
        write(source_lock, source)
    assignments = read(ROOT / "outputs/phase_005/partition.local.json")
    scope = FinalScope(ROOT, assignments)
    takes = sorted([r for r in assignments if r["role"] == "test"], key=lambda r: r["take"])
    representatives = {
        min(r["take"] for r in takes if r["activity"] == c)
        for c in ["standing", "walking", "sitting", "lying"]
    }
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    inference = FrozenInference(ROOT)
    synthetic = []
    for present in [True, False]:
        f = {
            "points": np.zeros((32, 1024, 4), dtype="f4"),
            "point_valid": np.zeros((32, 1024), dtype=bool),
            "observation_mask": np.zeros(32, dtype=bool),
            "spatial": np.zeros((32, 8), dtype="f4"),
            "temporal": np.zeros((32, 6), dtype="f4"),
        }
        if present:
            f["point_valid"][0, :8] = True
            f["observation_mask"][0] = True
            f["points"][0, :8] = np.random.default_rng(900).normal(size=(8, 4))
        synthetic.append(f)
    validated, available = inference.predict(synthetic, verify=True)
    assert np.array_equal(available, [True, False])
    assert np.all(validated[:, 1] == np.log(0.25))
    write(
        OUT / "pre_access_numerical_validation.json",
        {
            "shared_backbone_exact_logits": True,
            "all25_empty_uniform": True,
            "synthetic_only": True,
            "test_not_opened_yet": True,
        },
    )
    totals = []
    for take_index, row in enumerate(takes):
        folder = OUT / "predictions" / row["take"]
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "complete.json").exists():
            totals.append(read(folder / "complete.json"))
            continue
        directory = scope.directory(row["take"])
        began = time.perf_counter()
        inputs = {
            name: sha256_file(directory / name)
            for name in ["raw.pcap", "calibration.json", "session.json"]
        }
        session = read(directory / "session.json")
        anchors = np.arange(session["startedAt"] + 3000, session["endedAt"] + 1, 1000)
        times, ordinals, blocks, azimuth = index_capture(directory / "raw.pcap")
        maskpath = folder / "clean.mask.local.json"
        write(maskpath, [])
        direct = NativeReplay(ROOT, directory, maskpath)
        original = list(direct)
        points = np.concatenate([r[1] for r in original])
        owners = np.concatenate([r[2] for r in original])
        keys = provenance_keys(owners)
        assert (
            np.all(keys[1:] > keys[:-1]) and np.all(owners[:, 1] < 12) and np.all(owners[:, 2] < 32)
        )
        replay = ReusableReplay(points, owners, blocks, azimuth, times)
        clean_events = clocked_exports([(r[1], r[2]) for r in original], [r[0] for r in original])
        conditions = [("clean", 0.0, 0)] + [
            (mechanism, rate, seed)
            for mechanism in cfg["conditions"]["mechanisms"]
            for rate in cfg["conditions"]["rates"]
            for seed in cfg["conditions"]["seed_domains"]
        ]
        masks_done = 0
        for mechanism, rate, seed in conditions:
            base = "clean" if mechanism == "clean" else f"{mechanism}_r{round(rate * 100)}_s{seed}"
            arms = ["C"] if mechanism == "clean" else ["A", "B", "C"]
            if all(
                (folder / f"{base}_{arm}.npz").exists() and (folder / f"{base}_{arm}.json").exists()
                for arm in arms
            ):
                masks_done += bool(rate)
                continue
            t0 = time.perf_counter()
            dropped = (
                np.empty(0, dtype="u4")
                if not rate
                else packet_mask(ordinals, rate, stable_seed(seed, row["take"]), mechanism, 32)
            )
            maskpath = folder / f"{base}.mask.local.json"
            write(maskpath, dropped.tolist())
            meta, retained, cuts = replay.reconstruct(dropped)
            segments = [
                replay.segment(meta, retained, cuts, i) for i in range(len(meta["segments"]))
            ]
            reference = (
                original
                if not rate
                else NativeReplay(ROOT, directory, maskpath)
                if row["take"] in representatives and seed == 8090101
                else None
            )
            checked_points = 0
            if reference is not None:
                count = 0
                for i, (m, p, o) in enumerate(reference):
                    count += 1
                    assert (
                        p.tobytes() == segments[i][0].tobytes()
                        and o.tobytes() == segments[i][1].tobytes()
                    )
                    expected = meta["segments"][i]
                    assert m["callback"] == expected["callback"] and m["tail"] == expected["tail"]
                    if m["callback"]:
                        assert m["timestamp"] == expected["timestamp"]
                    checked_points += len(p)
                assert count == len(segments)
                if rate:
                    assert (
                        reference.summary["difop"] == direct.summary["difop"]
                        and reference.summary["invalidCalibration"] == 0
                    )
            events = clocked_exports(segments, meta["segments"])
            replay_seconds = time.perf_counter() - t0
            for arm in arms:
                key = f"{base}_{arm}"
                if (folder / f"{key}.npz").exists() and (folder / f"{key}.json").exists():
                    continue
                windows, audits = [], []
                preprocess = 0.0
                full_retention = []
                for anchor_index, anchor in enumerate(anchors):
                    sampling = (
                        stable_seed(6060301, "test", row["take"], 0.0, anchor_index)
                        if not rate
                        else stable_seed(6060301, seed, "test", row["take"], rate, anchor_index)
                    )
                    features, audit, elapsed = timed_window(
                        events if arm == "C" else clean_events,
                        float(anchor),
                        arm,
                        dropped,
                        times,
                        sampling,
                    )
                    assert audit["ab_equal"]
                    assert audit["truncated"] == 0, (
                        "Temporal slot limit exceeded; stop rather than silently truncate"
                    )
                    windows.append(features)
                    audits.append(audit)
                    preprocess += elapsed
                    counts = []
                    for event in events if arm == "C" else clean_events:
                        if anchor - 2000 <= event["delivery"] <= anchor:
                            owner = event["owner"]
                            eligible = (times[owner[:, 0]] >= anchor - 2000) & (
                                times[owner[:, 0]] <= anchor
                            )
                            if arm in {"A", "B"}:
                                eligible &= ~np.isin(owner[:, 0], dropped)
                            counts.append(int(eligible.sum()))
                    full_retention.append(sum(counts))
                t0 = time.perf_counter()
                logits, available = inference.predict(windows, verify=(not rate))
                infer_seconds = time.perf_counter() - t0
                temp = folder / f"{key}.tmp.npz"
                np.savez(
                    temp,
                    logits=logits,
                    available=available,
                    labels=np.full(
                        len(anchors),
                        ["standing", "walking", "sitting", "lying"].index(row["activity"]),
                    ),
                    anchor_offsets_ms=anchors - session["startedAt"],
                )
                temp.replace(folder / f"{key}.npz")
                write(
                    folder / f"{key}.json",
                    {
                        "mechanism": mechanism,
                        "rate": rate,
                        "corruption_seed": seed,
                        "arm": "clean" if not rate else arm,
                        "anchors": len(anchors),
                        "packet_count": len(ordinals),
                        "dropped_packets": len(dropped),
                        "mask_sha256": sha256_file(maskpath),
                        "retained_points": len(retained),
                        "original_points": len(points),
                        "reference_checked": reference is not None,
                        "reference_points": checked_points,
                        "difop_retained": direct.summary["difop"],
                        "segments": len(segments),
                        "callbacks": meta["callbacks"],
                        "exports": meta["exports"],
                        "full_window_point_budgets": full_retention,
                        "audits": audits,
                        "ab_equal": True,
                        "bc_same_mask": True,
                        "replay_seconds": replay_seconds,
                        "preprocessing_seconds": preprocess,
                        "inference_seconds": infer_seconds,
                        "gpu_allocated_peak": torch.cuda.max_memory_allocated(),
                        "gpu_reserved_peak": torch.cuda.max_memory_reserved(),
                        "prediction_sha256": sha256_file(folder / f"{key}.npz"),
                    },
                )
                del windows
            if rate:
                a, b = read(folder / f"{base}_A.json"), read(folder / f"{base}_B.json")
                assert a["full_window_point_budgets"] == b["full_window_point_budgets"]
                assert (
                    a["mask_sha256"]
                    == b["mask_sha256"]
                    == read(folder / f"{base}_C.json")["mask_sha256"]
                )
                masks_done += 1
            print(
                json.dumps(
                    {
                        "take_index": take_index,
                        "mask_conditions_completed": masks_done,
                        "total_masks_per_take": 30,
                        "condition": base,
                    }
                ),
                flush=True,
            )
        assert inputs == {name: sha256_file(directory / name) for name in inputs}
        count = len(list(folder.glob("*.npz")))
        assert count == 91
        complete = {
            "take_index": take_index,
            "cases": count,
            "anchors": len(anchors),
            "inputs_sha256": inputs,
            "raw_unchanged": True,
            "seconds": time.perf_counter() - began,
        }
        write(folder / "complete.json", complete)
        totals.append(complete)
        write(
            OUT / "progress.json",
            {
                "completed_takes": len(totals),
                "total_takes": 32,
                "cases": sum(r["cases"] for r in totals),
                "audit": scope.audit(),
            },
        )
        del original, points, owners, replay, clean_events, segments, events
    write(
        OUT / "execution_complete.json",
        {
            "takes": len(totals),
            "cases": sum(r["cases"] for r in totals),
            "model_instances": 25,
            "evaluations": 25 * sum(r["cases"] for r in totals),
            "audit": scope.audit(),
        },
    )


if __name__ == "__main__":
    with deny_network():
        main()
