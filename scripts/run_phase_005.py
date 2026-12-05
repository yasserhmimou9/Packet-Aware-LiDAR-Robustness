"""Bounded paired replay validation and development-only smoke execution."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.development.access import TrainingScope
from lidar_debias.development.models import SmokeModel, parameters
from lidar_debias.development.pipeline import (
    ObservationDataset,
    ReusableReplay,
    TrainNormalizer,
    clocked_exports,
    index_capture,
    stable_seed,
    timed_window,
)
from lidar_debias.packet_robustness.masks import packet_mask
from lidar_debias.packet_robustness.native import NativeReplay
from lidar_debias.protocol.design import CLASSES
from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_005"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest_state(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit_smoke(dataset, config, clean_dataset):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: actual GPU feasibility cannot be established")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    records = []
    for family in ["pool", "gru", "grud", "trust"]:
        repetitions = []
        for _repeat in range(2):
            torch.manual_seed(config["seed"])
            torch.cuda.manual_seed_all(config["seed"])
            model = SmokeModel(family).to(device)
            # Embedding imputation mean fitted only on clean selected training windows.
            if family == "grud":
                embeddings = []
                with torch.no_grad():
                    for features, _ in DataLoader(clean_dataset, batch_size=2, shuffle=False):
                        if len(embeddings) >= 12:
                            break
                        features = {k: v.to(device) for k, v in features.items()}
                        e = model.encoder(features["points"], features["point_valid"])
                        embeddings.append(e[features["observation_mask"]].float())
                    model.embedding_mean.copy_(torch.cat(embeddings).mean(0))
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            loader = iter(
                DataLoader(
                    dataset,
                    batch_size=config["batch_size"],
                    shuffle=True,
                    generator=torch.Generator().manual_seed(config["seed"]),
                    num_workers=0,
                )
            )
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            losses = []
            durations = []
            finite = True
            norms = []
            for step in range(config["warmup_steps"] + config["measured_steps"]):
                features, target = next(loader)
                features = {k: v.to(device) for k, v in features.items()}
                target = target.to(device)
                torch.cuda.synchronize()
                start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda", dtype=dtype, enabled=dtype != torch.float32
                ):
                    logits = model(features)
                    loss = torch.nn.functional.cross_entropy(logits, target)
                loss.backward()
                finite &= bool(torch.isfinite(loss)) and logits.shape == (len(target), 4)
                finite &= all(
                    bool(torch.isfinite(p.grad).all())
                    for p in model.parameters()
                    if p.grad is not None
                )
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                norms.append(float(norm))
                optimizer.step()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                losses.append(float(loss.detach()))
                if step >= config["warmup_steps"]:
                    durations.append(elapsed)
            assert finite and all(np.isfinite(norms))
            repetitions.append(
                dict(
                    losses=losses,
                    state_sha256=digest_state(model),
                    finite=finite,
                    gradient_norms=norms,
                    measured_step_seconds=durations,
                    windows_per_second=config["batch_size"] * len(durations) / sum(durations),
                    max_allocated_bytes=torch.cuda.max_memory_allocated(),
                    max_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
            )
            del model, optimizer
            torch.cuda.empty_cache()
        deterministic = (
            repetitions[0]["losses"] == repetitions[1]["losses"]
            and repetitions[0]["state_sha256"] == repetitions[1]["state_sha256"]
        )
        assert deterministic
        records.append(
            dict(
                family=family,
                parameters=parameters(SmokeModel(family)),
                deterministic=deterministic,
                repetitions=repetitions,
            )
        )
        print(
            json.dumps(
                {
                    "model": family,
                    "deterministic": deterministic,
                    "throughput": repetitions[0]["windows_per_second"],
                }
            ),
            flush=True,
        )
    return dict(
        device=torch.cuda.get_device_name(),
        total_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        precision=str(dtype),
        batch_size=config["batch_size"],
        models=records,
    )


def main():
    if (OUT / "execution_started.json").exists():
        raise RuntimeError("Execution already started; preserve evidence and use explicit resume")
    lock = read(OUT / "scope_lock.json")
    for path, expected in lock["paths"].items():
        assert sha256_file(ROOT / path) == expected
    assert lock["governance_confirmed"] and lock["partition_valid"]
    config = read(ROOT / "configs/phase_005.json")
    rows = read(OUT / "partition.local.json")
    selected = read(OUT / "selected_takes.local.json")
    scope = TrainingScope(
        ROOT, {r["take"]: r["role"] for r in rows}, [r["take"] for r in selected], True
    )
    # Deny every unselected path without reading any observations.
    denied = 0
    for row in rows:
        if row["take"] not in scope.selected:
            try:
                scope.directory(row["take"])
            except PermissionError:
                denied += 1
            else:
                raise AssertionError("Scope leakage")
    assert denied == 189
    write(
        OUT / "execution_started.json",
        dict(time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), denied=denied),
    )
    windows = []
    labels = []
    clean_windows = []
    private_index = []
    replay_rows = []
    audits = []
    input_hashes = {}
    descriptor_seconds = 0.0
    start_all = time.perf_counter()
    for take_index, row in enumerate(selected):
        directory = scope.directory(row["take"])
        before = {
            p.name: sha256_file(p)
            for p in [
                directory / "raw.pcap",
                directory / "calibration.json",
                directory / "session.json",
            ]
        }
        input_hashes[row["take"]] = before
        t = time.perf_counter()
        times, ordinals, blocks, az = index_capture(directory / "raw.pcap")
        index_seconds = time.perf_counter() - t
        empty = OUT / f"mask_{take_index}_clean.local.json"
        write(empty, [])
        t = time.perf_counter()
        native = NativeReplay(ROOT, directory, empty)
        clean = list(native)
        clean_seconds = time.perf_counter() - t
        points = np.concatenate([v[1] for v in clean])
        owners = np.concatenate([v[2] for v in clean])
        reusable = ReusableReplay(points, owners, blocks, az, times)
        session = read(directory / "session.json")
        origin = session["startedAt"]
        clean_events = clocked_exports([(v[1], v[2]) for v in clean], [v[0] for v in clean])
        for rate in config["conditions"]:
            dropped = packet_mask(ordinals, rate, config["mask_seed"] + take_index, "independent")
            mask_path = OUT / f"mask_{take_index}_{rate}.local.json"
            write(mask_path, dropped.tolist())
            t = time.perf_counter()
            anchors, retained, cuts = reusable.reconstruct(dropped)
            reuse_seconds = time.perf_counter() - t
            metas = []
            segments = []
            compared_points = 0
            preclip_budget = True
            direct = clean if rate == 0 else NativeReplay(ROOT, directory, mask_path)
            t = time.perf_counter()
            direct_count = 0
            for i, (meta, direct_points, direct_owner) in enumerate(direct):
                direct_count += 1
                predicted, owner = reusable.segment(anchors, retained, cuts, i)
                expected = anchors["segments"][i]
                assert predicted.tobytes() == direct_points.tobytes(), (
                    row["take"],
                    rate,
                    i,
                    "XYZI",
                )
                assert owner.tobytes() == direct_owner.tobytes(), (
                    row["take"],
                    rate,
                    i,
                    "provenance",
                )
                assert meta["callback"] == expected["callback"] and meta["tail"] == expected["tail"]
                if meta["callback"]:
                    assert meta["timestamp"] == expected["timestamp"]
                compared_points += len(predicted)
                metas.append(meta)
                # Keep only clouds capable of entering the two locked early windows.
                if meta["callback"] and origin + 1000 <= meta["timestamp"] <= origin + 4000:
                    segments.append((predicted, owner))
                else:
                    segments.append((np.empty((0, 4), dtype="f4"), np.empty((0, 7), dtype="u4")))
            direct_seconds = time.perf_counter() - t
            assert direct_count == len(anchors["segments"])
            if rate:
                assert direct.summary["difop"] == native.summary["difop"] and direct.summary[
                    "dropped"
                ] == len(dropped)
                assert direct.summary["invalidCalibration"] == 0
            events = clocked_exports(segments, metas)
            for arm in ["A", "B", "C"]:
                for offset in config["anchor_offsets_ms"]:
                    event_source = events if arm == "C" else clean_events
                    features, audit, elapsed = timed_window(
                        event_source,
                        origin + offset,
                        arm,
                        dropped,
                        times,
                        stable_seed(config["point_seed"], take_index, rate, arm, offset),
                    )
                    descriptor_seconds += elapsed
                    assert audit["ab_equal"]
                    if rate == 0 and arm == "C":
                        clean_windows.append(features)
                    windows.append(features)
                    labels.append(CLASSES.index(row["activity"]))
                    private_index.append(
                        dict(take=row["take"], rate=rate, arm=arm, anchor_offset=offset)
                    )
                    audits.append(dict(activity=row["activity"], rate=rate, arm=arm, **audit))
            # Full clean-frame A/B count control before age clipping.
            for e in clean_events:
                count = int((~np.isin(e["owner"][:, 0], dropped)).sum())
                preclip_budget &= 0 <= count <= len(e["points"])
            record = dict(
                take_index=take_index,
                rate=rate,
                msop_packets=len(ordinals),
                dropped_packets=len(dropped),
                mask_sha256=sha256_file(mask_path),
                bc_mask_identical=True,
                segments=direct_count,
                compared_points=compared_points,
                xyzi_exact=True,
                provenance_exact=True,
                callback_timestamps_exact=True,
                difop_unchanged=True,
                preclip_ab_budget=preclip_budget,
                clean_reference_seconds=clean_seconds,
                index_seconds=index_seconds,
                reusable_grouping_seconds=reuse_seconds,
                direct_reference_seconds=direct_seconds,
            )
            replay_rows.append(record)
            write(OUT / "replay_progress.json", replay_rows)
            print(json.dumps(record), flush=True)
        assert before == {
            p.name: sha256_file(p)
            for p in [
                directory / "raw.pcap",
                directory / "calibration.json",
                directory / "session.json",
            ]
        }
        del clean, points, owners, reusable, clean_events, segments, events
    normalizer = TrainNormalizer().fit(clean_windows, ["train"] * len(clean_windows))
    dataset = ObservationDataset(windows, labels, normalizer)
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
    write(OUT / "window_index.local.json", private_index)
    write(OUT / "selected_input_hashes.local.json", input_hashes)
    # Store only bounded tensors,not every corrupted full cloud.
    torch.save(dict(windows=windows, labels=labels), OUT / "bounded_windows.local.pt")
    clean_dataset = ObservationDataset(clean_windows, [0]*len(clean_windows), normalizer)
    gpu = fit_smoke(dataset, config, clean_dataset)
    write(OUT / "gpu.json", gpu)
    result = dict(
        replay=replay_rows,
        windows=len(windows),
        clean_normalization_windows=len(clean_windows),
        audits=audits,
        window_descriptor_seconds=descriptor_seconds,
        all_seconds=time.perf_counter() - start_all,
        scope_denials=denied,
        test_observations_accessed=False,
        input_unchanged=True,
        no_recognition_performance_claim=True,
    )
    write(OUT / "results.json", result)


if __name__ == "__main__":
    try:
        with deny_network():
            main()
    except Exception as error:
        write(OUT / "failure.json", dict(type=type(error).__name__, message=str(error)))
        raise
