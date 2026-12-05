"""Frozen inference followed by scalar calibration, never recognition training."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"

import csv
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from lidar_debias.architecture_revision.backbone import RefactoredPointNet
from lidar_debias.architecture_revision.models import Aggregator
from lidar_debias.calibration.access import CalibrationScope
from lidar_debias.calibration.statistics import evaluate, fit_temperature
from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.reproducibility import sha256_file
from lidar_debias.training.data import FIELDS, CachedDataset, collate, summaries
from lidar_debias.training.metrics import metrics
from lidar_debias.training.models import make_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_008"
REPORT = ROOT / "reports/phase_008"


def read(p):
    return json.loads(p.read_text())


def table(name, rows):
    with (REPORT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = time.perf_counter()
    source_paths = [
        Path(__file__),
        ROOT / "src/lidar_debias/calibration/statistics.py",
        ROOT / "src/lidar_debias/calibration/access.py",
    ]
    source_hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in source_paths}
    source_lock = OUT / "inference_source_lock.json"
    if source_lock.exists():
        assert read(source_lock) == source_hashes
    else:
        source_lock.write_text(json.dumps(source_hashes, indent=2))
    assert (OUT / "cache_complete.json").exists()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    config = yaml.safe_load((ROOT / "configs/phase_008.yaml").read_text())
    manifest = read(REPORT / "FROZEN_MODEL_MANIFEST.json")
    assert sha256_file(ROOT / "configs/phase_008.yaml") == manifest["config_sha256"]
    for row in manifest["models"]:
        for path, expected in row["paths"].items():
            assert sha256_file(ROOT / path) == expected
    assert (
        sha256_file(ROOT / "outputs/phase_006/normalizer.local.json")
        == manifest["normalizer_sha256"]
    )
    scope = CalibrationScope(ROOT, read(ROOT / "outputs/phase_005/partition.local.json"))
    metas = []
    for folder in sorted((OUT / "cache").iterdir()):
        if not (folder / "index.local.json").exists():
            continue
        meta = read(folder / "index.local.json")
        scope.directory(meta["take"])
        assert meta["role"] == "calibration"
        meta["arrays"] = {key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in FIELDS}
        metas.append(meta)
    assert len(metas) == 33
    dataset = CachedDataset(
        metas,
        read(ROOT / "outputs/phase_006/normalizer.local.json"),
        config["conditions"],
        "calibration",
    )
    n = len(dataset)
    labels = np.array([dataset.resolve(i)[0]["label"] for i in range(n)])
    takes = np.array([dataset.resolve(i)[0]["take"] for i in range(n)])
    conditions = np.array([dataset.resolve(i)[2] for i in range(n)])
    counts = Counter(zip(takes, conditions, strict=True))
    weights = np.array(
        [1 / (7 * 33 * counts[t, c]) for t, c in zip(takes, conditions, strict=True)]
    )
    present = np.array([dataset[i][0]["observation_mask"].any().item() for i in range(n)])
    prediction_dir = OUT / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    steps = max(m["max_slots"] for m in metas)
    selection = read(ROOT / "outputs/phase_007/selection.json")
    for seed in [6061001, 6061002, 6061003]:
        paths = {
            name: prediction_dir / f"{name}_{seed}.npz"
            for name in ["P0", "P1", "P5", "strong_GRUD", "pointnet"]
        }
        if all(p.exists() for p in paths.values()):
            continue
        model = RefactoredPointNet().cuda().eval()
        checkpoint = ROOT / f"outputs/phase_006/checkpoints/pointnet_final_s{seed}_lr0.0003/best.pt"
        model.load_state_dict(
            torch.load(checkpoint, weights_only=False, map_location="cpu")["model"]
        )
        heads = {}
        for family in ["P0", "P1", "P5", "GRUD"]:
            lr = selection["selected"][family]["lr"]
            head = Aggregator(family).cuda().eval()
            head.load_state_dict(
                torch.load(
                    ROOT / f"outputs/phase_007/runs/{family}_s{seed}_lr{lr:g}/best.pt",
                    weights_only=False,
                    map_location="cpu",
                )["model"]
            )
            heads["strong_GRUD" if family == "GRUD" else family] = head
        logits = {name: [] for name in paths}
        for features, _, _, _ in DataLoader(dataset, batch_size=32, collate_fn=collate):
            f = {key: value.cuda() for key, value in features.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.encode_observations(f)
                logits["pointnet"].append(
                    model.classify(model.aggregate(h, f["observation_mask"]), f["observation_mask"])
                    .float()
                    .cpu()
                    .numpy()
                )
                for name, head in heads.items():
                    logits[name].append(
                        head(h, f["observation_mask"], f["spatial"], f["temporal"])
                        .float()
                        .cpu()
                        .numpy()
                    )
            torch.cuda.empty_cache()
        for name, path in paths.items():
            np.savez(path, logits=np.concatenate(logits[name]))
        del model, heads
        torch.cuda.empty_cache()
        print(f"Strong frozen inference completed seed={seed}", flush=True)
    for row in manifest["models"]:
        family, seed = row["model"], row["seed"]
        target = prediction_dir / f"{family}_{seed}.npz"
        if target.exists():
            continue
        if family == "prior":
            logits = np.full((n, 4), np.log(0.25))
        elif family == "random_forest":
            path = ROOT / next(iter(row["paths"]))
            with path.open("rb") as stream:
                model = pickle.load(stream)
            features = np.stack([summaries(dataset[i][0]) for i in range(n)])
            logits = np.log(np.maximum(model.predict_proba(features), 1e-30))
        else:
            model = make_model(family).cuda().eval()
            model.load_state_dict(
                torch.load(ROOT / next(iter(row["paths"])), weights_only=False, map_location="cpu")[
                    "model"
                ]
            )
            batches = []
            with torch.inference_mode():
                for features, _, _, _ in DataLoader(dataset, batch_size=32, collate_fn=collate):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        value = model({k: v.cuda() for k, v in features.items()})
                    batches.append(value.float().cpu().numpy())
            logits = np.concatenate(batches)
            del model
            torch.cuda.empty_cache()
        np.savez(target, logits=logits)
        print(f"Frozen inference completed {family} {seed}", flush=True)
    results, temperatures, thresholds, curves, classes = [], [], [], [], []
    recognition = []
    for row in manifest["models"]:
        family, seed = row["model"], row["seed"]
        logits = np.load(prediction_dir / f"{family}_{seed}.npz")["logits"].astype("f8")
        logits[~present] = np.log(0.25)
        temperature, nll = fit_temperature(logits, labels, weights)
        assert np.array_equal(logits.argmax(1), (logits / temperature).argmax(1))
        for condition in config["conditions"]:
            chosen = conditions == condition
            observed = metrics(labels[chosen], logits[chosen].argmax(1), takes[chosen])
            recognition.append(
                {
                    "model": family,
                    "seed": seed,
                    "condition": condition,
                    "macro_f1": observed["macro_f1"],
                    "balanced_accuracy": observed["balanced_accuracy"],
                    "takes": observed["takes"],
                    "windows": observed["windows"],
                }
            )
        temperatures.append(
            {"model": family, "seed": seed, "temperature": temperature, "weighted_fit_nll": nll}
        )
        r, t, c, p = evaluate(logits, labels, weights, present, temperature)
        for destination, values in [(results, r), (thresholds, t), (curves, c), (classes, p)]:
            destination.extend({"model": family, "seed": seed, **value} for value in values)
    for name, rows in [
        ("CALIBRATION_RESULTS.csv", results),
        ("TEMPERATURE_PARAMETERS.csv", temperatures),
        ("SELECTIVE_THRESHOLDS.csv", thresholds),
        ("RISK_COVERAGE_RESULTS.csv", curves),
        ("PER_CLASS_COVERAGE.csv", classes),
        ("CALIBRATION_RECOGNITION.csv", recognition),
    ]:
        table(name, rows)
    for row in manifest["models"]:
        for path, expected in row["paths"].items():
            assert sha256_file(ROOT / path) == expected
    (OUT / "calibration_complete.json").write_text(
        json.dumps(
            {
                "takes": 33,
                "windows": n,
                "models": len(manifest["models"]),
                "max_slots": steps,
                "audit": scope.audit(),
                "weights_sum": float(weights.sum()),
                "recognition_unchanged": True,
                "inference_and_calibration_seconds": time.perf_counter() - started,
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    with deny_network():
        main()
