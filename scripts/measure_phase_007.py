"""Warmed GPU latency measurements after training, with explicit scope."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"

import json
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch
from analyze_phase_007 import analyze
from finalize_phase_003a import process_resources
from run_phase_007 import OUT, ROOT, setup, write
from torch.utils.data import DataLoader

from lidar_debias.architecture_revision.backbone import RefactoredPointNet
from lidar_debias.architecture_revision.models import Aggregator
from lidar_debias.training.data import CachedDataset, collate


def measure(function, batch, repetitions=20):
    with torch.inference_mode():
        for _ in range(5):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                function()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        durations = []
        for _ in range(repetitions):
            before, after = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            before.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                function()
            after.record()
            after.synchronize()
            durations.append(before.elapsed_time(after))
        return {
            "batch": batch,
            "repetitions": repetitions,
            "median_batch_gpu_ms": float(np.median(durations)),
            "median_amortized_window_gpu_ms": float(np.median(durations) / batch),
            "min_batch_gpu_ms": min(durations),
            "max_batch_gpu_ms": max(durations),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }


def main():
    config, metas, norm = setup()
    selection = analyze()
    records = []
    for seed in config["seeds"]:
        folder = OUT / "embeddings" / str(seed)
        meta = np.load(folder / "validation_metadata.local.npz")
        h = torch.tensor(np.load(folder / "validation_h.npy", mmap_mode="r")[:128]).cuda()
        inputs = [h] + [
            torch.tensor(meta[key][:128]).cuda() for key in ["mask", "spatial", "temporal"]
        ]
        for family in config["candidates"]:
            lr = selection["selected"][family]["lr"]
            model = Aggregator(family).cuda().eval()
            model.load_state_dict(
                torch.load(
                    OUT / "runs" / f"{family}_s{seed}_lr{lr:g}" / "best.pt", weights_only=False
                )["model"]
            )
            result = measure(lambda model=model, inputs=inputs: model(*inputs), 128)
            records.append(
                {"model": family, "seed": seed, "scope": "aggregation_head_only_cached_h", **result}
            )
            del model
            torch.cuda.empty_cache()
        del h, inputs
        torch.cuda.empty_cache()
    dataset = CachedDataset(metas, norm, config["conditions"], "validation")
    features = next(iter(DataLoader(dataset, batch_size=16, collate_fn=collate)))[0]
    features = {key: value.cuda() for key, value in features.items()}
    model = RefactoredPointNet().cuda().eval()
    seed = config["seeds"][0]
    model.load_state_dict(
        torch.load(
            ROOT / f"outputs/phase_006/checkpoints/pointnet_final_s{seed}_lr0.0003/best.pt",
            weights_only=False,
        )["model"]
    )
    records.append(
        {
            "model": "PointNet_original_006",
            "seed": seed,
            "scope": "full_original_pointnet_device_resident_inputs",
            **measure(lambda: model(features), 16, 10),
        }
    )
    telemetry = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    write(
        OUT / "latency.json",
        {
            "records": records,
            "gpu_csv": telemetry.stdout.strip(),
            "timestamp_unix": time.time(),
            "includes_cpu_io": False,
            "head_timings_exclude_backbone": True,
            "measurement_process_resources": process_resources(SimpleNamespace(_handle=-1)),
            "cpu_memory_note": "measurement process peak only; StageA CPU peak not sampled",
        },
    )
    print(json.dumps({"measurements": len(records), "gpu": telemetry.stdout.strip()}))


if __name__ == "__main__":
    main()
