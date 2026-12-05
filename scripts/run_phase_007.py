"""Resumable development-only architecture comparison."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from lidar_debias.architecture_revision.backbone import RefactoredPointNet
from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.reproducibility import sha256_file
from lidar_debias.training.access import DevelopmentScope
from lidar_debias.training.data import CachedDataset, collate, load_metadata
from lidar_debias.training.models import PointNetStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_007"


def read(p):
    return json.loads(p.read_text())


def write(p, value):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(p)


def setup():
    deny_network()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    config = yaml.safe_load((ROOT / "configs/phase_007.yaml").read_text())
    lock = OUT / "protocol_lock.json"
    frozen = {
        "config_sha256": sha256_file(ROOT / "configs/phase_007.yaml"),
        "normalizer_sha256": sha256_file(ROOT / "outputs/phase_006/normalizer.local.json"),
        "partition_sha256": sha256_file(ROOT / "outputs/phase_005/partition.local.json"),
    }
    if lock.exists():
        assert read(lock) == frozen, "Frozen protocol changed"
    else:
        write(lock, frozen)
    scope = DevelopmentScope(ROOT, read(ROOT / "outputs/phase_005/partition.local.json"))
    metas = load_metadata(ROOT, read(ROOT / "outputs/phase_005/partition.local.json"), scope)
    write(OUT / "access_audit.json", scope.audit())
    return config, metas, read(ROOT / "outputs/phase_006/normalizer.local.json")


def extract(config, metas, normalizer):
    started = time.time()
    for seed in config["seeds"]:
        folder = OUT / "embeddings" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "complete.json").exists():
            continue
        checkpoint = ROOT / f"outputs/phase_006/checkpoints/pointnet_final_s{seed}_lr0.0003/best.pt"
        state = torch.load(checkpoint, weights_only=False, map_location="cpu")["model"]
        original = PointNetStyle().cuda().eval()
        revised = RefactoredPointNet().cuda().eval()
        original.load_state_dict(state)
        revised.load_state_dict(state)
        for p in revised.parameters():
            p.requires_grad_(False)
        parity = {
            "seed": seed,
            "checkpoint_sha256": sha256_file(checkpoint),
            "batches": 0,
            "windows": 0,
            "max_logit_error": 0.0,
            "max_stored_probability_error": 0.0,
        }
        for role in ["train", "validation"]:
            dataset = CachedDataset(metas, normalizer, config["conditions"], role)
            n = len(dataset)
            hmap = np.lib.format.open_memmap(
                folder / f"{role}_h.npy", mode="w+", dtype="f4", shape=(n, 13, 1024)
            )
            masks = np.zeros((n, 13), bool)
            q = np.zeros((n, 13, 8), "f4")
            v = np.zeros((n, 13, 6), "f4")
            labels = np.zeros(n, "i8")
            takes = []
            conditions = []
            references = []
            stored = np.load(
                checkpoint.parent
                / f"{'training' if role == 'train' else 'validation'}_predictions.local.npz"
            )
            for features, target, _, indexes in DataLoader(
                dataset, batch_size=32, collate_fn=collate
            ):
                gpu = {k: x.cuda() for k, x in features.items()}
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    h = revised.encode_observations(gpu)
                    logits = revised.classify(
                        revised.aggregate(h, gpu["observation_mask"]), gpu["observation_mask"]
                    )
                    # Every validation batch plus the first training batch: exact old/new parity.
                    if role == "validation" or indexes[0] == 0:
                        old = original(gpu)
                        error = float((old.float() - logits.float()).abs().max())
                        assert error == 0, error
                        parity["max_logit_error"] = max(parity["max_logit_error"], error)
                        parity["batches"] += 1
                        parity["windows"] += len(indexes)
                steps = h.shape[1]
                idx = indexes.numpy()
                hmap[idx, :steps] = h.float().cpu().numpy()
                masks[idx, :steps] = features["observation_mask"].numpy()
                q[idx, :steps] = features["spatial"].numpy()
                v[idx, :steps] = features["temporal"].numpy()
                labels[idx] = target.numpy()
                probabilities = logits.float().softmax(-1).cpu().numpy()
                references.append(probabilities)
                for i in idx:
                    meta, _, condition = dataset.resolve(int(i))
                    takes.append(meta["take"])
                    conditions.append(condition)
                torch.cuda.empty_cache()
                if int(indexes[0]) % 1024 == 0:
                    print(
                        f"extract seed={seed} role={role} windows={int(indexes[-1]) + 1}/{n}",
                        flush=True,
                    )
            hmap.flush()
            references = np.concatenate(references)
            # Original training predictions may use a different exposure order; validation is fixed.
            if role == "validation":
                assert np.array_equal(stored["indexes"], np.arange(n))
                error = float(np.abs(references - stored["probabilities"]).max())
                parity["max_stored_probability_error"] = error
                assert error == 0, error
            np.savez(
                folder / f"{role}_metadata.local.npz",
                mask=masks,
                spatial=q,
                temporal=v,
                labels=labels,
                takes=np.array(takes),
                conditions=np.array(conditions),
                reference=references,
            )
        write(folder / "complete.json", parity | {"elapsed_seconds_total": time.time() - started})
        print(json.dumps(parity), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["extract", "train", "diagnostics", "finalize"])
    args = parser.parse_args()
    config, metas, normalizer = setup()
    if args.action == "extract":
        extract(config, metas, normalizer)
    elif args.action == "train":
        # Snapshot only before any Phase007 head is optimized; never overwrite it.
        import shutil

        paths = list((ROOT / "src/lidar_debias/architecture_revision").glob("*.py"))
        paths += [
            Path(__file__),
            ROOT / "configs/phase_007.yaml",
            ROOT / "reports/phase_007/EXPERIMENTAL_PROTOCOL.md",
        ]
        snapshot = {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}
        gate = OUT / "training_source_lock.json"
        if gate.exists():
            assert read(gate) == snapshot, "Training implementation changed after freezing"
        else:
            for p in paths:
                target = OUT / "source_snapshot" / p.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
            write(gate, snapshot)
        old = read(ROOT / "outputs/phase_006/training_input_manifest.local.json")
        verified = 0
        for meta in metas:
            for name, expected in old[meta["take"]]["cache_sha256"].items():
                assert sha256_file(meta["folder"] / name) == expected
                verified += 1
        write(OUT / "cache_integrity.json", {"verified": verified, "passed": True})
        from lidar_debias.architecture_revision.experiment import train_all

        train_all(ROOT, config)
    elif args.action == "diagnostics":
        from lidar_debias.architecture_revision.diagnostics import run

        run(ROOT, config, metas, normalizer)


if __name__ == "__main__":
    main()
