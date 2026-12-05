"""Conditional paired end-to-end confirmation under the prespecified budget."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"

import json
import time

import numpy as np
import torch
from analyze_phase_007 import analyze
from run_phase_007 import OUT, ROOT, setup, write
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from lidar_debias.architecture_revision.backbone import RefactoredPointNet
from lidar_debias.architecture_revision.models import Aggregator
from lidar_debias.reproducibility import sha256_file
from lidar_debias.training.data import CachedDataset, collate
from lidar_debias.training.metrics import conditions_metrics


class EndToEnd(nn.Module):
    def __init__(self, seed, family, lr):
        super().__init__()
        self.backbone = RefactoredPointNet()
        checkpoint = ROOT / f"outputs/phase_006/checkpoints/pointnet_final_s{seed}_lr0.0003/best.pt"
        self.backbone.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
        )
        self.backbone.head = nn.Identity()
        self.aggregation = Aggregator(family)
        head = OUT / "runs" / f"{family}_s{seed}_lr{lr:g}/best.pt"
        self.aggregation.load_state_dict(
            torch.load(head, map_location="cpu", weights_only=False)["model"]
        )

    def train(self, mode=True):
        super().train(mode)
        # Fixed running statistics; affine parameters still receive gradients.
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.eval()
        return self

    def forward(self, features):
        h = self.backbone.encode_observations(features)
        return self.aggregation(
            h, features["observation_mask"], features["spatial"], features["temporal"]
        )


def evaluate(model, dataset):
    model.eval()
    probs, targets, indexes = [], [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for features, target, _, index in DataLoader(dataset, batch_size=16, collate_fn=collate):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model({k: v.cuda() for k, v in features.items()})
            probs.append(logits.float().softmax(-1).cpu().numpy())
            targets.extend(target.tolist())
            indexes.extend(index.tolist())
            torch.cuda.empty_cache()
    probabilities = np.concatenate(probs)
    values, takes, conditions = conditions_metrics(dataset, indexes, targets, probabilities)
    return {
        "score": float(np.mean([m["macro_f1"] for m in values.values()])),
        "conditions": values,
        "seconds": time.perf_counter() - start,
    }, {
        "probabilities": probabilities,
        "targets": targets,
        "indexes": indexes,
        "takes": takes,
        "conditions": conditions,
    }


def main():
    selection = analyze()
    assert selection["stage_b_trigger"], "Frozen rule does not authorize Stage B"
    config, metas, norm = setup()
    lock = OUT / "stage_b_source_lock.json"
    evidence = {
        "script_sha256": sha256_file(__file__),
        "config": config["stage_b"],
        "families": list(
            dict.fromkeys([selection["best_evidence"], selection["best_control"], "P0"])
        ),
    }
    if lock.exists():
        assert json.loads(lock.read_text()) == evidence
    else:
        write(lock, evidence)
    training = CachedDataset(metas, norm, config["conditions"], "train", training=True)
    validation = CachedDataset(metas, norm, config["conditions"], "validation")
    for seed in config["seeds"]:
        for family in evidence["families"]:
            folder = OUT / "stage_b" / f"{family}_s{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                continue
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = EndToEnd(seed, family, selection["selected"][family]["lr"]).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
            history, best, best_epoch, first = [], -1.0, 0, 1
            if (folder / "last.pt").exists():
                checkpoint = torch.load(folder / "last.pt", weights_only=False)
                model.load_state_dict(checkpoint["model"])
                optimizer.load_state_dict(checkpoint["optimizer"])
                torch.set_rng_state(checkpoint["cpu_rng"].cpu())
                torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu())
                history, best, best_epoch = (
                    checkpoint["history"],
                    checkpoint["best"],
                    checkpoint["best_epoch"],
                )
                first = checkpoint["epoch"] + 1
            for epoch in range(first, 22):
                start = time.perf_counter()
                training.epoch = epoch - 1
                model.train()
                batches = DataLoader(
                    training,
                    batch_size=16,
                    shuffle=True,
                    collate_fn=collate,
                    generator=torch.Generator().manual_seed(seed + epoch),
                )
                losses = []
                for batch_index, (features, target, weight, _) in enumerate(batches):
                    if batch_index % 2 == 0:
                        optimizer.zero_grad(set_to_none=True)
                    group_start = (batch_index // 2) * 32
                    group_size = min(32, len(training) - group_start)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model({k: v.cuda() for k, v in features.items()})
                        classification = (
                            F.cross_entropy(logits.float(), target.cuda(), reduction="none")
                            * weight.cuda()
                        ).mean()
                        loss = (
                            (classification + model.backbone.regularization)
                            * len(target)
                            / group_size
                        )
                    loss.backward()
                    losses.append(float(classification.detach()))
                    if batch_index % 2 == 1 or batch_index + 1 == len(batches):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                        optimizer.step()
                        model.aggregation.project_parameters()
                        torch.cuda.empty_cache()
                result, probabilities = evaluate(model, validation)
                if result["score"] > best:
                    best, best_epoch = result["score"], epoch
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "epoch": epoch,
                            "seed": seed,
                            "family": family,
                        },
                        folder / "best.pt",
                    )
                    np.savez(folder / "validation_predictions.local.npz", **probabilities)
                    write(folder / "best_metrics.json", result)
                history.append(
                    {
                        "epoch": epoch,
                        "training_loss": float(np.mean(losses)),
                        "validation_score": result["score"],
                        "seconds": time.perf_counter() - start,
                    }
                )
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "history": history,
                        "best": best,
                        "best_epoch": best_epoch,
                        "epoch": epoch,
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                    },
                    folder / "last.tmp.pt",
                )
                (folder / "last.tmp.pt").replace(folder / "last.pt")
                write(folder / "history.json", history)
                print(
                    f"StageB {family} seed={seed} epoch={epoch} score={result['score']:.6f}",
                    flush=True,
                )
                if epoch >= 7 and epoch - best_epoch >= 7:
                    break
            write(
                folder / "complete.json",
                {
                    "family": family,
                    "seed": seed,
                    "score": best,
                    "epochs": history[-1]["epoch"],
                    "best_epoch": best_epoch,
                },
            )
            del model, optimizer
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
