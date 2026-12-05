"""Context interventions on the selected feature-only attention pipeline."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"

import numpy as np
import torch
from run_phase_007 import OUT, ROOT, setup, write
from torch.utils.data import DataLoader

from lidar_debias.architecture_revision.backbone import RefactoredPointNet
from lidar_debias.architecture_revision.models import Aggregator
from lidar_debias.training.data import CachedDataset, collate
from lidar_debias.training.metrics import conditions_metrics


def main():
    config, metas, norm = setup()
    # Selection is complete before this diagnostic; no subsequent model tuning.
    import json

    selection = json.loads((OUT / "selection.json").read_text())
    assert selection["best_control"] == "P1"
    lr = selection["selected"]["P1"]["lr"]
    proxy = set(map(tuple, np.load(OUT / "background_proxy.local.npy").tolist()))
    dataset = CachedDataset(metas, norm, ["clean"], "validation", clean_only=True)
    results = []
    for seed in config["seeds"]:
        model = RefactoredPointNet().cuda().eval()
        model.load_state_dict(
            torch.load(
                ROOT / f"outputs/phase_006/checkpoints/pointnet_final_s{seed}_lr0.0003/best.pt",
                weights_only=False,
            )["model"]
        )
        head = Aggregator("P1").cuda().eval()
        head.load_state_dict(
            torch.load(OUT / "runs" / f"P1_s{seed}_lr{lr:g}" / "best.pt", weights_only=False)[
                "model"
            ]
        )
        names = [
            "original",
            "centered_shift_x_plus_0.5m",
            "centered_shift_y_plus_0.5m",
            "background_proxy_only",
            "background_proxy_removed",
            "random_matched_removed",
        ]
        probabilities = {name: [] for name in names}
        retained = {name: 0 for name in names}
        total = 0
        targets, indexes = [], []
        for features, target, _, index in DataLoader(dataset, batch_size=16, collate_fn=collate):
            valid = features["point_valid"].numpy()
            voxels = np.floor(features["points"].numpy()[..., :3] * 60).astype("i4")
            bg = np.zeros_like(valid)
            bg[valid] = np.array([tuple(v) in proxy for v in voxels[valid].tolist()])
            rng = np.random.default_rng(seed + int(index[0]))
            random = np.zeros_like(valid)
            for b in range(len(valid)):
                for t in range(valid.shape[1]):
                    ids = np.flatnonzero(valid[b, t])
                    n = int((valid[b, t] & ~bg[b, t]).sum())
                    random[b, t, rng.choice(ids, n, replace=False)] = True
            for name in names:
                f = {k: v.clone() for k, v in features.items()}
                if name.startswith("centered_shift"):
                    f["points"][..., 0 if "_x_" in name else 1] += 0.5 / 30
                elif name == "background_proxy_only":
                    f["point_valid"] &= torch.from_numpy(bg)
                elif name == "background_proxy_removed":
                    f["point_valid"] &= ~torch.from_numpy(bg)
                elif name == "random_matched_removed":
                    f["point_valid"] &= torch.from_numpy(random)
                f["observation_mask"] &= f["point_valid"].any(-1)
                retained[name] += int(f["point_valid"].sum())
                f = {k: v.cuda() for k, v in f.items()}
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    h = model.encode_observations(f)
                    # P1 consumes geometry and availability only; no unchanged spatial descriptors.
                    logits = head(h, f["observation_mask"], f["spatial"], f["temporal"])
                probabilities[name].append(logits.float().softmax(-1).cpu().numpy())
                torch.cuda.empty_cache()
            total += int(valid.sum())
            targets.extend(target.tolist())
            indexes.extend(index.tolist())
        for name in names:
            values, _, _ = conditions_metrics(
                dataset, indexes, targets, np.concatenate(probabilities[name])
            )
            results.append(
                {
                    "seed": seed,
                    "intervention": name,
                    "conditions": values,
                    "retained_fraction": retained[name] / total,
                }
            )
        print(f"Selected P1 context diagnostics completed seed={seed}", flush=True)
        del model, head
        torch.cuda.empty_cache()
    write(OUT / "selected_shortcuts.local.json", {"model": "P1", "results": results})


if __name__ == "__main__":
    main()
