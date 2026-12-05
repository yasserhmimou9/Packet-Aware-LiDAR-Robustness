"""Bounded development interventions, explicitly distinct from retraining."""

import json
import time
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from lidar_debias.architecture_revision.backbone import RefactoredPointNet
from lidar_debias.development.models import SmokeModel
from lidar_debias.training.data import CachedDataset, collate
from lidar_debias.training.metrics import conditions_metrics


def v1_logits(model, features, e, remove_decay=False, remove_age=False):
    present, temporal = features["observation_mask"], features["temporal"]
    state = e.new_zeros((len(e), 128))
    states = []
    for i in range(e.shape[1]):
        delta = temporal[:, i, :1].expm1().clamp_min(0)
        decayed = state if remove_decay else state * torch.exp(-F.softplus(model.decay) * delta)
        candidate = model.cell(e[:, i] + model.time_embedding(temporal[:, i]), decayed)
        state = torch.where(present[:, i, None], candidate, decayed)
        states.append(state)
    states = torch.stack(states, 1)
    score = model.attention(states).squeeze(-1) + model.quality(
        torch.cat([features["spatial"], temporal], -1)
    ).squeeze(-1)
    if not remove_age:
        score = score - F.softplus(model.age_decay) * temporal[..., 4]
    weights = score.masked_fill(~present, torch.finfo(score.dtype).min).softmax(1) * present
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
    logits = model.classifier((states * weights[..., None]).sum(1))
    return torch.where(present.any(1, keepdim=True), logits, model.prior.log()[None] + 0 * logits)


def run(root, config, metas, norm):
    out = root / "outputs/phase_007"
    output = out / "diagnostics.local.json"
    if output.exists():
        return
    started = time.time()
    results = {"v1": [], "shortcuts": [], "proxy": {}}
    val = CachedDataset(metas, norm, config["conditions"], "validation")
    for seed in config["seeds"]:
        model = SmokeModel("trust").cuda().eval()
        path = root / f"outputs/phase_006/checkpoints/trust_final_s{seed}_lr0.001/best.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
        probabilities = {key: [] for key in ["original", "no_decay", "no_age", "neither"]}
        targets, indexes = [], []
        for features, target, _, index in DataLoader(val, batch_size=32, collate_fn=collate):
            features = {k: v.cuda() for k, v in features.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                e = (
                    model.encoder(features["points"], features["point_valid"])
                    * features["observation_mask"][..., None]
                )
                for key, decay, age in [
                    ("original", False, False),
                    ("no_decay", True, False),
                    ("no_age", False, True),
                    ("neither", True, True),
                ]:
                    logits = v1_logits(model, features, e, decay, age)
                    if key == "original":
                        assert torch.equal(logits, model(features)), "V1 diagnostic parity"
                    probabilities[key].append(logits.float().softmax(-1).cpu().numpy())
            targets.extend(target.tolist())
            indexes.extend(index.tolist())
        for key, probs in probabilities.items():
            values, _, _ = conditions_metrics(val, indexes, targets, np.concatenate(probs))
            results["v1"].append(
                {
                    "seed": seed,
                    "intervention": key,
                    "conditions": values,
                    "score": float(np.mean([m["macro_f1"] for m in values.values()])),
                }
            )
        print(f"V1 interventions completed seed={seed}", flush=True)
        del model
        torch.cuda.empty_cache()
    # Persistent centered voxel occupancy, fit on training clean only, per-take voting.
    counts = Counter()
    training_takes = 0
    for meta in metas:
        if meta["role"] != "train":
            continue
        start = meta["conditions"]["clean"]
        stop = start + meta["anchors"]
        points = meta["arrays"]["points"][start:stop]
        valid = meta["arrays"]["point_valid"][start:stop]
        voxels = np.floor(points[valid, :3] * 60).astype("i4")  # XYZ*30m / .5m
        counts.update(map(tuple, np.unique(voxels, axis=0).tolist()))
        training_takes += 1
    proxy = {key for key, n in counts.items() if n >= 0.8 * training_takes}
    np.save(out / "background_proxy.local.npy", np.array(sorted(proxy), dtype="i4"))
    results["proxy"] = {
        "fit_role": "train",
        "fit_condition": "clean",
        "takes": training_takes,
        "voxel_m": 0.5,
        "take_fraction": 0.8,
        "voxel_count": len(proxy),
        "verified_segmentation": False,
        "coordinate_system": "own_cloud_median_centered",
    }
    clean = CachedDataset(metas, norm, ["clean"], "validation", clean_only=True)
    for seed in config["seeds"]:
        model = RefactoredPointNet().cuda().eval()
        path = root / f"outputs/phase_006/checkpoints/pointnet_final_s{seed}_lr0.0003/best.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
        names = [
            "original",
            "centered_shift_x_plus_0.5m",
            "centered_shift_y_plus_0.5m",
            "background_proxy_only",
            "background_proxy_removed",
            "random_matched_removed",
        ]
        probabilities = {name: [] for name in names}
        targets, indexes = [], []
        retained = {name: 0 for name in names}
        total = 0
        for features, target, _, index in DataLoader(clean, batch_size=16, collate_fn=collate):
            valid = features["point_valid"].numpy()
            points = features["points"].numpy()
            voxels = np.floor(points[..., :3] * 60).astype("i4")
            bg = np.zeros_like(valid)
            flat = voxels[valid]
            bg[valid] = np.array([tuple(v) in proxy for v in flat.tolist()])
            rng = np.random.default_rng(seed + int(index[0]))
            random = valid.copy()
            for b in range(len(valid)):
                for t in range(valid.shape[1]):
                    ids = np.flatnonzero(valid[b, t])
                    n = int((valid[b, t] & ~bg[b, t]).sum())
                    random[b, t] = False
                    random[b, t, rng.choice(ids, n, replace=False)] = True
            for name in names:
                modified = {k: value.clone() for k, value in features.items()}
                if name.startswith("centered_shift"):
                    axis = 0 if "_x_" in name else 1
                    modified["points"][..., axis] += 0.5 / 30
                elif name == "background_proxy_only":
                    modified["point_valid"] &= torch.from_numpy(bg)
                elif name == "background_proxy_removed":
                    modified["point_valid"] &= ~torch.from_numpy(bg)
                elif name == "random_matched_removed":
                    modified["point_valid"] &= torch.from_numpy(random)
                modified["observation_mask"] &= modified["point_valid"].any(-1)
                retained[name] += int(modified["point_valid"].sum())
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model({k: value.cuda() for k, value in modified.items()})
                probabilities[name].append(logits.float().softmax(-1).cpu().numpy())
                torch.cuda.empty_cache()
            total += int(valid.sum())
            targets.extend(target.tolist())
            indexes.extend(index.tolist())
        for name, probs in probabilities.items():
            values, _, _ = conditions_metrics(clean, indexes, targets, np.concatenate(probs))
            results["shortcuts"].append(
                {
                    "seed": seed,
                    "intervention": name,
                    "conditions": values,
                    "retained_fraction": retained[name] / total,
                }
            )
        del model
        torch.cuda.empty_cache()
        print(f"Shortcut interventions completed seed={seed}", flush=True)
    results["seconds"] = time.time() - started
    output.write_text(json.dumps(results, indent=2))
