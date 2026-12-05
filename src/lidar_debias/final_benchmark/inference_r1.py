"""Frozen physical-batch32 inference, sharing exact observation embeddings."""

import json
import pickle

import numpy as np
import torch

from lidar_debias.architecture_revision.backbone import RefactoredPointNet
from lidar_debias.architecture_revision.models import Aggregator
from lidar_debias.training.data import collate, summaries
from lidar_debias.training.models import make_model


class FrozenInference:
    def __init__(self, root):
        self.root = root
        self.manifest = json.loads(
            (root / "reports/phase_008/FROZEN_MODEL_MANIFEST.json").read_text()
        )["models"]
        self.norm = json.loads((root / "outputs/phase_006/normalizer.local.json").read_text())
        self.backbones = {}
        self.models = {}
        for i, row in enumerate(self.manifest):
            family, seed = row["model"], row["seed"]
            paths = list(row["paths"])
            if family in {"P0", "P1", "P5", "strong_GRUD"}:
                if seed not in self.backbones:
                    model = RefactoredPointNet().cuda().eval()
                    model.load_state_dict(
                        torch.load(root / paths[1], map_location="cpu", weights_only=False)["model"]
                    )
                    self.backbones[seed] = model
                model = Aggregator("GRUD" if family == "strong_GRUD" else family).cuda().eval()
                model.load_state_dict(
                    torch.load(root / paths[0], map_location="cpu", weights_only=False)["model"]
                )
                self.models[i] = model
            elif family == "pointnet":
                self.models[i] = self.backbones[seed]
            elif family in {"trust", "grud"}:
                model = make_model(family).cuda().eval()
                model.load_state_dict(
                    torch.load(root / paths[0], map_location="cpu", weights_only=False)["model"]
                )
                self.models[i] = model
            elif family == "random_forest":
                with (root / paths[0]).open("rb") as stream:
                    self.models[i] = pickle.load(stream)
        for model in list(self.backbones.values()) + list(self.models.values()):
            if isinstance(model, torch.nn.Module):
                for p in model.parameters():
                    p.requires_grad_(False)

    def rows(self, windows):
        rows = []
        mean, std = np.array(self.norm["mean"], dtype="f4"), np.array(self.norm["std"], dtype="f4")
        for i, features in enumerate(windows):
            f = {k: np.array(v, copy=True) for k, v in features.items()}
            f["spatial"] = np.nan_to_num((f["spatial"] - mean) / std)
            f["spatial"][~f["observation_mask"]] = 0
            rows.append(({k: torch.from_numpy(v) for k, v in f.items()}, 0, 1.0, i))
        return rows

    def predict(self, windows, verify=False):
        rows = self.rows(windows)
        logits = np.empty((25, len(rows), 4), dtype="f8")
        available = np.array([w["observation_mask"].any() for w in windows])
        with torch.inference_mode():
            for offset in range(0, len(rows), 32):
                features, _, _, _ = collate(rows[offset : offset + 32])
                f = {k: v.cuda() for k, v in features.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    encoded = {
                        seed: model.encode_observations(f) for seed, model in self.backbones.items()
                    }
                    for i, row in enumerate(self.manifest):
                        family, seed = row["model"], row["seed"]
                        if family in {"P0", "P1", "P5", "strong_GRUD"}:
                            z = self.models[i](
                                encoded[seed], f["observation_mask"], f["spatial"], f["temporal"]
                            )
                        elif family == "pointnet":
                            backbone = self.backbones[seed]
                            z = backbone.classify(
                                backbone.aggregate(encoded[seed], f["observation_mask"]),
                                f["observation_mask"],
                            )
                            if verify:
                                assert torch.equal(z, backbone(f)), (
                                    "Shared-backbone numerical parity"
                                )
                        elif family in {"trust", "grud"}:
                            z = self.models[i](f)
                        else:
                            continue
                        logits[i, offset : offset + len(z)] = z.float().cpu().numpy()
                torch.cuda.empty_cache()
        x = np.stack([summaries(r[0]) for r in rows])
        for i, row in enumerate(self.manifest):
            if row["model"] == "random_forest":
                rf_logits = np.log(np.maximum(self.models[i].predict_proba(x), 1e-30))
                logits[i] = rf_logits
                assert np.array_equal(logits[i], rf_logits), "RF float64 parity"
            elif row["model"] == "prior":
                logits[i] = np.log(0.25)
        logits[:, ~available] = np.log(0.25)
        assert np.isfinite(logits).all()
        return logits, available
