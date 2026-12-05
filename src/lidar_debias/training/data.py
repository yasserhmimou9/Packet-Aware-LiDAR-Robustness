"""Lossless memory-mapped windows and a shared seven-condition exposure schedule."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from lidar_debias.development.pipeline import stable_seed

FIELDS = ("points", "point_valid", "observation_mask", "spatial", "temporal")


def load_metadata(root, assignments, scope):
    result = []
    for row in sorted(assignments, key=lambda r: (r["role"], r["take"])):
        if row["role"] not in {"train", "validation"}:
            continue
        scope.directory(row["take"])
        folder = Path(root) / "outputs/phase_006/cache" / row["take"]
        meta = json.loads((folder / "index.local.json").read_text())
        meta["folder"] = folder
        meta["arrays"] = {key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in FIELDS}
        meta["diagnostics"] = np.load(folder / "diagnostics.npy", mmap_mode="r")
        result.append(meta)
    return result


def fit_normalizer(metas):
    total = np.zeros(8)
    squares = np.zeros(8)
    counts = np.zeros(8)
    fitted = []
    for meta in metas:
        if meta["role"] != "train":
            continue
        start = meta["conditions"]["clean"]
        end = start + meta["anchors"]
        values = meta["arrays"]["spatial"][start:end]
        valid = meta["arrays"]["observation_mask"][start:end]
        values = values[valid].astype("f8")
        finite = np.isfinite(values)
        total += np.where(finite, values, 0).sum(0)
        squares += np.where(finite, values**2, 0).sum(0)
        counts += finite.sum(0)
        fitted.append(meta["take_index"])
    mean = total / np.maximum(counts, 1)
    std = np.sqrt(np.maximum(squares / np.maximum(counts, 1) - mean**2, 0))
    return dict(
        mean=mean.tolist(),
        std=np.maximum(std, 1e-6).tolist(),
        counts=counts.tolist(),
        fit_role="train",
        fit_condition="clean",
        fit_take_indexes=fitted,
    )


class CachedDataset(Dataset):
    def __init__(self, metas, normalizer, conditions, role, training=False, clean_only=False):
        if training and role != "train":
            raise PermissionError("Validation may not update parameters")
        self.metas = metas
        self.conditions = conditions
        self.training = training
        self.epoch = 0
        self.mean = np.array(normalizer["mean"], dtype="f4")
        self.std = np.array(normalizer["std"], dtype="f4")
        self.entries = []
        self.counts = {
            activity: sum(m["role"] == role and m["activity"] == activity for m in metas)
            for activity in ["standing", "walking", "sitting", "lying"]
        }
        for ti, meta in enumerate(metas):
            if meta["role"] != role:
                continue
            for anchor in range(meta["anchors"]):
                for condition in ["clean"] if clean_only else [None] if training else conditions:
                    self.entries.append((ti, anchor, condition))

    def __len__(self):
        return len(self.entries)

    def resolve(self, index):
        ti, anchor, condition = self.entries[index]
        meta = self.metas[ti]
        if condition is None:
            condition = self.conditions[
                (stable_seed(6060000, meta["take"], anchor) + self.epoch) % len(self.conditions)
            ]
        offset = meta["conditions"][condition] + anchor
        return meta, offset, condition

    def __getitem__(self, index):
        meta, offset, _ = self.resolve(index)
        features = {key: np.array(meta["arrays"][key][offset], copy=True) for key in FIELDS}
        features["spatial"] = np.nan_to_num((features["spatial"] - self.mean) / self.std)
        features["spatial"][~features["observation_mask"]] = 0
        # Sum_i weight_i / N =1,with equal class/take/anchor contribution.
        weight = len(self) / (4 * self.counts[meta["activity"]] * max(1, meta["anchors"]))
        if not self.training:
            weight = 1.0
        return (
            {key: torch.from_numpy(value) for key, value in features.items()},
            meta["label"],
            weight,
            index,
        )


def collate(rows):
    lengths = []
    for features, _, _, _ in rows:
        event = features["observation_mask"] | features["temporal"].abs().any(-1)
        lengths.append(int(torch.nonzero(event)[-1]) + 1 if event.any() else 1)
    steps = max(lengths)

    def padded(value):
        value = value[:steps]
        if len(value) < steps:
            value = torch.cat([value, value.new_zeros((steps - len(value), *value.shape[1:]))], 0)
        return value

    return (
        {key: torch.stack([padded(r[0][key]) for r in rows]) for key in FIELDS},
        torch.tensor([r[1] for r in rows], dtype=torch.long),
        torch.tensor([r[2] for r in rows], dtype=torch.float32),
        torch.tensor([r[3] for r in rows], dtype=torch.long),
    )


def summaries(features):
    """Geometric and temporal RF inputs;no metadata or corruption oracle."""
    points = features["points"].numpy()
    valid = features["point_valid"].numpy()
    present = features["observation_mask"].numpy()
    spatial = features["spatial"].numpy()[present]
    temporal = features["temporal"].numpy()
    event = present | np.any(temporal != 0, axis=1)
    last = int(np.flatnonzero(event)[-1]) + 1 if event.any() else 1
    temporal = temporal[:last]
    valid = valid[:last]
    present = present[:last]
    points = points[:last]
    cloud = points[valid]
    geometry = (
        np.concatenate(
            [np.mean(cloud, 0), np.std(cloud, 0), *np.percentile(cloud, [10, 50, 90], axis=0)]
        )
        if len(cloud)
        else np.zeros(20)
    )
    evidence = (
        np.r_[spatial.mean(0), spatial.std(0), spatial.max(0)] if len(spatial) else np.zeros(24)
    )
    return np.nan_to_num(
        np.r_[
            geometry,
            evidence,
            temporal.mean(0),
            temporal.std(0),
            present.mean(),
            valid.sum(1).mean(),
            valid.sum(1).std(),
        ]
    ).astype("f4")
