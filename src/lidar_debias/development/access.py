"""Explicit selected-training-only access gate;metadata partition checks may see IDs."""

import hashlib
import json
from pathlib import Path


class TrainingScope:
    def __init__(self, root, partition, selected, governance_confirmed):
        self.root = Path(root).resolve()
        self.partition = partition
        self.selected = set(selected)
        self.confirmed = governance_confirmed
        if len(self.selected) > 12:
            raise ValueError("Maximum12 takes")
        if any(partition.get(t) != "train" for t in self.selected):
            raise PermissionError("Selected non-training take")

    def directory(self, take):
        if not self.confirmed:
            raise PermissionError("BLOCKED_GOVERNANCE")
        if take not in self.selected or self.partition.get(take) != "train":
            raise PermissionError("SEALED_OR_OUTSIDE_DEVELOPMENT_SELECTION")
        path = (self.root / "data/raw/WorkLiDAR-201" / take).resolve()
        if not path.is_relative_to(self.root / "data/raw/WorkLiDAR-201"):
            raise PermissionError("Path escape")
        return path


def canonical_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
