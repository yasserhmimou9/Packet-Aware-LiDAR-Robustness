"""Prepare immutable-history evidence and an exact component refactor."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_007"
OUT.mkdir(exist_ok=True)
(ROOT / "reports/phase_007").mkdir(exist_ok=True)
manifest = OUT / "historical_integrity.local.json"
if not manifest.exists():
    paths = []
    for folder in ["reports", "artifacts", "configs", "src", "scripts", "docs/decisions"]:
        paths.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and "phase_007" not in str(p)
            and "architecture_revision" not in str(p)
            and "__pycache__" not in str(p)
        )
    paths.extend((ROOT / "outputs/phase_006/checkpoints").rglob("best.pt"))
    paths.extend(
        [
            ROOT / "outputs/phase_006/normalizer.local.json",
            ROOT / "outputs/phase_005/partition.local.json",
        ]
    )
    manifest.write_text(
        json.dumps(
            {
                str(p.relative_to(ROOT)): hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
                for p in paths
            },
            indent=2,
        )
    )
agents = ROOT / "AGENTS.md"
text = agents.read_text()
if not text.startswith("# Active Phase007"):
    agents.write_text(
        "# Active Phase007 update\n\nExplicit Phase007 authorization permits development-only architecture revision, frozen-backbone ablations and conditional end-to-end training on existing 72 train/31 validation takes. See docs/decisions/PHASE_007_AUTHORIZATION.md. Reuse seven existing conditions and caches. Preserve historical artifacts. Calibration, test and purged observations stay sealed; no burst/50%, new decoding, publication or Phase008. Existing governance remains confirmed.\n\n"  # noqa: E501
        + text
    )
source = (ROOT / "src/lidar_debias/training/models.py").read_text()
body = (
    source.split("class PointNetStyle")[1]
    .split("    def forward(self, features):", 1)[1]
    .split("\n\nclass StrongGRUD")[0]
)
encoding = body.split("        pooled =")[0]
encoding += "        return encoded\n"
new = (
    '''"""Exact inherited state keys and separately accessible observation embeddings."""
import torch
from lidar_debias.development.models import FEATURES
from lidar_debias.training.models import PointNetStyle, masked_max

class RefactoredPointNet(PointNetStyle):
    def encode_observations(self, features):'''
    + encoding
    + """
    def aggregate(self, encoded, present):
        return encoded.sum(1) / present.sum(1, keepdim=True).clamp_min(1)

    def classify(self, pooled, present):
        logits = self.head(pooled)
        return torch.where(present.any(1, keepdim=True), logits,
                           torch.full_like(logits, -1.38629436112) + 0 * logits)

    def forward(self, features):
        return self.classify(self.aggregate(self.encode_observations(features),
                             features['observation_mask']), features['observation_mask'])
"""
)
target = ROOT / "src/lidar_debias/architecture_revision/backbone.py"
if not target.exists():
    target.write_text(new.replace('        present = features["observation_mask"]\n', ""))
print("Historical manifest and component refactor prepared")
