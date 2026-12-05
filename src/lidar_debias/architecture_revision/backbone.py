"""Exact inherited state keys and separately accessible observation embeddings."""

import torch

from lidar_debias.development.models import FEATURES
from lidar_debias.training.models import PointNetStyle, masked_max


class RefactoredPointNet(PointNetStyle):
    def encode_observations(self, features):
        if set(features) != FEATURES:
            raise ValueError("Forbidden feature")
        points = features["points"]
        valid = features["point_valid"]
        batch, steps, n, _ = points.shape
        points = points.reshape(batch * steps, n, 4)
        valid = valid.reshape(batch * steps, n)
        active = valid.any(-1)
        encoded = points.new_zeros((batch * steps, 1024))
        if active.any():
            x = points[active]
            v = valid[active]
            transform = self.xyz_transform(x[..., :3], v)
            x = torch.cat([torch.bmm(x[..., :3], transform), x[..., 3:]], -1)
            for layer in self.initial:
                x = layer(x, v)
            transform = self.feature_transform(x, v)
            x = torch.bmm(x, transform)
            if self.training:
                identity = torch.eye(64, device=x.device)
                self.regularization = (
                    0.0005
                    * ((transform.float() @ transform.float().transpose(1, 2) - identity) ** 2)
                    .sum((1, 2))
                    .mean()
                )
            for layer in self.final:
                x = layer(x, v)
            encoded[active] = masked_max(x, v).to(encoded.dtype)
        else:
            self.regularization = points.sum() * 0
        encoded = encoded.reshape(batch, steps, 1024)
        return encoded

    def aggregate(self, encoded, present):
        return encoded.sum(1) / present.sum(1, keepdim=True).clamp_min(1)

    def classify(self, pooled, present):
        logits = self.head(pooled)
        return torch.where(
            present.any(1, keepdim=True),
            logits,
            torch.full_like(logits, -1.38629436112) + 0 * logits,
        )

    def forward(self, features):
        return self.classify(
            self.aggregate(self.encode_observations(features), features["observation_mask"]),
            features["observation_mask"],
        )
