"""From-scratch development baselines;PointNet-style adaptations are explicit."""

import torch
from torch import nn
from torch.nn import functional as F

from lidar_debias.development.models import FEATURES, SmokeModel


class QualityModel(SmokeModel):
    """Matched information/capacity temporal attention,without explicit hidden decay."""

    def __init__(self):
        super().__init__("trust")
        del self.decay
        del self.age_decay

    def forward(self, features):
        if set(features) != FEATURES:
            raise ValueError("Forbidden feature")
        present = features["observation_mask"]
        temporal = features["temporal"]
        embeddings = self.encoder(features["points"], features["point_valid"])
        hidden = embeddings.new_zeros((len(embeddings), 128))
        states = []
        for i in range(embeddings.shape[1]):
            candidate = self.cell(embeddings[:, i] + self.time_embedding(temporal[:, i]), hidden)
            hidden = torch.where(present[:, i : i + 1], candidate, hidden)
            states.append(hidden)
        states = torch.stack(states, 1)
        scores = self.attention(states).squeeze(-1) + self.quality(
            torch.cat([features["spatial"], temporal], -1)
        ).squeeze(-1)
        weights = scores.masked_fill(~present, torch.finfo(scores.dtype).min).softmax(1) * present
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
        logits = self.classifier((states * weights.unsqueeze(-1)).sum(1))
        return torch.where(
            present.any(1, keepdim=True), logits, self.prior.log()[None] + 0 * logits
        )


class MaskedLayer(nn.Module):
    def __init__(self, indim, outdim):
        super().__init__()
        self.linear = nn.Linear(indim, outdim)
        self.bn = nn.BatchNorm1d(outdim)

    def forward(self, x, valid):
        y = self.linear(x)
        if bool(valid.all()) and (valid.numel() > 1 or not self.training):
            return F.relu(self.bn(y.reshape(-1, y.shape[-1]))).reshape_as(y)
        selected = y[valid]
        if len(selected) > 1 or not self.training:
            selected = self.bn(selected)
        elif len(selected):
            selected = F.batch_norm(
                selected,
                self.bn.running_mean,
                self.bn.running_var,
                self.bn.weight,
                self.bn.bias,
                False,
            )
        output = torch.zeros_like(y)
        output[valid] = F.relu(selected)
        return output


def masked_max(x, valid):
    result = x.masked_fill(~valid[..., None], torch.finfo(x.dtype).min).max(-2).values
    return torch.where(valid.any(-1, keepdim=True), result, torch.zeros_like(result))


class SafeBatchNorm(nn.BatchNorm1d):
    """Canonical FC BatchNorm with a defined training singleton fallback."""

    def forward(self, x):
        if self.training and len(x) == 1:
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias, False
            )
        return super().forward(x)


class Transform(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.layers = nn.ModuleList(
            [MaskedLayer(k, 64), MaskedLayer(64, 128), MaskedLayer(128, 1024)]
        )
        self.fc = nn.Sequential(
            nn.Linear(1024, 512),
            SafeBatchNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            SafeBatchNorm(256),
            nn.ReLU(),
        )
        self.output = nn.Linear(256, k * k)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, valid):
        for layer in self.layers:
            x = layer(x, valid)
        transform = self.output(self.fc(masked_max(x, valid))).reshape(-1, self.k, self.k)
        return transform + torch.eye(self.k, device=x.device, dtype=transform.dtype)


class PointNetStyle(nn.Module):
    """XYZ TNet,64-feature TNet,max pooling,4-input channels and temporal mean."""

    def __init__(self):
        super().__init__()
        self.xyz_transform = Transform(3)
        self.feature_transform = Transform(64)
        self.initial = nn.ModuleList([MaskedLayer(4, 64), MaskedLayer(64, 64)])
        self.final = nn.ModuleList(
            [MaskedLayer(64, 64), MaskedLayer(64, 128), MaskedLayer(128, 1024)]
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            SafeBatchNorm(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            SafeBatchNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4),
        )
        self.regularization = torch.tensor(0.0)

    def forward(self, features):
        if set(features) != FEATURES:
            raise ValueError("Forbidden feature")
        points = features["points"]
        valid = features["point_valid"]
        present = features["observation_mask"]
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
        pooled = encoded.sum(1) / present.sum(1, keepdim=True).clamp_min(1)
        logits = self.head(pooled)
        return torch.where(
            present.any(1, keepdim=True),
            logits,
            torch.full_like(logits, -1.38629436112) + 0 * logits,
        )


class StrongGRUD(SmokeModel):
    """Trainable positive initial decay avoids the zero-ReLU dead initialization."""

    def __init__(self):
        super().__init__("grud")
        nn.init.constant_(self.input_decay_weight, 0.01)
        nn.init.constant_(self.input_decay_bias, 0.01)


def make_model(family):
    if family == "quality":
        return QualityModel()
    if family == "pointnet":
        return PointNetStyle()
    if family == "grud":
        return StrongGRUD()
    return SmokeModel(family)
