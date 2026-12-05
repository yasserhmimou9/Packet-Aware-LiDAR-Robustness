"""Compact causal smoke models,initialized from scratch;no pretrained weights."""

import torch
from torch import nn

FEATURES = {"points", "point_valid", "observation_mask", "spatial", "temporal"}


class PointEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
        )
        self.projection = nn.Linear(256, 128)

    def forward(self, points, valid):
        values = self.mlp(points)
        pooled = (
            values.masked_fill(~valid.unsqueeze(-1), torch.finfo(values.dtype).min)
            .max(dim=-2)
            .values
        )
        pooled = torch.where(valid.any(-1, keepdim=True), pooled, torch.zeros_like(pooled))
        return self.projection(pooled) * valid.any(-1, keepdim=True)


class SmokeModel(nn.Module):
    def __init__(self, family, prior=None):
        super().__init__()
        if family not in {"pool", "gru", "grud", "trust"}:
            raise ValueError("Unknown family")
        self.family = family
        self.encoder = PointEncoder()
        self.classifier = nn.Linear(128, 4)
        self.register_buffer(
            "prior", torch.tensor(prior if prior is not None else [0.25] * 4, dtype=torch.float32)
        )
        self.register_buffer("embedding_mean", torch.zeros(128))
        if family in {"gru", "trust"}:
            self.cell = nn.GRUCell(128, 128)
        if family == "grud":
            self.cell = nn.GRUCell(256, 128)
            self.input_decay_weight = nn.Parameter(torch.zeros(128))
            self.input_decay_bias = nn.Parameter(torch.zeros(128))
            self.hidden_decay = nn.Linear(128, 128)
        if family == "trust":
            self.decay = nn.Parameter(torch.zeros(128))
            self.time_embedding = nn.Linear(6, 128)
            self.quality = nn.Sequential(nn.Linear(14, 32), nn.ReLU(), nn.Linear(32, 1))
            self.attention = nn.Linear(128, 1)
            self.age_decay = nn.Parameter(torch.zeros(()))

    def forward(self, features):
        if set(features) != FEATURES:
            raise ValueError("Forbidden or missing feature fields")
        points = features["points"]
        valid = features["point_valid"]
        present = features["observation_mask"]
        temporal = features["temporal"]
        spatial = features["spatial"]
        e = self.encoder(points, valid)
        e = e * present.unsqueeze(-1)
        available = present.any(1)
        if self.family == "pool":
            pooled = e.sum(1) / present.sum(1, keepdim=True).clamp_min(1)
        else:
            hidden = torch.zeros((len(e), 128), device=e.device, dtype=e.dtype)
            previous = torch.zeros_like(hidden)
            states = []
            elapsed = torch.zeros((len(e), 1), device=e.device, dtype=e.dtype)
            for i in range(e.shape[1]):
                mask = present[:, i : i + 1]
                delta = temporal[:, i, 0:1].expm1().clamp_min(0)
                if self.family == "grud":
                    elapsed = elapsed + delta
                    d = elapsed.expand(-1, 128)
                    gx = torch.exp(-torch.relu(self.input_decay_weight * d + self.input_decay_bias))
                    gh = torch.exp(-torch.relu(self.hidden_decay(d)))
                    imputed = torch.where(
                        mask, e[:, i], gx * previous + (1 - gx) * self.embedding_mean
                    )
                    updated = self.cell(
                        torch.cat([imputed, mask.expand(-1, 128).to(e.dtype)], -1), gh * hidden
                    )
                    event = (temporal[:, i].abs().sum(-1, keepdim=True) > 0) | mask
                    hidden = torch.where(event, updated, hidden)
                    previous = torch.where(mask, e[:, i], previous)
                    elapsed = torch.where(mask, torch.zeros_like(elapsed), elapsed)
                else:
                    state = hidden
                    current = e[:, i]
                    if self.family == "trust":
                        state = state * torch.exp(-torch.nn.functional.softplus(self.decay) * delta)
                        current = current + self.time_embedding(temporal[:, i])
                    updated = self.cell(current, state)
                    hidden = torch.where(mask, updated, state)
                states.append(hidden)
            if self.family == "trust":
                states = torch.stack(states, 1)
                score = self.attention(states).squeeze(-1) + self.quality(
                    torch.cat([spatial, temporal], -1)
                ).squeeze(-1)
                score = score - torch.nn.functional.softplus(self.age_decay) * temporal[:, :, 4]
                score = score.masked_fill(~present, torch.finfo(score.dtype).min)
                weights = score.softmax(1) * present
                weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
                pooled = (states * weights.unsqueeze(-1)).sum(1)
            else:
                pooled = hidden
        logits = self.classifier(pooled)
        fallback = self.prior.clamp_min(1e-12).log().unsqueeze(0) + 0 * logits
        return torch.where(available.unsqueeze(-1), logits, fallback)


def parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
