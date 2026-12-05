"""Same geometric information, common freshly initialized classification head."""

import torch
from torch import nn
from torch.nn import functional as F

from lidar_debias.training.models import SafeBatchNorm


class Aggregator(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.family = family
        # Construct first: identical head weights at the same paired seed.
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
        if family in {"P1", "P2", "P3", "P4", "P5"}:
            extra = {"P1": 0, "P2": 8, "P3": 6, "P4": 14, "P5": 14}[family]
            self.scorer = nn.Sequential(nn.Linear(1024 + extra, 64), nn.Tanh(), nn.Linear(64, 1))
        if family == "P5":
            self.gate = nn.Parameter(torch.tensor(0.01))
            self.elapsed = nn.Parameter(torch.tensor(0.001))
            self.age = nn.Parameter(torch.tensor(0.001))
        if family == "GRUD":
            self.input_decay = nn.Parameter(torch.full((1024,), 0.01))
            self.hidden_decay = nn.Linear(1, 128)
            self.cell = nn.GRUCell(2048, 128)
            self.project = nn.Linear(128, 1024)
            self.register_buffer("embedding_mean", torch.zeros(1024))

    def aggregate(self, h, mask, q, v):
        mean = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        if self.family == "P0":
            return mean
        if self.family == "GRUD":
            state = h.new_zeros((len(h), 128))
            last = self.embedding_mean[None].expand(len(h), -1)
            for i in range(h.shape[1]):
                delta = torch.expm1(v[:, i, :1]).clamp(0, 10)
                gamma = torch.exp(-F.relu(self.input_decay) * delta)
                current = torch.where(
                    mask[:, i, None], h[:, i], gamma * last + (1 - gamma) * self.embedding_mean
                )
                candidate = self.cell(
                    torch.cat([current, mask[:, i, None].expand(-1, 1024)], -1),
                    state * torch.exp(-F.relu(self.hidden_decay(delta))),
                )
                event = mask[:, i] | v[:, i].abs().any(-1)
                state = torch.where(event[:, None], candidate, state)
                last = torch.where(mask[:, i, None], h[:, i], last)
            return self.project(state)
        parts = [h]
        if self.family in {"P2", "P4", "P5"}:
            parts.append(q)
        if self.family in {"P3", "P4", "P5"}:
            parts.append(v)
        scores = self.scorer(torch.cat(parts, -1)).squeeze(-1)
        if self.family == "P5":
            scores = (
                scores - self.elapsed.clamp(0, 10) * v[..., 0] - self.age.clamp(0, 10) * v[..., 4]
            )
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(1) * mask
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
        evidence = (h * weights[..., None]).sum(1)
        return mean + self.gate.clamp(0, 1) * (evidence - mean) if self.family == "P5" else evidence

    def forward(self, h, mask, q, v):
        logits = self.head(self.aggregate(h, mask, q, v))
        return torch.where(
            mask.any(1, keepdim=True), logits, torch.full_like(logits, -1.38629436112) + 0 * logits
        )

    def project_parameters(self):
        if self.family == "P5":
            with torch.no_grad():
                self.gate.clamp_(0, 1)
                self.elapsed.clamp_(0, 10)
                self.age.clamp_(0, 10)
