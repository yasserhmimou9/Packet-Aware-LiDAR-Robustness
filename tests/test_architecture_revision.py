"""Mechanism, masks and checkpoint compatibility tests for Phase007."""

import pytest
import torch

from lidar_debias.architecture_revision.backbone import RefactoredPointNet
from lidar_debias.architecture_revision.models import Aggregator
from lidar_debias.training.models import PointNetStyle


def test_backbone_exact_component_parity():
    torch.manual_seed(7)
    old = PointNetStyle().eval()
    new = RefactoredPointNet().eval()
    new.load_state_dict(old.state_dict(), strict=True)
    features = {
        "points": torch.randn(2, 3, 8, 4),
        "point_valid": torch.ones(2, 3, 8, dtype=torch.bool),
        "observation_mask": torch.ones(2, 3, dtype=torch.bool),
        "spatial": torch.zeros(2, 3, 8),
        "temporal": torch.zeros(2, 3, 6),
    }
    with torch.inference_mode():
        assert torch.equal(old(features), new(features))


@pytest.mark.parametrize("family", ["P0", "P1", "P2", "P3", "P4", "P5", "GRUD"])
def test_empty_and_padding_invariance(family):
    torch.manual_seed(9)
    model = Aggregator(family).eval()
    h = torch.randn(2, 3, 1024)
    mask = torch.tensor([[True, False, True], [False, False, False]])
    q, v = torch.zeros(2, 3, 8), torch.zeros(2, 3, 6)
    with torch.inference_mode():
        logits = model(h, mask, q, v)
        padded = model(
            torch.cat([h, h.new_zeros(2, 2, 1024)], 1),
            torch.cat([mask, mask.new_zeros(2, 2)], 1),
            torch.cat([q, q.new_zeros(2, 2, 8)], 1),
            torch.cat([v, v.new_zeros(2, 2, 6)], 1),
        )
        assert torch.allclose(logits, padded, atol=1e-6)
        assert torch.allclose(logits[1].softmax(-1), torch.full((4,), 0.25))


def test_zero_gate_recovers_mean_and_identical_initial_heads():
    torch.manual_seed(4)
    mean = Aggregator("P0").eval()
    torch.manual_seed(4)
    residual = Aggregator("P5").eval()
    for key, value in mean.head.state_dict().items():
        assert torch.equal(value, residual.head.state_dict()[key])
    residual.gate.data.zero_()
    h, m = torch.randn(3, 5, 1024), torch.ones(3, 5, dtype=torch.bool)
    q, v = torch.randn(3, 5, 8), torch.randn(3, 5, 6)
    assert torch.equal(mean.aggregate(h, m, q, v), residual.aggregate(h, m, q, v))
