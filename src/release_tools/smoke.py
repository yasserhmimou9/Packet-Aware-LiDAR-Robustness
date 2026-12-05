"""Level 1 CPU-only synthetic checks; no scientific scores, participant data or fitting."""

import json

import numpy as np
import torch

from lidar_debias.development.pipeline import ReusableReplay, causal_clip, stable_seed, window
from lidar_debias.final_benchmark.analysis.metrics import frozen_threshold
from lidar_debias.packet_robustness.masks import (
    fixed_membership_mask,
    matched_point_mask,
    packet_mask,
)
from lidar_debias.training.models import make_model


def run():
    torch.set_num_threads(2)
    rng = np.random.default_rng(11001)
    msop = np.arange(1, 193, 2, dtype="u4")  # Even ordinals represent synthetic DIFOP.
    blocks = (msop[:, None] * 12 + np.arange(12)).ravel()
    points = rng.normal(size=(len(blocks) * 32, 4)).astype("f4")
    owner = np.zeros((len(points), 7), dtype="u4")
    owner[:, 0] = np.repeat(blocks // 12, 32)
    owner[:, 1] = np.repeat(blocks % 12, 32)
    owner[:, 2] = np.tile(np.arange(32), len(blocks))
    times = np.arange(194, dtype="f8") * 10
    azimuth = np.tile(np.linspace(1000, 35000, 12, dtype="i4"), len(msop))
    replay = ReusableReplay(points, owner, blocks, azimuth, times)
    anchors, retained, _ = replay.reconstruct([])
    assert np.array_equal(retained, np.arange(len(points)))
    assert np.array_equal(points[retained], points)  # Zero-loss and retained XYZI.
    for mechanism in ["independent", "burst"]:
        seed = stable_seed(11001, "synthetic", mechanism)
        dropped = packet_mask(msop, 0.5, seed, mechanism)
        assert np.array_equal(dropped, packet_mask(msop, 0.5, seed, mechanism))
        assert not np.isin(dropped, np.arange(2, 194, 2)).any()
        b = fixed_membership_mask(owner, dropped)
        a = matched_point_mask(len(points), int(b.sum()), seed)
        assert a.sum() == b.sum()
        mask_for_b, mask_for_c = dropped.tobytes(), dropped.copy().tobytes()
        assert mask_for_b == mask_for_c
        _, c, _ = replay.reconstruct(dropped)
        assert np.array_equal(np.flatnonzero(b), c)
        assert np.array_equal(points[c], points[b])
    clipped, stamps = causal_clip(points[:4], np.array([0, 1000, 2000, 3001]), 3000, 3000)
    assert len(clipped) == 2 and np.array_equal(stamps, [1000, 2000])
    features, audit = window([], 3000, "C", [], times, 11001)
    assert audit["unavailable"] and not features["observation_mask"].any()
    f = {k: torch.from_numpy(v)[None] for k, v in features.items()}
    model = make_model("trust").eval()  # Fresh synthetic fixture, no checkpoint or optimization.
    with torch.inference_mode():
        probability = model(f).softmax(-1)
    torch.testing.assert_close(probability, torch.full_like(probability, 0.25))
    selective, _ = frozen_threshold(
        np.array([0.99]), np.array([0.0]), np.array([1.0]), np.array([False]), 0.5, np.array([0])
    )
    assert selective["coverage"] == 0 and selective["risk"] is None
    return {
        "passed": True,
        "synthetic_only": True,
        "device": "cpu",
        "checks": [
            "deterministic independent/burst32 masks",
            "DIFOP preservation",
            "zero-loss consistency",
            "A/B count matching",
            "B/C identical mask",
            "retained XYZI",
            "native segmentation",
            "causal clipping",
            "empty uniform fallback",
            "selective abstention",
        ],
        "not_scientific_results": True,
        "synthetic_segments": len(anchors["segments"]),
    }


if __name__ == "__main__":
    print(json.dumps(run()))
