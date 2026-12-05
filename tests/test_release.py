"""Release-specific CPU checks; uses synthetic fixture values and approved aggregates only."""

import contextlib
import json
from pathlib import Path

import numpy as np
import torch

from lidar_debias.final_benchmark.inference_r1 import FrozenInference
from release_tools.smoke import run
from release_tools.verify_results import verify

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_synthetic_smoke():
    assert run()["synthetic_only"]


def test_release_primary_all15_and_negative_counter_result():
    result, pairs = verify(ROOT / "results")
    assert result["positive_pairs"] == 15
    assert len(pairs) == 15
    assert result["primary"]["C_minus_B"] > 0


def test_actual_r1_rf_assignment_preserves_float64_on_synthetic_cpu(monkeypatch):
    # Route CUDA tensor plumbing to CPU ONLY in this software test. No neural computation
    # or real checkpoint is used; the actual R1 RF/fallback implementation is executed.
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    model = FrozenInference.__new__(FrozenInference)
    model.norm = {"mean": [0] * 8, "std": [1] * 8}
    model.backbones = {}
    probabilities = np.array(
        [[0.300000000000019, 0.199999999999971, 0.1, 0.40000000000001]], dtype="f8"
    )

    class FixtureRF:
        def predict_proba(self, x):
            return np.repeat(probabilities, len(x), axis=0)

    model.manifest = [{"model": "random_forest", "seed": 1}] + [
        {"model": "prior", "seed": 0} for _ in range(24)
    ]
    model.models = {0: FixtureRF()}
    features = dict(
        points=np.zeros((32, 1024, 4), "f4"),
        point_valid=np.zeros((32, 1024), bool),
        observation_mask=np.zeros(32, bool),
        spatial=np.zeros((32, 8), "f4"),
        temporal=np.zeros((32, 6), "f4"),
    )
    features["observation_mask"][0] = True
    features["point_valid"][0, :8] = True
    actual, _ = model.predict([features])
    assert actual.dtype == np.dtype("f8")
    assert np.array_equal(actual[0], np.log(probabilities))
    assert not np.array_equal(actual[0], actual[0].astype("f4").astype("f8"))
    features["observation_mask"][:] = False
    fallback, available = model.predict([features])
    assert not available.any() and np.array_equal(fallback, np.full((25, 1, 4), np.log(0.25)))


def test_configuration_and_citation_metadata():
    import yaml

    config = yaml.safe_load((ROOT / "configs/phase_009.yaml").read_text())
    assert config["horizon_ms"] == 2000 and config["conditions"]["seed_domains"] == list(
        range(8090101, 8090106)
    )
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert citation["license"] == "MIT"
    assert citation["cff-version"] == "1.2.0" and citation["version"] == "1.0.0"
    assert [a["family-names"] for a in citation["authors"]] == ["Hmimou", "Ameur", "Tabaa"]
    assert not any(k in citation for k in ["doi", "date-released", "repository-code"])
    assert (
        json.loads((ROOT / "results/manifests/SCIENTIFIC_GATES.json").read_text())["counts"][
            "takes"
        ]
        == 32
    )
