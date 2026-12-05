import io
import json
import logging
import random

import numpy as np
import pytest
import torch

from lidar_debias.reproducibility import (
    code_version,
    config_hash,
    configure_logging,
    create_run_directory,
    initialize_seed,
    load_config,
    sha256_file,
)


@pytest.fixture
def config():
    return {
        "project": "test",
        "phase": "000",
        "seed": 42,
        "deterministic": True,
        "dataset_root": "data/raw/test",
        "output_root": "experiments",
    }


def test_sha256_known_vector_and_changed_content(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    path.write_bytes(b"abd")
    assert sha256_file(path) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_canonical_config_hash(config):
    assert config_hash(config) == config_hash(dict(reversed(list(config.items()))))
    assert config_hash(config) != config_hash({**config, "seed": 43})
    with pytest.raises(ValueError):
        config_hash({"x": float("nan")})


def test_config_load_and_reject_unsafe_yaml(tmp_path, config):
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert load_config(path) == config
    path.write_text("!!python/object/apply:os.system ['echo unsafe']", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_config(path)


@pytest.mark.parametrize("payload", ["[]", "{}", "seed: true", "seed: -1"])
def test_invalid_config(tmp_path, payload):
    path = tmp_path / "config.yaml"
    path.write_text(payload)
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize("value", [-1, 2**32, True, 1.5])
def test_seed_validation(value):
    with pytest.raises(ValueError):
        initialize_seed(value)


def test_seed_repeatability_cpu():
    def sample():
        initialize_seed(42)
        return random.random(), np.random.rand(4), torch.rand(4)

    first, second = sample(), sample()
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    assert torch.equal(first[2], second[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_seed_repeatability_cuda():
    initialize_seed(42)
    first = torch.rand(16, device="cuda")
    initialize_seed(42)
    second = torch.rand(16, device="cuda")
    assert torch.equal(first, second)
    assert (first + 1).isfinite().all().item()


def test_run_provenance_and_no_collision(tmp_path, config):
    manifest = tmp_path / "inputs.txt"
    manifest.write_text("test input checksum manifest")
    config["input_manifest"] = "inputs.txt"
    first = create_run_directory(tmp_path / "runs", config, tmp_path)
    second = create_run_directory(tmp_path / "runs", config, tmp_path)
    assert first != second
    saved = json.loads((first / "provenance.json").read_text())
    assert saved["config"] == config
    assert saved["config_sha256"] == config_hash(config)
    assert saved["input_manifest_sha256"] == sha256_file(manifest)
    assert saved["code"]["commit"] is None


def test_missing_input_manifest_refused(tmp_path, config):
    config["input_manifest"] = "missing.txt"
    with pytest.raises(FileNotFoundError):
        create_run_directory(tmp_path / "runs", config, tmp_path)


def test_logging_is_json_and_not_duplicated():
    stream = io.StringIO()
    configure_logging(stream)
    logger = configure_logging(stream)
    logger.info("seed=%s", 42)
    records = stream.getvalue().splitlines()
    assert len(records) == 1
    assert json.loads(records[0])["message"] == "seed=42"
    assert json.loads(records[0])["level"] == "INFO"
    assert logging.getLogger("lidar_debias").propagate is False


def test_no_git_commit_is_explicit(tmp_path):
    result = code_version(tmp_path)
    assert result["commit"] is None
    assert result["reason"] is not None


def test_source_snapshot_tracks_uncommitted_changes(tmp_path):
    source = tmp_path / "src/test.py"
    source.parent.mkdir()
    source.write_text("x = 1\n")
    first = code_version(tmp_path)
    source.write_text("x = 2\n")
    second = code_version(tmp_path)
    assert first["source_snapshot_sha256"] != second["source_snapshot_sha256"]
    assert second["source_file_sha256"]["src/test.py"] == sha256_file(source)
