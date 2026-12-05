"""Configuration, provenance, random state and logging helpers."""

import hashlib
import json
import logging
import os
import random
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    required = {"project", "phase", "seed", "deterministic", "dataset_root", "output_root"}
    if missing := required - config.keys():
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if type(config["deterministic"]) is not bool:
        raise ValueError("deterministic must be a boolean")
    for key in ("project", "phase", "dataset_root", "output_root"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    config_hash(config)  # Reject values that cannot be represented canonically in JSON.
    return config


def initialize_seed(seed: int, deterministic: bool = True) -> dict:
    """Seed generators; deterministic kernels may raise rather than silently vary.

    PYTHONHASHSEED must be set before process startup; this function cannot change
    the running interpreter's hash seed. Call before creating CUDA contexts.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    return {
        "seed": seed,
        "deterministic_algorithms": deterministic,
        "pythonhashseed_at_startup": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cross_platform_bitwise_identity_guaranteed": False,
    }


def code_version(root: str | Path) -> dict:
    root = Path(root)
    paths = [root / name for name in ("pyproject.toml", "uv.lock", "AGENTS.md")]
    for directory in ("src", "scripts", "tests", "configs"):
        paths.extend(
            path
            for path in (root / directory).rglob("*")
            if path.is_file()
            and path.suffix in {".py", ".toml", ".yaml", ".yml"}
            and "__pycache__" not in path.parts
        )
    source_files = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(set(paths))
        if path.is_file()
    }
    snapshot = {
        "source_snapshot_sha256": config_hash(source_files),
        "source_file_sha256": source_files,
    }

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )

    try:
        head = git("rev-parse", "HEAD")
        status = git("status", "--porcelain")
    except FileNotFoundError:
        return {**snapshot, "commit": None, "dirty": None, "reason": "git unavailable"}
    return {
        **snapshot,
        "commit": head.stdout.strip() if head.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "reason": None if head.returncode == 0 else "no Git commit available",
    }


def create_run_directory(root: str | Path, config: dict, repository: str | Path) -> Path:
    """Create provenance only. This does not authorize or start a scientific experiment."""
    manifest = config.get("input_manifest")
    input_hash = None
    if manifest:
        path = Path(repository) / manifest
        if not path.is_file():
            raise FileNotFoundError(f"Input manifest does not exist: {path}")
        input_hash = sha256_file(path)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run = Path(root) / f"{timestamp}_{config_hash(config)[:12]}_{uuid.uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "config_sha256": config_hash(config),
        "code": code_version(repository),
        "seed": config["seed"],
        "input_manifest": config.get("input_manifest"),
    }
    if input_hash:
        metadata["input_manifest_sha256"] = input_hash
    (run / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return run


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp_utc": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(stream=None) -> logging.Logger:
    logger = logging.getLogger("lidar_debias")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger
