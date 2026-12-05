"""Training-only resource probe while the remaining validation cache is built."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import shutil
import time

import torch
import yaml
from run_phase_006 import OUT, ROOT, benchmark, read, write

from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.reproducibility import code_version, sha256_file
from lidar_debias.training.access import DevelopmentScope
from lidar_debias.training.data import CachedDataset, fit_normalizer, load_metadata


def main():
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT / "configs/phase_006.yaml").read_text())
    assignments = read(ROOT / cfg["partition_source"])
    scope = DevelopmentScope(ROOT, assignments)
    metas = load_metadata(ROOT, [r for r in assignments if r["role"] == "train"], scope)
    assert len(metas) == 72
    normalizer = fit_normalizer(metas)
    train = CachedDataset(metas, normalizer, cfg["conditions"], "train", True)
    gate = dict(
        config_sha256=sha256_file(ROOT / "configs/phase_006.yaml"),
        source=code_version(ROOT),
        training_takes=72,
        training_anchors=len(train),
        normalizer=normalizer,
        roles=scope.audit(),
        note=(
            "CPU-only validation cache construction may overlap this probe;weights discarded. "
            "No validation recognition outcome used."
        ),
    )
    write(OUT / "resource_benchmark_gate.json", gate)
    for name, expected in gate["source"]["source_file_sha256"].items():
        target = OUT / "resource_source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
        assert sha256_file(target) == expected
    benchmark(train, cfg)
    write(
        OUT / "resource_benchmark_complete.json",
        dict(roles=scope.audit(), time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
    )


if __name__ == "__main__":
    with deny_network():
        main()
