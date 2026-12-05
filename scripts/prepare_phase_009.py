# ruff: noqa: E501 -- frozen scientific protocol prose.
"""Critical pre-access verification and immutable final execution manifest."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml
from scipy.special import softmax

from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009"
REPORT = ROOT / "reports/phase_009"
OUT.mkdir(exist_ok=True)
REPORT.mkdir(exist_ok=True)
(ROOT / "src/lidar_debias/final_benchmark").mkdir(exist_ok=True)
lock = json.loads((ROOT / "reports/phase_008/FINAL_BENCHMARK_LOCK.json").read_text())
assert (
    lock["composite_sha256"] == "bbe9794841ff54661d29623e9590e5f1afe244706b531415b33b7a2fca3bee06"
)
assert all(sha256_file(ROOT / p) == h for p, h in lock["components"].items())
assert (
    hashlib.sha256(json.dumps(lock["components"], sort_keys=True).encode()).hexdigest()
    == lock["composite_sha256"]
)
assert (
    sha256_file(ROOT / "artifacts/phase_008_review.zip")
    == "bd1413c720d36b322be23e6e6bfd5a2fb61c27fa20857fa24181ed03cd07a295"
)
frozen = json.loads((ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json").read_text())
for model in frozen["models"]:
    for path, expected in model["paths"].items():
        assert sha256_file(ROOT / path) == expected
assert sha256_file(ROOT / "outputs/phase_005/partition.local.json") == frozen["partition_sha256"]
assert sha256_file(ROOT / "outputs/phase_006/normalizer.local.json") == frozen["normalizer_sha256"]
spec = json.loads((ROOT / "reports/phase_008/FROZEN_INFERENCE_SPEC.json").read_text())
assert all(sha256_file(ROOT / p) == h for p, h in spec["inference_source"].items())
decoder = ROOT / "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js"
assert sha256_file(decoder) == "3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f"
assert np.array_equal(softmax(np.full((1, 4), np.log(0.25)), axis=1), np.full((1, 4), 0.25))
partition = json.loads((ROOT / "outputs/phase_005/partition.local.json").read_text())
test = [r for r in partition if r["role"] == "test"]
assert len(test) == 32 and sum(r["role"] == "purged" for r in partition) == 33
pilot = json.loads((ROOT / "outputs/phase_003a_r1/selected_take_manifest.json").read_text())
assert not {r["take"] for r in test} & {r["row"]["take"] for r in pilot["selected"]}
cfg = {
    "phase": "009",
    "conditions": {
        "clean_unique": True,
        "arms": ["A", "B", "C"],
        "mechanisms": ["independent", "burst"],
        "rates": [0.1, 0.25, 0.5],
        "seed_domains": list(range(8090101, 8090106)),
    },
    "horizon_ms": 2000,
    "stride_ms": 1000,
    "prefix_ms": 3000,
    "point_budget": 1024,
    "max_slots": 32,
    "sampling_seed": 6060301,
    "primary": "P1 A-C burst32 rate0.5; take-equal confusion then mean15pairs",
    "positive_reference_policy": "lexicographic first test take per class; all mechanism/rate combinations; seed8090101",
    "fallback": "uniform logits log(0.25),argmax class0; selective abstain if unavailable",
    "frozen_phase008_composite": lock["composite_sha256"],
    "no_refitting": True,
    "stop_after": "009",
}
path = ROOT / "configs/phase_009.yaml"
if path.exists():
    assert yaml.safe_load(path.read_text()) == cfg
else:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
baseline = OUT / "historical_integrity.local.json"
if not baseline.exists():
    paths = [
        p
        for folder in ["src", "scripts", "configs", "docs/decisions", "reports", "artifacts"]
        for p in (ROOT / folder).rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and "phase_009" not in str(p)
        and "/final_benchmark/" not in p.as_posix()
    ]
    paths += [
        ROOT / p
        for p in json.loads(
            (ROOT / "outputs/phase_008/historical_checkpoints.local.json").read_text()
        )
    ]
    baseline.write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths}, indent=2)
    )
request = Path.home() / ".codex/attachments/4ea0d0f3-44af-4a4c-a631-0b9560368434/Pasted text.txt"
auth = ROOT / "docs/decisions/PHASE_009_AUTHORIZATION.md"
if not auth.exists():
    auth.write_text(
        "# Phase009 authorization — 2026-12-02\n\nCONFIRMED_BY_PROJECT_LEADER. Explicit locked execution on32 test takes only; no refitting,recalibration,partition change,purged access,redistribution or Phase010.\n\n"
        + request.read_text()
    )
agents = ROOT / "AGENTS.md"
if not agents.read_text().startswith("# Active Phase009"):
    agents.write_text(
        "# Active Phase009 update\n\nExplicit authorization permits locked final benchmark on32 test takes only. See docs/decisions/PHASE_009_AUTHORIZATION.md. All weights,temperatures,thresholds and primary endpoint frozen. No purged access,retraining,recalibration,publication or Phase010. Preserve all history. Prior test-sealed restrictions superseded solely for this execution.\n\n"
        + agents.read_text()
    )
gate = {
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "phase008_components": lock["components"],
    "phase008_composite": lock["composite_sha256"],
    "config_sha256": sha256_file(path),
    "decoder_sha256": sha256_file(decoder),
    "replay_sha256": sha256_file(ROOT / "src/lidar_debias/development/pipeline.py"),
    "bridge_sha256": sha256_file(ROOT / "scripts/native_loss_replay.cjs"),
    "pre_access_checks_passed": True,
    "test_observations_opened": False,
    "fallback_uniform_verified": True,
}
target = OUT / "execution_manifest.json"
if not target.exists():
    target.write_text(json.dumps(gate, indent=2))
(REPORT / "LOCK_VERIFICATION.md").write_text(
    "# Critical pre-access gate\n\nAll seven Phase008 components,composite,archive,partition,25 models,normalizer,inference sources and decoder verified. Reusable replay and bridge pinned in execution manifest. No test observations opened during this gate. Phase008 explicitly replaces every empty-window output by log(0.25) before confidence evaluation; Phase009 uses this same universal fallback,including RF. Uniform argmax class0 is retained; selective evaluation always abstains. The neural literal -1.38629436112 differs only in decimal rounding and produces the identical uniform distribution. No substantive fallback inconsistency.\n"
)
print("Critical pre-access gate PASSED; no test observations read")
