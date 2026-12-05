"""Level3 command planner; real reproduction requires separate inputs and explicit execution."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

STAGES = {
    "cache_development": [["scripts/cache_phase_006.py"]],
    "train_baselines": [["scripts/run_phase_006.py", "--stage", "all"]],
    "backbone_extract": [["scripts/run_phase_007.py", "extract"]],
    "architecture_selection": [
        ["scripts/run_phase_007.py", "train"],
        ["scripts/analyze_phase_007.py"],
    ],
    "calibration_cache": [["scripts/cache_phase_008.py"]],
    "calibration": [["scripts/run_phase_008.py"]],
    "final_benchmark": [
        ["scripts/run_phase_009.py"],
        ["scripts/audit_phase_009.py"],
        ["scripts/analyze_phase_009.py"],
        ["scripts/verify_metrics_phase_009.py"],
    ],
}
PREREQUISITES = [
    "outputs/phase_005/partition.local.json",
    "outputs/phase_005/scope_lock.json",
    "outputs/phase_003a_r1/selected_take_manifest.json",
    "outputs/phase_006/normalizer.local.json",
    "reports/phase_008/FROZEN_MODEL_MANIFEST.json",
    "reports/phase_008/FINAL_BENCHMARK_LOCK.json",
    "outputs/phase_009/revision_001/execution_manifest.json",
    "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.plan or not args.execute:
        print(
            json.dumps(
                {
                    "stages": STAGES,
                    "restricted_prerequisites": PREREQUISITES,
                    "status": "DOCUMENTED_NOT_EXECUTED_DURING_PHASE011",
                    "note": (
                        "Not a raw-to-results one-command claim. Supply private approved gates, "
                        "metadata and stage-specific resources; never overwrite historical outputs."
                    ),
                },
                indent=2,
            )
        )
        return
    if not args.workspace or not args.stage:
        parser.error("--execute requires --workspace and --stage; use --plan first")
    workspace = args.workspace.resolve()
    if not (workspace / "PRIVATE_REPRODUCTION_WORKSPACE").is_file():
        raise PermissionError(
            "Only an explicitly prepared separate private workspace may execute Level3"
        )
    missing = [name for name in PREREQUISITES if not (workspace / name).is_file()]
    if missing:
        raise FileNotFoundError("Supply restricted historical prerequisites: " + ", ".join(missing))
    if (
        args.stage == "train_baselines"
        and (workspace / "outputs/phase_006/training_gate.json").exists()
    ):
        raise FileExistsError(
            "Fresh training must not reuse a historical training_gate.json with another "
            "source-tree identity. Prepare a separate workspace with training outputs absent; "
            "the validated launcher records its actual new provenance without editing history."
        )
    frozen = json.loads((workspace / "reports/phase_008/FROZEN_MODEL_MANIFEST.json").read_text())
    for name, expected in [
        ("outputs/phase_005/partition.local.json", frozen["partition_sha256"]),
        ("outputs/phase_006/normalizer.local.json", frozen["normalizer_sha256"]),
    ]:
        if hashlib.sha256((workspace / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen resource mismatch: " + name)
    for command in STAGES[args.stage]:
        subprocess.run([sys.executable, *command], cwd=workspace, check=True)


if __name__ == "__main__":
    main()
