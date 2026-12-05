"""Run the authorized internal read-only audit. Never train, split or upload research data."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from lidar_debias.audit.common import write_json
from lidar_debias.audit.governance import review_governance
from lidar_debias.audit.inventory import audit_dataset
from lidar_debias.audit.preservation import verify_originals
from lidar_debias.audit.validation import validate_paths
from lidar_debias.reproducibility import code_version, config_hash, load_config

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase_001.yaml")
    parser.add_argument("--stage", choices=["all", "core", "analysis", "report"], default="all")
    parser.add_argument("--use-verified-inputs", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    validate_paths(ROOT, config)
    output, reports = ROOT / config["output_root"], ROOT / config["report_root"]
    if (reports / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed phase reports; use a separate revision")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".tools/matplotlib"))
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    if args.stage in {"all", "core"}:
        if not args.use_verified_inputs:
            verify_originals(ROOT, reports)
        gate = json.loads((reports / "PRESERVATION_START.json").read_text())
        if not gate["passed"]:
            raise RuntimeError("Input integrity gate failed")
        governance = review_governance(ROOT, output, reports)
        if governance["explicit_internal_research_prohibition_found_in_inspected_sources"]:
            raise RuntimeError("Internal audit prohibited; stop and report BLOCKED")
        started = time.monotonic()
        provenance = {
            "started_utc": datetime.now(UTC).isoformat(),
            "config": config,
            "config_sha256": config_hash(config),
            "code_at_start": code_version(ROOT),
            "input_manifest_sha256": gate["input_manifest_sha256"],
            "seed": config["seed"],
            "random_sampling_used": False,
            "training_executed": False,
            "partitions_frozen": False,
        }
        write_json(output / "CORE_EXECUTION_START.json", provenance)
        result = audit_dataset(ROOT, config, output)
        provenance.update(
            {
                "ended_utc": datetime.now(UTC).isoformat(),
                "elapsed_s": time.monotonic() - started,
                "takes_processed": len(result["takes"]),
                "pcd_files_processed": len(result["frames"]),
                "pcd_valid": sum(r["pcd_valid"] for r in result["frames"]),
                "issues_recorded": len(result["issues"]),
                "completed": True,
            }
        )
        write_json(output / "CORE_EXECUTION.json", provenance)
        print(
            json.dumps(
                {k: v for k, v in provenance.items() if k not in {"config", "code_at_start"}},
                indent=2,
            )
        )
    if args.stage in {"all", "analysis"}:
        from lidar_debias.audit.analysis import analyze

        analyze(ROOT, config)
    if args.stage in {"all", "report"}:
        if args.stage == "all":
            temporary = ROOT / ".tools/phase_001_preservation_end"
            verify_originals(ROOT, temporary)
            (reports / "PRESERVATION_END.json").write_bytes(
                (temporary / "PRESERVATION_START.json").read_bytes()
            )
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/validate_phase_001.py"),
                    "--reports",
                    str(reports),
                ],
                check=True,
            )
        from lidar_debias.audit.reporting import finalize

        finalize(ROOT, config)


if __name__ == "__main__":
    main()
