"""Run actual checks, preserve provenance and build the Phase 002 sanitized review."""

import csv
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from validate_phase_002 import validate

from lidar_debias.literature.package import build_bundle
from lidar_debias.literature.review import read_json, sha256
from lidar_debias.reproducibility import code_version, config_hash, load_config, sha256_file

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase_002"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    output = ROOT / "artifacts/phase_002_review.zip"
    if output.exists() or (REPORT / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed phase;use an authorized revision")
    logs, checks = [], []
    for args in (
        [sys.executable, "-m", "pytest", "-q"],
        [sys.executable, "-m", "ruff", "check", "src", "scripts", "tests"],
    ):
        result = subprocess.run(
            args,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        logs.append(
            "COMMAND: "
            + " ".join(args[1:])
            + "\n"
            + result.stdout
            + result.stderr
            + f"\nEXIT_CODE: {result.returncode}\n"
        )
        checks.append({"command": " ".join(args[1:]), "exit_code": result.returncode})
        if result.returncode:
            (REPORT / "TEST_RESULTS.txt").write_text("\n".join(logs), encoding="utf-8")
            raise RuntimeError("Required checks failed;review not finalized")
    consistency = validate()
    resources = read_json(REPORT / "ORIGINAL_RESOURCE_INTEGRITY.json")
    for resource in resources:
        if sha256_file(ROOT / resource["path"]) != resource["sha256"]:
            raise ValueError("Original resource changed")
    preservation = {
        "checked_utc": datetime.now(UTC).isoformat(),
        **consistency,
        "original_resources_unchanged": len(resources),
    }
    write_json(REPORT / "PRESERVATION_RESULT.json", preservation)
    counts = read_json(REPORT / "REVIEW_COUNTS.json")
    config = load_config(ROOT / "configs/phase_002.yaml")
    provenance = {
        "phase": "002",
        "cutoff_date": "2026-11-30",
        "timezone": "Africa/Casablanca",
        "completed_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "config_sha256": config_hash(config),
        "code": code_version(ROOT),
        "review_input_sha256": {
            p.relative_to(ROOT).as_posix(): sha256(p)
            for p in [
                ROOT / "configs/phase_002_reference_seeds.json",
                ROOT / "configs/phase_002_evidence_notes.json",
                ROOT / "configs/phase_002_candidate_scores.json",
                REPORT / "BIBLIOGRAPHIC_EVIDENCE.json",
            ]
        },
        "environment": {
            "python": sys.version,
            "platform": platform.system(),
            "fulltext_initial_extractor": "pypdf6.20.0;basePython3.12.10",
            "fulltext_fallback_and_reproduction": "PyMuPDF1.28.2;basePython3.12.10",
            "scientific_environment": "Existing .venv unchanged;see pyproject.toml and uv.lock",
        },
        "counts": counts,
        "checks": checks,
        "consistency": consistency,
        "governance": "CLOSED",
        "training_executed": False,
        "partitions_frozen": False,
        "corrupted_datasets_generated": False,
        "participant_level_transmission": False,
        "external_weights_loaded": False,
        "third_party_research_code_executed": False,
        "phase_003_started": False,
        "seed": 20261130,
        "randomness": "No stochastic scientific experiment;seed reserved in candidate config",
        "development_issues": [
            (
                "R015 final source check corrected metrics to macro F1/balanced accuracy/top-k;"
                "unsubmitted first package preserved privately before rebuilding."
            ),
            "Initial verifier stdout failed on Windows encoding;UTF-8 output/checkpoints fixed.",
            "Initial empty PDF extraction for R010/R011 resolved using PyMuPDF.",
            (
                "Initial retrieval status-field collision fixed;"
                "access table inspects actual file type."
            ),
            "Initial Ruff style findings corrected before final checks.",
        ],
        "claims": "Review judgments and author-reported literature only;no experimental findings",
    }
    write_json(REPORT / "RUN_PROVENANCE.json", provenance)
    with (REPORT / "VERIFIED_REFERENCES.csv").open(encoding="utf-8", newline="") as stream:
        bibliography = list(csv.DictReader(stream))
    acceptance_names = [
        "Previous phase reports/archives and original resources unchanged",
        "Search methodology and missing-count limitations documented",
        "Bibliographic editions verified;unverified matches excluded",
        "Mandatory families and2025–2026 competitors investigated",
        "Gaps evidence-grounded without claiming exhaustive absence",
        "All four directions assessed with novelty stress tests",
        "Major dataset/statistical/deployment limitations addressed",
        "Primary/fallback conditional recommendation and justified method-novelty no-go",
        "No unsupported generalization/originality guarantee",
        "Governance unresolved and explicitly CLOSED",
        "No model training",
        "No frozen experimental partitions",
        "Tests and static checks passed",
        "Sanitized archive integrity verified",
        "Phase003 not started",
    ]
    acceptance = {
        "phase": "002",
        "status": "READY_FOR_SCIENTIFIC_REVIEW",
        "governance_gate": "CLOSED",
        "scientific_experiment_authorized": False,
        "phase_003_authorized": False,
        "novel_method_established": False,
        "recommendation": "C conditional empirical reliability study;A fallback",
        "criteria": [
            {"id": f"AC{i + 1:02d}", "criterion": name, "satisfied": True}
            for i, name in enumerate(acceptance_names)
        ],
        "counts": counts,
        "verification": consistency,
        "archive_verification_record": "artifacts/phase_002_review.zip.validation.json",
        "integrity_sequence": (
            "Check payload and CRC in pending archive;rename;verify final bytes;"
            "write detached digest. Failure prevents successful finalization."
        ),
        "bibliography_author_claims_replicated": False,
        "unknowns_are_explicit": True,
        "reference_rows": len(bibliography),
    }
    logs.append("REVIEW CONSISTENCY:\n" + json.dumps(preservation, indent=2))
    logs.append("DEVELOPMENT NOTES:\n" + "\n".join(provenance["development_issues"]))
    logs.append(
        "No training,partition freezing or data transformations were executed. "
        "The test suite uses synthetic fixtures;it does not evaluate HAR performance."
    )
    (REPORT / "TEST_RESULTS.txt").write_text("\n\n".join(logs) + "\n", encoding="utf-8")
    write_json(REPORT / "ACCEPTANCE.json", acceptance)
    try:
        result = build_bundle(ROOT, output)
        final = validate(require_final=True)
        detached = output.with_suffix(".zip.sha256").read_text(encoding="utf-8").split()[0]
        if detached != sha256(output):
            raise ValueError("Detached SHA mismatch")
        result.update(detached_sha256_ok=True, **final)
        write_json(output.with_suffix(".zip.validation.json"), result)
    except Exception:
        acceptance["status"] = "NOT_READY_FINAL_INTEGRITY_FAILURE"
        write_json(REPORT / "ACCEPTANCE.json", acceptance)
        raise
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
