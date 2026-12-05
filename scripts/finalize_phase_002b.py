"""Finalize only the authorized Phase 002B review;no third-party execution or experiments."""

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from lidar_debias.literature.review import read_json
from lidar_debias.literature.targeted import build_archive, validate_review
from lidar_debias.reproducibility import code_version, sha256_file

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase_002b"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    target = ROOT / "artifacts/phase_002b_review.zip"
    if target.exists() or (REPORT / "ACCEPTANCE.json").exists():
        raise FileExistsError("Use an authorized revision;preserve completed phase")
    logs, checks = [], []
    commands = [
        ["-m", "pytest", "-q"],
        ["-m", "ruff", "check", "src", "scripts", "tests"],
        ["-m", "ruff", "format", "--check", "src", "scripts", "tests"],
    ]
    for command in commands:
        run = subprocess.run(
            [sys.executable, *command],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        logs.append(
            "COMMAND: "
            + " ".join(command)
            + "\n"
            + run.stdout
            + run.stderr
            + f"\nEXIT_CODE:{run.returncode}"
        )
        checks.append({"command": " ".join(command), "exit_code": run.returncode})
        if run.returncode:
            (REPORT / "TEST_RESULTS.txt").write_text("\n\n".join(logs) + "\n", encoding="utf-8")
            raise RuntimeError("Required check failed;not ready")
    validation = validate_review(ROOT)
    original = read_json(REPORT / "ORIGINAL_RESOURCE_CHECKPOINT.json")
    for row in original["records"]:
        if sha256_file(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Original resource changed")
    preservation = {
        **validation,
        "checked_utc": datetime.now(UTC).isoformat(),
        "original_rar_pdf_unchanged": True,
        "historical_zip_integrity": read_json(REPORT / "HISTORICAL_INTEGRITY.json"),
    }
    write_json(REPORT / "PRESERVATION_RESULT.json", preservation)
    config = read_json(ROOT / "configs/phase_002b_review.json")
    counts = read_json(REPORT / "REVIEW_COUNTS.json")
    provenance = {
        "phase": "002b",
        "date": "2026-11-30",
        "timezone": "Africa/Casablanca",
        "finalized_utc": datetime.now(UTC).isoformat(),
        "code": code_version(ROOT),
        "inputs_sha256": {
            p.relative_to(ROOT).as_posix(): sha256_file(p)
            for p in [
                *sorted((ROOT / "configs").glob("phase_002b*.json")),
                REPORT / "BIBLIOGRAPHIC_EVIDENCE.json",
                REPORT / "SOURCE_PROVENANCE.json",
                REPORT / "PRIOR_CATALOGUE_INDEX.json",
                ROOT / "docs/decisions/DATASET_AUTHORIZATION.md",
                ROOT / "docs/decisions/PHASE_002B_AUTHORIZATION.md",
            ]
        },
        "config": config,
        "checks": checks,
        "counts": counts,
        "validation": validation,
        "environment": {
            "python": sys.version,
            "platform": platform.system(),
            "source_pdf_reader": "PyMuPDF1.28.2;basePython3.12.10",
            "scientific_environment": "Existing pinned .venv;no dependency changes",
        },
        "author_authorization": "OBTAINED_REPORTED_BY_PROJECT_LEADER",
        "selected_outcome": "A",
        "novel_method_established": False,
        "decoder_mapping_independently_validated": False,
        "pilot_executed": False,
        "third_party_code_executed": False,
        "models_trained": False,
        "experimental_corruptions_generated": False,
        "experimental_partitions_frozen": False,
        "participant_metadata_transmitted": False,
        "external_weights_loaded": False,
        "phase_003_started": False,
        "scope": "Public-source/document read-only inspection and design;no packet decoding",
        "reading": (
            "8 eligible targeted full-text passes;abstract/partial/watchlist depths explicit"
        ),
        "development_notes": [
            (
                "GitHub connector used for public source text;"
                "binary software ZIP required bounded HTTPS fallback."
            ),
            "Direct publisher/OpenReview access failures respected;lawful author manuscripts used.",
            "B010 year-only journal cutoff ambiguity resolved using dated2025 preprint.",
            "CARTN2027 issue retained as cutoff-ineligible watchlist;DOI year not used as date.",
            "StrObe PDF/HTML author discrepancy recorded;primary PDF list used.",
            "Ruff authoring findings resolved before final checks.",
        ],
    }
    write_json(REPORT / "RUN_PROVENANCE.json", provenance)
    logs.append("REVIEW/PRESERVATION CHECKS:\n" + json.dumps(preservation, indent=2))
    logs.append(
        "These are infrastructure/bookkeeping tests with synthetic fixtures,not "
        "third-party decoder tests or HAR experiments. No research packets were decoded. "
        "Authors reported149/150 replay matches;this was not independently replicated."
    )
    (REPORT / "TEST_RESULTS.txt").write_text("\n\n".join(logs) + "\n", encoding="utf-8")
    criteria = [
        ("Historical artifacts/resources unchanged", "PRESERVATION_RESULT.json"),
        (
            "Author authorization correctly recorded",
            "GOVERNANCE_UPDATE.md;DATASET_AUTHORIZATION.md",
        ),
        (
            "Targeted additional literature verified with cutoff caveats",
            "ADDITIONAL_VERIFIED_REFERENCES.csv",
        ),
        (
            "Packet feasibility separates evidence and missing information",
            "PACKET_DECODING_FEASIBILITY.md",
        ),
        ("All three candidates critically assessed", "CANDIDATE_C1/C2/C3_ANALYSIS.md"),
        ("Pilot designed without execution", "DECODER_VALIDATION_PILOT.md"),
        ("Exactly one justified recommendation selected", "RESEARCH_DECISION.md:outcomeA"),
        (
            "Unsupported novelty/generalization avoided",
            "NOVELTY_STRESS_TEST.md;THREATS_TO_VALIDITY.md",
        ),
        ("Applicable tests/static checks pass", "TEST_RESULTS.txt"),
        (
            "Sanitized archive and checksum verified",
            "artifacts/phase_002b_review.zip.validation.json",
        ),
        ("No model training", "RUN_PROVENANCE.json"),
        ("No experimental corruption generation", "RUN_PROVENANCE.json"),
        ("No experimental partition freezing", "RUN_PROVENANCE.json"),
        ("Phase003 not started", "RUN_PROVENANCE.json"),
    ]
    acceptance = {
        "phase": "002b",
        "status": "READY_FOR_SCIENTIFIC_REVIEW",
        "selected_outcome": "A",
        "author_authorization": "OBTAINED_REPORTED_BY_PROJECT_LEADER",
        "permission_evidence": (
            "Project-leader supervision confirmation;not invented written clearance"
        ),
        "separate_documentation_conditions_pending": True,
        "pilot_execution_authorized": False,
        "training_authorized": False,
        "phase_003_authorized": False,
        "novel_method_established": False,
        "decoder_mapping_independently_validated": False,
        "counts": counts,
        "criteria": [
            {"id": f"AC{i + 1:02d}", "criterion": name, "evidence": evidence, "satisfied": True}
            for i, (name, evidence) in enumerate(criteria)
        ],
        "validation": validation,
        "artifact_verification_sequence": (
            "Verify pending ZIP CRC/manifest;rename;verify final archive and detached SHA. "
            "Failure prevents successful finalization."
        ),
    }
    write_json(REPORT / "ACCEPTANCE.json", acceptance)
    try:
        artifact = build_archive(ROOT, target)
        final = validate_review(ROOT, final=True)
        if target.with_suffix(".zip.sha256").read_text(encoding="utf-8").split()[0] != sha256_file(
            target
        ):
            raise ValueError("Detached checksum mismatch")
        artifact.update(detached_sha256_ok=True, **final)
        write_json(target.with_suffix(".zip.validation.json"), artifact)
    except Exception:
        acceptance["status"] = "NOT_READY_FINAL_VERIFICATION_FAILED"
        write_json(REPORT / "ACCEPTANCE.json", acceptance)
        raise
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
