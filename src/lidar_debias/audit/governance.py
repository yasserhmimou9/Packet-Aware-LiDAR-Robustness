"""Evidence cross-check; no invented permissions or legal clearance."""

import hashlib
import json
from pathlib import Path

from .common import write_csv, write_json

MISSING_NAMES = (
    "dataset_card.md",
    "schema.json",
    "ethics_statement.md",
    "CITATION.cff",
    "LICENSE",
    "release_notes_v1.0.md",
    "checksums_sha256.txt",
)


def review_governance(root: Path, output: Path, reports: Path):
    sources = output / "sources"
    log = json.loads((sources / "retrieval_log.json").read_text())
    tree = json.loads((sources / "github_tree.json").read_text())
    zenodo = json.loads((sources / "zenodo.json").read_text())
    local_names = {p.name for p in (root / "data/raw/WorkLiDAR-201").rglob("*") if p.is_file()}
    public_names = {Path(item["path"]).name for item in tree["tree"]}
    docs = sources / "repository_documentation/WorkLiDAR-201 Collection"
    docs_names = {p.name for p in docs.rglob("*") if p.is_file()}
    missing = []
    for name in MISSING_NAMES:
        missing.append(
            {
                "resource": name,
                "original_dataset_present": name in local_names,
                "official_repository_top_level_or_tree_present": name in public_names,
                "official_documentation_package_present": name in docs_names,
                "dataset_document_recovered": name in local_names,
                "note": "Repository LICENSE is a software license, not the missing dataset LICENSE"
                if name == "LICENSE"
                else "No substitute document fabricated",
            }
        )
    checks = []
    manifest = docs / "SHA256SUMS.txt"
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        if Path(name).suffix.lower() not in {".md", ".txt", ".json", ".cff"}:
            continue
        path = docs / name
        checks.append(
            {
                "document": name,
                "present": path.is_file(),
                "expected_sha256": digest,
                "observed_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                if path.is_file()
                else None,
            }
        )
    for row in checks:
        row["exact_bytes_match"] = row["expected_sha256"] == row["observed_sha256"]
    write_csv(output / "tables/documentation_checksums.csv", checks)
    result = {
        "status": "UNRESOLVED_RELEASE_GATE_INTERNAL_AUDIT_AUTHORIZED",
        "dataset_license_declared": zenodo["metadata"].get("license"),
        "archive_readme_permission_status": "license and public-release permissions pending",
        "repository_root_software_license": "Apache-2.0",
        "packaged_software_license_notice": "No selected license; no software/data license granted",
        "participant_consent_independently_verified": False,
        "institutional_research_authorization_document_supplied": False,
        "supervisor_internal_read_only_audit_authorized": True,
        "explicit_internal_research_prohibition_found_in_inspected_sources": False,
        "no_legal_clearance_inferred": True,
        "external_repository_code_executed": False,
        "original_dataset_redownloaded": False,
        "release_and_experiments_require_separate_approval": True,
    }
    write_json(reports / "MISSING_RESOURCES.json", {"resources": missing})
    write_json(
        reports / "SOURCE_PROVENANCE.json",
        {
            "sources": log,
            "github_tree_sha": tree.get("sha"),
            "dataset_doi": zenodo["doi"],
            "original_pdf_sha256": (
                "d1bb57d1da3cb6ed7b5786ab0c47b260abc40a8ade242ae2be3d8f407ad7576f"
            ),
            "documentation_checksum_results": checks,
            "scope": "Official public GET requests; no local research data transmitted",
        },
    )
    crosscheck = [
        {
            "resource": row["resource"],
            "dataset_present": row["original_dataset_present"],
            "official_tree_present": row["official_repository_top_level_or_tree_present"],
            "package_present": row["official_documentation_package_present"],
            "consequence": row["note"],
        }
        for row in missing
    ]
    crosscheck.extend(
        {
            "resource": row["document"],
            "dataset_present": False,
            "official_tree_present": False,
            "package_present": row["present"],
            "consequence": "Package documentation checksum match"
            if row["exact_bytes_match"]
            else "Package checksum cannot be confirmed for this document",
        }
        for row in checks
    )
    write_csv(reports / "DOCUMENTATION_CROSSCHECK.csv", crosscheck)
    write_json(output / "governance.json", result)
    return result
