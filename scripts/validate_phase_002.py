"""Validate review consistency and historical preservation without accessing research frames."""

import csv
import json
import re
from pathlib import Path

from lidar_debias.literature.review import (
    CRITERIA,
    check_preservation,
    cutoff_status,
    date_parts,
    read_json,
    weighted_score,
)

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "REPORT.md ACCEPTANCE.json EXECUTIVE_SUMMARY.md SEARCH_PROTOCOL.md SEARCH_LOG.csv "
    "VERIFIED_REFERENCES.csv references.bib SCREENING_LOG.csv RELATED_WORK_MATRIX.csv "
    "CLOSEST_COMPETITORS.md RESEARCH_GAP_ANALYSIS.md NOVELTY_STRESS_TEST.md "
    "CANDIDATE_COMPARISON.csv FEASIBILITY_ASSESSMENT.md PROPOSED_CONTRIBUTION.md "
    "CANDIDATE_EXPERIMENTAL_PROTOCOL.md THREATS_TO_VALIDITY.md GOVERNANCE_FOLLOWUP.md "
    "TARGET_VENUES.md TEST_RESULTS.txt RUN_PROVENANCE.json FILE_MANIFEST_SHA256.txt HANDOFF.md"
).split()


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate(root=ROOT, require_final=False):
    report = root / "reports/phase_002"
    refs = table(report / "VERIFIED_REFERENCES.csv")
    matrix = table(report / "RELATED_WORK_MATRIX.csv")
    ref_ids = {row["id"] for row in refs}
    if len(ref_ids) != len(refs) or ref_ids != {row["id"] for row in matrix}:
        raise ValueError("Reference identity/uniqueness mismatch")
    if {"R027", "R055"} & ref_ids:
        raise ValueError("Unverified candidate entered verified corpus")
    dois = [r["doi"].lower() for r in refs if r["doi"]]
    if len(dois) != len(set(dois)):
        raise ValueError("Duplicate DOI editions")
    for row in refs:
        if not all(
            row[k] for k in ("title", "authors", "venue", "year", "official_url", "review_level")
        ):
            raise ValueError(f"Incomplete bibliography: {row['id']}")
        if cutoff_status(date_parts(json.loads(row["original_date_metadata"]))) != "WITHIN_CUTOFF":
            raise ValueError(f"Cutoff mismatch: {row['id']}")
    bib_ids = set(
        re.findall(r"@\w+\{(R\d+),", (report / "references.bib").read_text(encoding="utf-8"))
    )
    if bib_ids != ref_ids:
        raise ValueError("BibTeX/CSV identity mismatch")
    scores = read_json(root / "configs/phase_002_candidate_scores.json")["candidates"]
    comparison = {row["direction"]: row for row in table(report / "CANDIDATE_COMPARISON.csv")}
    for row in scores:
        expected = weighted_score({c: row[c] for c in CRITERIA})
        if abs(float(comparison[row["direction"]]["weighted_score_1_to_5"]) - expected) > 1e-9:
            raise ValueError("Weighted score mismatch")
    if comparison["D"]["essential_claim_supported"] != "False":
        raise ValueError("Unsupported D claim passed hard gate")
    for row in table(report / "WEIGHT_SENSITIVITY.csv"):
        if abs(sum(float(row[c]) for c in CRITERIA) - 1) > 1e-9:
            raise ValueError("Sensitivity weights do not sum to one")
    preservation = check_preservation(root, read_json(report / "PRESERVATION_BASELINE.json"))
    if set(preservation.values()) != {"UNCHANGED"}:
        raise ValueError("Historical files changed or missing")
    if require_final:
        missing = [name for name in REQUIRED if not (report / name).is_file()]
        if missing:
            raise ValueError(f"Missing deliverables: {missing}")
    return {
        "reference_count": len(refs),
        "matrix_rows": len(matrix),
        "bibtex_entries": len(bib_ids),
        "historical_files_unchanged": len(preservation),
        "required_deliverables": len(REQUIRED),
        "consistency_checks_passed": True,
    }


if __name__ == "__main__":
    print(json.dumps(validate(require_final=True), indent=2))
