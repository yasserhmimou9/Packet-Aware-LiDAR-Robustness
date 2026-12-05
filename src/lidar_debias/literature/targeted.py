"""Phase 002B consistency and sanitized packaging;no packet decoding or ML operations."""

import csv
import json
import re
import zipfile
from pathlib import Path

from lidar_debias.literature.package import make_manifest, sanitize
from lidar_debias.literature.review import cutoff_status, date_parts, read_json
from lidar_debias.literature.sources import normalized_title
from lidar_debias.reproducibility import sha256_file

MANIFEST = "reports/phase_002b/FILE_MANIFEST_SHA256.txt"
ROOT_FILES = {"AGENTS.md", ".gitignore", ".gitattributes", "pyproject.toml", "uv.lock"}
DECISIONS = {
    "docs/decisions/PHASE_002B_AUTHORIZATION.md",
    "docs/decisions/DATASET_AUTHORIZATION.md",
}
REQUIRED = (
    "REPORT.md ACCEPTANCE.json EXECUTIVE_SUMMARY.md TARGETED_SEARCH_LOG.csv "
    "ADDITIONAL_VERIFIED_REFERENCES.csv CLOSEST_COMPETITORS.md SENSOR_DOCUMENTATION_REVIEW.md "
    "PACKET_DECODING_FEASIBILITY.md DECODER_VALIDATION_PILOT.md CANDIDATE_C1_ANALYSIS.md "
    "CANDIDATE_C2_ANALYSIS.md CANDIDATE_C3_ANALYSIS.md NOVELTY_STRESS_TEST.md "
    "RESEARCH_DECISION.md PROPOSED_CONTRIBUTION.md AUTHOR_TECHNICAL_QUESTIONS.md "
    "GOVERNANCE_UPDATE.md THREATS_TO_VALIDITY.md TEST_RESULTS.txt RUN_PROVENANCE.json "
    "FILE_MANIFEST_SHA256.txt HANDOFF.md"
).split()


def check_reference_rows(rows, prior):
    prior_titles = {normalized_title(row["title"]) for row in prior}
    prior_dois = {row.get("doi", "").lower() for row in prior if row.get("doi")}
    titles, dois = set(), set()
    for row in rows:
        if not all(row[key] for key in ("id", "title", "authors", "year", "venue", "review_level")):
            raise ValueError("Incomplete bibliographic record")
        title = normalized_title(row["title"])
        if title in titles or title in prior_titles:
            raise ValueError("Duplicate work/edition counted as addition")
        titles.add(title)
        doi = row.get("doi", "").lower()
        if doi and doi in dois | prior_dois:
            raise ValueError("Duplicate DOI")
        dois.add(doi)
        eligible = row["eligible_at_cutoff"] in {True, "True"}
        status = cutoff_status(date_parts(json.loads(row["original_date_metadata"])))
        if eligible and status != "WITHIN_CUTOFF":
            raise ValueError("Eligible work has unsupported cutoff date")
        if not row.get("edition_and_access_limits"):
            raise ValueError("Edition/access caveats required")
    return {
        "records": len(rows),
        "eligible": sum(r["eligible_at_cutoff"] in {True, "True"} for r in rows),
    }


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_review(root, final=False):
    report = root / "reports/phase_002b"
    config = read_json(root / "configs/phase_002b_review.json")
    if config["selected_outcome"] not in {"A", "B", "C", "D"}:
        raise ValueError("Exactly one permitted outcome is required")
    if config["author_authorization"] != "OBTAINED_REPORTED_BY_PROJECT_LEADER":
        raise ValueError("Author authorization correction missing")
    if any(
        config[k]
        for k in (
            "training_authorized",
            "pilot_execution_authorized",
            "third_party_code_execution_authorized",
        )
    ):
        raise ValueError("Phase authorization exceeded")
    result = check_reference_rows(
        csv_rows(report / "ADDITIONAL_VERIFIED_REFERENCES.csv"),
        read_json(report / "PRIOR_CATALOGUE_INDEX.json"),
    )
    baseline = read_json(report / "PRESERVATION_BASELINE.json")
    for name, digest in baseline.items():
        if not (root / name).is_file() or sha256_file(root / name) != digest:
            raise ValueError(f"Historical file changed:{name}")
    sources = read_json(report / "SOURCE_PROVENANCE.json")
    if sources["third_party_code_executed"] or sources["decoded_research_packets"]:
        raise ValueError("Inspection scope exceeded")
    evidence = read_json(report / "BIBLIOGRAPHIC_EVIDENCE.json")
    if any("abstract" in row["metadata"] for row in evidence):
        raise ValueError("Copyrighted abstract cache entered public metadata snapshot")
    if final and (missing := [name for name in REQUIRED if not (report / name).is_file()]):
        raise ValueError(f"Missing deliverables:{missing}")
    return {
        **result,
        "historical_files_unchanged": len(baseline),
        "required_deliverables": len(REQUIRED),
        "review_consistency_ok": True,
    }


def allowed(name):
    parts = name.split("/")
    if (
        any(p in {"", ".", "..", "__pycache__"} for p in parts)
        or "\\" in name
        or ":" in name
        or ".local." in name
        or name == MANIFEST
    ):
        return False
    if name in ROOT_FILES | DECISIONS:
        return True
    suffix = Path(name).suffix
    if parts[0] in {"src", "scripts", "tests"} and suffix == ".py":
        return not any(p.endswith(".egg-info") for p in parts)
    if parts[0] == "configs" and len(parts) == 2 and suffix in {".yaml", ".json"}:
        return True
    return (
        parts[:2] == ["reports", "phase_002b"]
        and len(parts) == 3
        and suffix in {".md", ".json", ".csv", ".txt"}
    )


def verify_archive(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip():
            raise ValueError("ZIP duplicate or CRC failure")
        payload = {name: archive.read(name) for name in names if name != MANIFEST}
        if archive.read(MANIFEST) != make_manifest(payload):
            raise ValueError("Manifest mismatch")
        for name, data in payload.items():
            if not allowed(name):
                raise ValueError("Forbidden archive entry")
            if re.search(rb"(?i)C:[/\\]+Users[/\\]+", data):
                raise ValueError("Profile path not redacted")
    return {
        "files": len(names),
        "manifest_entries": len(payload),
        "crc_ok": True,
        "manifest_ok": True,
        "allowlist_ok": True,
    }


def build_archive(root, output):
    if output.exists():
        raise FileExistsError("Preserve completed artifacts")
    paths = [root / name for name in ROOT_FILES | DECISIONS]
    for directory in ("src", "scripts", "tests", "configs", "reports/phase_002b"):
        paths.extend((root / directory).rglob("*"))
    originals = {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(set(paths))
        if p.is_file()
        and not p.is_symlink()
        and not any(a.is_symlink() for a in p.parents)
        and allowed(p.relative_to(root).as_posix())
    }
    (root / MANIFEST).write_bytes(make_manifest(originals))
    payload = {name: sanitize(data) for name, data in originals.items()}
    payload[MANIFEST] = make_manifest(payload)
    temporary = root / "outputs/phase_002b/review.pending.zip"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for name, data in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 30, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    verify_archive(temporary)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(output)
    result = verify_archive(output)
    digest = sha256_file(output)
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    return {**result, "sha256": digest, "bytes": output.stat().st_size}
