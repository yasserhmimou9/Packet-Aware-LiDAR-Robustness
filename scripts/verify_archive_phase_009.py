"""Detached/internal checksums,required deliverables and sanitized archive audit."""

import hashlib
import json
import zipfile
from pathlib import Path

from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"
REPORT = ROOT / "reports/phase_009"


def main():
    archive = ROOT / "artifacts/phase_009_review.zip"
    assert sha256_file(archive) == archive.with_suffix(".zip.sha256").read_text().split()[0]
    required_tables = [
        "FINAL_BENCHMARK_COMPLETENESS",
        "PRIMARY_ENDPOINT",
        "PRIMARY_PAIRED_SEED_EFFECTS",
        "FINAL_RECOGNITION_RESULTS",
        "CONDITION_COMPARISON",
        "MODEL_RANKINGS",
        "PER_CLASS_RESULTS",
        "CONFUSION_MATRICES",
        "RECORDING_VARIATION",
        "MODEL_SEED_SENSITIVITY",
        "CORRUPTION_SEED_SENSITIVITY",
        "REALIZED_LOSS_BUDGETS",
        "TEMPORAL_AVAILABILITY",
        "SELECTIVE_RESULTS",
        "RISK_COVERAGE_RESULTS",
        "CALIBRATION_TRANSFER_RESULTS",
        "PER_CLASS_COVERAGE",
        "RESOURCE_USAGE",
    ]
    required_docs = [
        "REPORT",
        "EXECUTIVE_SUMMARY",
        "LOCK_VERIFICATION",
        "FINAL_TEST_ACCESS_AUDIT",
        "BENCHMARK_COMPLETENESS",
        "PIPELINE_VALIDATION",
        "PRIMARY_ENDPOINT_ANALYSIS",
        "MECHANISTIC_COMPARISONS",
        "MODEL_COMPARISON",
        "SELECTIVE_PREDICTION_ANALYSIS",
        "CALIBRATION_TRANSFER",
        "STATISTICAL_INTERPRETATION",
        "NEGATIVE_RESULTS",
        "THREATS_TO_VALIDITY",
        "LIMITATIONS",
        "SCIENTIFIC_DECISION",
        "HANDOFF",
    ]
    private = [
        r["take"].encode()
        for r in json.loads((ROOT / "outputs/phase_005/partition.local.json").read_text())
    ]
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        names = zipped.namelist()
        assert len(names) == len(set(names))
        required = [f"reports/phase_009/{n}.csv" for n in required_tables] + [
            f"reports/phase_009/{n}.md" for n in required_docs
        ]
        required += [
            f"reports/phase_009/{n}"
            for n in [
                "ACCEPTANCE.json",
                "RESOURCE_USAGE.json",
                "TEST_RESULTS.txt",
                "RUN_PROVENANCE.json",
                "FILE_MANIFEST_SHA256.txt",
            ]
        ]
        assert all(name in names for name in required)
        lines = zipped.read("reports/phase_009/FILE_MANIFEST_SHA256.txt").decode().splitlines()
        assert len(lines) == len(names) - 1
        for line in lines:
            expected, name = line.split("  ", 1)
            assert hashlib.sha256(zipped.read(name)).hexdigest() == expected
        assert zipped.read("reports/phase_009/REPORT.md") == (REPORT / "REPORT.md").read_bytes()
        for name in names:
            assert not name.startswith(("data/", "outputs/", ".git/"))
            assert Path(name).suffix in {
                ".py",
                ".md",
                ".txt",
                ".yaml",
                ".json",
                ".csv",
                ".png",
                ".pdf",
            }
            if Path(name).suffix not in {".png", ".pdf"}:
                data = zipped.read(name)
                assert all(take not in data for take in private), name
        pdfs = [n for n in names if n.endswith(".pdf")]
        pngs = [n for n in names if n.endswith(".png")]
        assert len(pdfs) >= 11 and len(pngs) >= 11
    result = {
        "passed": True,
        "archive_entries": len(names),
        "internal_hashes_verified": len(lines),
        "crc_errors": 0,
        "mandatory_deliverables": len(required),
        "report_identical": True,
        "sanitized_identifiers": True,
        "pdf_figures": len(pdfs),
        "png_figures": len(pngs),
        "sha256": sha256_file(archive),
    }
    (OUT / "archive_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
