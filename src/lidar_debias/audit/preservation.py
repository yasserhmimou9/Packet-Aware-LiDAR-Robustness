"""Byte-level gates preserving completed Phase 000 evidence and original resources."""

import json
from pathlib import Path

from lidar_debias.reproducibility import sha256_file


def verify_phase_zero(root: Path, baseline: dict) -> dict:
    mismatches = [
        name
        for name, digest in baseline.items()
        if not (root / name).is_file() or sha256_file(root / name) != digest
    ]
    if mismatches:
        raise RuntimeError(f"Phase 000 evidence changed: {mismatches}")
    return {"files_checked": len(baseline), "mismatches": []}


def verify_originals(root: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((root / "reports/phase_001/PRESERVATION_BASELINE.json").read_text())
    report = {
        "phase_000": verify_phase_zero(root, baseline),
        "resources": [],
        "raw_files_checked": 0,
        "mismatches": [],
    }
    registration = json.loads((root / "reports/phase_000/DATASET_REGISTRATION.json").read_text())
    for item in registration["resources"]:
        path = Path(item["path"])
        actual = sha256_file(path)
        report["resources"].append(
            {"name": path.name, "sha256": actual, "match": actual == item["sha256_before"]}
        )
        if actual != item["sha256_before"]:
            report["mismatches"].append(path.name)
    expected_paths = set()
    manifest = root / "reports/phase_000/RAW_FILES_SHA256.local.txt"
    report["input_manifest_sha256"] = sha256_file(manifest)
    for number, line in enumerate(manifest.read_text().splitlines(), 1):
        digest, name = line.split("  ", 1)
        path = root / name
        expected_paths.add(path.resolve())
        if not path.is_file() or sha256_file(path) != digest:
            report["mismatches"].append(name)
        report["raw_files_checked"] = number
        if number % 3000 == 0:
            print(f"Preservation: {number} raw files checked", flush=True)
    actual_paths = {
        p.resolve() for p in (root / "data/raw/WorkLiDAR-201").rglob("*") if p.is_file()
    }
    report["unexpected_files"] = [str(p.relative_to(root)) for p in actual_paths - expected_paths]
    report["passed"] = not report["mismatches"] and not report["unexpected_files"]
    (output / "PRESERVATION_START.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if not report["passed"]:
        raise RuntimeError("Unexplained integrity mismatch; content audit must stop")
    return report
