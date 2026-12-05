"""One-time, byte-preserving extraction of the user-supplied RAR and manuscript.

Run from the repository root, after saving ARCHIVE_PREFLIGHT.json with a successful
full `tar -xOf` integrity test. Refuses to overwrite any extraction destination.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/phase_000"
ARCHIVE_HASH = "2eab58751f37b1db59a8f3e7ab2e7049b4eed49771cb24740471182b9399c0ea"
PDF_HASH = "d1bb57d1da3cb6ed7b5786ab0c47b260abc40a8ade242ae2be3d8f407ad7576f"


def main():
    archive = ROOT / "WorkLiDAR-201 Dataset.rar"
    pdf = ROOT / "WorkLidar201.pdf"
    target = ROOT / "data/raw/WorkLiDAR-201"
    archive_target = ROOT / "data/raw/archives" / archive.name
    pdf_target = ROOT / "references" / pdf.name
    preflight = json.loads((REPORTS / "ARCHIVE_PREFLIGHT.json").read_text())
    if preflight["integrity_exit_code"] != 0:
        raise RuntimeError("A successful complete integrity test is required")
    if any(p.exists() for p in (target, archive_target, pdf_target)):
        raise FileExistsError("Refusing to overwrite resources or an existing extraction")
    if sha256_file(archive) != ARCHIVE_HASH or sha256_file(pdf) != PDF_HASH:
        raise RuntimeError("Original resource hashes changed since initial registration")
    names = subprocess.check_output(["tar", "-tf", str(archive)], text=True).splitlines()
    seen = set()
    for name in names:
        parts = PurePosixPath(name).parts
        if (
            not parts
            or parts[0] != "WorkLiDAR-201 Dataset"
            or PurePosixPath(name).is_absolute()
            or ".." in parts
            or ":" in name
            or "\\" in name
            or name.casefold().rstrip("/") in seen
        ):
            raise ValueError(f"Unsafe or duplicate archive path: {name}")
        seen.add(name.casefold().rstrip("/"))
    listing = subprocess.check_output(["tar", "-tvf", str(archive)], text=True).splitlines()
    if any(line[0] not in "-d" for line in listing):
        raise ValueError("Links or special archive entries are forbidden")
    if shutil.disk_usage(ROOT).free < preflight["uncompressed_bytes"] + 5 * 1024**3:
        raise RuntimeError("Insufficient disk space")
    # All relocation targets are fixed descendants of the verified workspace.
    for path in (target, archive_target, pdf_target):
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("Resource target escapes workspace")
    archive_target.parent.mkdir(parents=True, exist_ok=True)
    pdf_target.parent.mkdir(parents=True, exist_ok=True)
    archive.rename(archive_target)
    pdf.rename(pdf_target)
    target.mkdir(parents=True, exist_ok=False)
    command = ["tar", "-xf", str(archive_target), "--strip-components", "2", "-C", str(target)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    (REPORTS / "EXTRACTION_LOG.txt").write_text(
        f"command: tar -xf data/raw/archives/{archive.name} --strip-components 2 "
        "-C data/raw/WorkLiDAR-201\n"
        f"exit_code: {result.returncode}\n{result.stdout}{result.stderr}",
        encoding="utf-8",
    )
    result.check_returncode()
    # Strip only the wrapper from top-level documentation, preserving exact bytes.
    for name in names:
        if len(PurePosixPath(name).parts) == 2 and name != "WorkLiDAR-201 Dataset/dataset":
            destination = target / PurePosixPath(name).name
            with destination.open("xb") as stream:
                subprocess.run(
                    ["tar", "-xOf", str(archive_target), name], stdout=stream, check=True
                )
    takes = sorted(
        p.name for p in target.iterdir() if p.is_dir() and re.fullmatch(r"take\d+", p.name)
    )
    expected = {f"take{i:02d}" for i in range(1, 202)}
    files = sorted(p for p in target.rglob("*") if p.is_file())
    manifest = REPORTS / "RAW_FILES_SHA256.local.txt"
    with manifest.open("x", encoding="utf-8") as stream:
        for path in files:
            stream.write(f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}\n")
    special = [
        p.relative_to(ROOT).as_posix()
        for p in files
        if any(
            term in p.name.lower()
            for term in ("readme", "licen", "schema", "checksum", "manifest", "verification")
        )
    ]
    metadata = [
        p.relative_to(target).as_posix() for p in files if p.suffix in (".json", ".jsonl", ".csv")
    ]
    registration = {
        "dataset": "WorkLiDAR-201",
        "source_claimed_by_user": "https://zenodo.org/records/24318284",
        "reference_repository": "https://github.com/Soufnex/WorkLiDAR201",
        "provenance": "Files supplied locally by user; remote equivalence not verified",
        "resources": [
            {
                "original_filename": archive.name,
                "original_path": str(archive),
                "path": str(archive_target),
                "size_bytes": archive_target.stat().st_size,
                "sha256_before": ARCHIVE_HASH,
                "sha256_after": sha256_file(archive_target),
            },
            {
                "original_filename": pdf.name,
                "original_path": str(pdf),
                "path": str(pdf_target),
                "size_bytes": pdf_target.stat().st_size,
                "sha256_before": PDF_HASH,
                "sha256_after": sha256_file(pdf_target),
            },
        ],
        "archive_complete_read_test_passed": True,
        "official_download_size_match": None,
        "official_download_completeness": "unverified; Zenodo metadata inaccessible",
        "extraction_exit_code": result.returncode,
        "extracted_root": str(target),
        "archive_and_extracted_both_preserved": True,
        "take_directories": takes,
        "missing_take_directories": sorted(expected - set(takes)),
        "unexpected_take_directories": sorted(set(takes) - expected),
        "extracted_files": len(files),
        "extracted_bytes": sum(p.stat().st_size for p in files),
        "documentation_licence_schema_checksum_candidates": special,
        "metadata_file_count": len(metadata),
        "metadata_examples": metadata[:8],
        "local_integrity_manifest": str(manifest),
        "local_integrity_manifest_sha256": sha256_file(manifest),
        "official_checksum_verification": "pending local documentation inspection",
        "full_scientific_audit_performed": False,
    }
    (REPORTS / "DATASET_REGISTRATION.json").write_text(
        json.dumps(registration, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in registration.items() if k not in ("take_directories", "resources")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
