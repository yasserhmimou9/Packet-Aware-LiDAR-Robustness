"""Strict review boundary: explicit reviewed aggregates, no recursive output inclusion."""

import hashlib
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

FORBIDDEN_SUFFIXES = {".pcd", ".pcap", ".rar", ".bin", ".npy", ".npz", ".key", ".pem"}


def validate_review_name(name):
    path = PurePosixPath(name)
    sensitive = (
        "frame_inventory",
        "take_inventory",
        "participant_distribution",
        "acquisition_distribution",
        "spatial_coverage",
        "spatial_take",
        "holdout_candidates",
        "representative_geometry",
        "recording_order",
        "track_availability_recordings",
        "acquisition_chronology",
        "sensor_distance_density",
    )
    if (
        path.is_absolute()
        or ".." in path.parts
        or ":" in name
        or "\\" in name
        or path.suffix.lower() in FORBIDDEN_SUFFIXES
        or any(part in {"raw", ".venv", ".uv-cache", "__pycache__"} for part in path.parts)
        or name.startswith(("outputs/", "references/"))
        or ".local." in name
        or any(term in path.stem.lower() for term in sensitive)
    ):
        raise ValueError(f"Forbidden review member: {name}")


def sanitize_text(content):
    text = content.decode("utf-8-sig")
    text = re.sub(r"(?i)C:[/\\]+Users[/\\]+[^/\\\s\"']+", "<USER_PROFILE>", text)
    text = re.sub(r"#!sandbox\.\{[^}]+\}", "<SANDBOX>", text)
    return text.encode("utf-8")


def payload_manifest(payload):
    return "".join(
        f"{hashlib.sha256(value).hexdigest()}  {name}\n" for name, value in sorted(payload.items())
    ).encode("utf-8")


def write_review_archive(output: Path, payload: dict[str, bytes]):
    if output.exists():
        raise FileExistsError("Preserve completed review artifacts; use a new revision")
    manifest_name = "reports/phase_001/FILE_MANIFEST_SHA256.txt"
    if manifest_name in payload:
        raise ValueError("Manifest is generated, never supplied")
    for name in payload:
        validate_review_name(name)
    payload = dict(payload)
    payload[manifest_name] = payload_manifest(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(payload.items()):
            info = zipfile.ZipInfo(name, (2026, 11, 30, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC failure")
        actual = {name: archive.read(name) for name in archive.namelist() if name != manifest_name}
        if archive.read(manifest_name) != payload_manifest(actual):
            raise ValueError("ZIP manifest mismatch")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    return {"files": len(payload), "sha256": digest, "crc_ok": True, "manifest_ok": True}


def validate_aggregate_records(rows, forbidden_fields):
    """Fail closed on detailed identifiers/coordinates before exporting a reviewed table."""
    for row in rows:
        if forbidden := set(row) & set(forbidden_fields):
            raise ValueError(f"Detailed fields forbidden in aggregate review: {sorted(forbidden)}")
    return json.loads(json.dumps(rows, allow_nan=False))
