"""Phase 003A aggregate-only review archive and immutable-history verification."""

import hashlib
import json
import re
import zipfile
from pathlib import Path

from lidar_debias.literature.package import make_manifest, sanitize
from lidar_debias.reproducibility import sha256_file

MANIFEST = "reports/phase_003a/FILE_MANIFEST_SHA256.txt"
ROOT_FILES = {"AGENTS.md", "pyproject.toml", "uv.lock", ".gitignore", ".gitattributes"}
FIGURES = {
    "frame_counts",
    "matching_outcomes",
    "coordinate_discrepancies",
    "temporal_outcomes",
    "boundary_accounting",
    "provenance_coverage",
    "resources",
}


def allowed(name):
    parts = name.split("/")
    if any(p in {"", ".", "..", "__pycache__"} for p in parts):
        return False
    if "\\" in name or ":" in name or ".local." in name or name == MANIFEST:
        return False
    if name in ROOT_FILES or name == "docs/decisions/PHASE_003A_AUTHORIZATION.md":
        return True
    if parts[0] in {"src", "scripts", "tests"} and Path(name).suffix == ".py":
        return not any(p.endswith(".egg-info") for p in parts)
    if name == "configs/phase_003a.yaml":
        return True
    if len(parts) == 4 and parts[:3] == ["reports", "phase_003a", "figures"]:
        return Path(name).suffix == ".png" and Path(name).stem in FIGURES
    return (
        len(parts) == 3
        and parts[:2] == ["reports", "phase_003a"]
        and Path(name).suffix in {".md", ".json", ".txt"}
    )


def verify_history(root, baseline):
    """Fail on missing/changed history;never rewrite it to satisfy the check."""
    changed = [
        name
        for name, digest in baseline.items()
        if not (root / name).is_file() or sha256_file(root / name) != digest
    ]
    if changed:
        raise ValueError("Historical files changed: " + ", ".join(changed))
    return {"historical_files_verified": len(baseline), "historical_files_unchanged": True}


def review_paths(root):
    candidates = [root / name for name in ROOT_FILES]
    candidates.append(root / "docs/decisions/PHASE_003A_AUTHORIZATION.md")
    for directory in ("src", "scripts", "tests", "reports/phase_003a"):
        candidates.extend((root / directory).rglob("*"))
    candidates.append(root / "configs/phase_003a.yaml")
    return sorted(
        p
        for p in set(candidates)
        if p.is_file()
        and not p.is_symlink()
        and not any(q.is_symlink() for q in p.parents if q != root.parent)
        and allowed(p.relative_to(root).as_posix())
    )


def verify_bundle(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip():
            raise ValueError("Duplicate entry or CRC error")
        payload = {name: archive.read(name) for name in names if name != MANIFEST}
        if archive.read(MANIFEST) != make_manifest(payload):
            raise ValueError("Manifest mismatch")
        for name, content in payload.items():
            if not allowed(name):
                raise ValueError("Forbidden review entry: " + name)
            if not name.endswith(".png") and re.search(rb"(?i)C:[/\\]+Users[/\\]+", content):
                raise ValueError("Unredacted profile path: " + name)
    return {
        "files": len(names),
        "manifest_entries": len(payload),
        "crc_ok": True,
        "manifest_ok": True,
        "strict_allowlist_ok": True,
        "participant_output_directories_excluded": True,
    }


def build_bundle(root, target):
    if target.exists():
        raise FileExistsError("Preserve completed archive;use an authorized revision")
    originals = {p.relative_to(root).as_posix(): p.read_bytes() for p in review_paths(root)}
    (root / MANIFEST).write_bytes(make_manifest(originals))
    payload = {
        name: content if name.endswith(".png") else sanitize(content)
        for name, content in originals.items()
    }
    payload[MANIFEST] = make_manifest(payload)
    temporary = root / "outputs/phase_003a/review_bundle.pending.zip"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, content in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 30, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, content)
    verify_bundle(temporary)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(target)
    result = verify_bundle(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    if target.with_suffix(".zip.sha256").read_text(encoding="utf-8").split()[0] != sha256_file(
        target
    ):
        raise ValueError("Detached digest mismatch")
    result.update(sha256=digest, bytes=target.stat().st_size, detached_sha256_ok=True)
    return result


def load_baseline(root):
    return json.loads(
        (root / "reports/phase_003a/PRESERVATION_BASELINE.json").read_text(encoding="utf-8")
    )
