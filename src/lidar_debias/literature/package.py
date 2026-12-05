"""Strict allowlist and exact-byte manifest for the Phase 002 review archive."""

import hashlib
import re
import zipfile
from pathlib import Path

MANIFEST = "reports/phase_002/FILE_MANIFEST_SHA256.txt"
ROOT_FILES = {"AGENTS.md", "pyproject.toml", "uv.lock", ".gitignore", ".gitattributes"}


def allowed(name):
    parts = name.split("/")
    if any(part in {"..", ".", "", "__pycache__"} for part in parts):
        return False
    if "\\" in name or ":" in name or ".local." in name or name == MANIFEST:
        return False
    if name in ROOT_FILES or name == "docs/decisions/PHASE_002_AUTHORIZATION.md":
        return True
    suffix = Path(name).suffix
    if parts[0] in {"src", "scripts", "tests"} and suffix == ".py":
        return not any(part.endswith(".egg-info") for part in parts)
    if parts[0] == "configs" and len(parts) == 2 and suffix in {".yaml", ".json"}:
        return True
    return (
        len(parts) == 3
        and parts[:2] == ["reports", "phase_002"]
        and suffix in {".md", ".json", ".csv", ".bib", ".txt"}
    )


def review_paths(root):
    candidates = [root / name for name in ROOT_FILES]
    candidates.append(root / "docs/decisions/PHASE_002_AUTHORIZATION.md")
    for directory in ("src", "scripts", "tests", "configs", "reports/phase_002"):
        candidates.extend((root / directory).rglob("*"))
    return sorted(
        path
        for path in set(candidates)
        if path.is_file()
        and not path.is_symlink()
        and not any(p.is_symlink() for p in path.parents if p != root.parent)
        and allowed(path.relative_to(root).as_posix())
    )


def sanitize(payload):
    text = payload.decode("utf-8-sig")
    text = re.sub(r"(?i)C:[/\\]+Users[/\\]+[^/\\\s\"']+", "<USER_PROFILE>", text)
    text = re.sub(r"#!sandbox\.\{[^}]+\}", "<SANDBOX>", text)
    return text.encode("utf-8")


def make_manifest(payload):
    return "".join(
        f"{hashlib.sha256(content).hexdigest()}  {name}\n"
        for name, content in sorted(payload.items())
    ).encode("utf-8")


def verify_bundle(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP entry")
        if archive.testzip():
            raise ValueError("ZIP CRC failure")
        payload = {name: archive.read(name) for name in names if name != MANIFEST}
        if archive.read(MANIFEST) != make_manifest(payload):
            raise ValueError("ZIP manifest mismatch")
        for name, content in payload.items():
            if not allowed(name):
                raise ValueError(f"Forbidden entry: {name}")
            if re.search(rb"(?i)C:[/\\]+Users[/\\]+", content):
                raise ValueError(f"Unredacted profile path: {name}")
    return {
        "files": len(names),
        "manifest_entries": len(payload),
        "crc_ok": True,
        "manifest_ok": True,
        "strict_allowlist_ok": True,
        "profile_paths_redacted": True,
    }


def build_bundle(root, output):
    if output.exists():
        raise FileExistsError("Preserve completed archive;use an authorized revision")
    originals = {
        path.relative_to(root).as_posix(): path.read_bytes() for path in review_paths(root)
    }
    (root / MANIFEST).write_bytes(make_manifest(originals))
    payload = {name: sanitize(content) for name, content in originals.items()}
    payload[MANIFEST] = make_manifest(payload)
    temporary = root / "outputs/phase_002/review_bundle.pending.zip"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    if temporary.exists():
        raise FileExistsError("Investigate existing pending bundle before retrying")
    with zipfile.ZipFile(
        temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for name, content in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 30, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    verify_bundle(temporary)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(output)
    result = verify_bundle(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    result.update(sha256=digest, bytes=output.stat().st_size)
    return result
