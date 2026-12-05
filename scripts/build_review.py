"""Build a small allowlisted review ZIP with sanitized report copies and hashes.

The bundle manifest hashes the sanitized payload. The local report manifest hashes
local originals. Neither manifest hashes itself or the resulting ZIP. Never include
raw data, source manuscript, environments, caches or local per-recording inventories.
"""

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "reports/phase_000/FILE_MANIFEST_SHA256.txt"
ROOT_FILES = {".gitignore", ".gitattributes", "AGENTS.md", "README.md", "pyproject.toml", "uv.lock"}
CODE_DIRS = {"docs", "src", "configs", "scripts", "tests"}
README_DIRS = {
    "data",
    "data/raw",
    "data/interim",
    "data/processed",
    "references",
    "experiments",
    "outputs",
    "reports",
    "artifacts",
    "paper",
}
SUFFIXES = {".md", ".py", ".json", ".txt", ".toml", ".yaml", ".yml", ".lock"}


def review_paths(root: Path = ROOT) -> list[Path]:
    paths = []
    candidates = [root / name for name in ROOT_FILES]
    for directory in CODE_DIRS:
        candidates.extend((root / directory).rglob("*"))
    candidates.extend((root / "reports/phase_000").glob("*"))
    candidates.extend(root / directory / "README.md" for directory in README_DIRS)
    for path in set(candidates):
        relative = path.relative_to(root)
        parts = relative.parts
        if (
            path.is_symlink()
            or not path.is_file()
            or "__pycache__" in parts
            or any(part.endswith(".egg-info") for part in parts)
        ):
            continue
        if ".local." in path.name:
            continue
        name = relative.as_posix()
        allowed = (
            name in ROOT_FILES
            or (parts[0] in CODE_DIRS and path.suffix in SUFFIXES)
            or (
                len(parts) == 3
                and parts[:2] == ("reports", "phase_000")
                and path.suffix in SUFFIXES
            )
            or (path.name == "README.md" and relative.parent.as_posix() in README_DIRS)
        )
        if allowed and name != MANIFEST:
            paths.append(path)
    return sorted(paths)


def sanitize(payload: bytes) -> bytes:
    text = payload.decode("utf-8-sig")
    # Local originals remain intact; redact Windows profiles in shared copies.
    text = re.sub(r"(?i)C:[/\\]+Users[/\\]+[^/\\\s\"']+", "<USER_PROFILE>", text)
    text = re.sub(r"#!sandbox\.\{[^}]+\}", "<SANDBOX>", text)
    return text.encode("utf-8")


def make_manifest(payload: dict[str, bytes]) -> bytes:
    return "".join(
        f"{hashlib.sha256(content).hexdigest()}  {name}\n"
        for name, content in sorted(payload.items())
    ).encode("utf-8")


def verify_bundle(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        if bad := archive.testzip():
            raise ValueError(f"ZIP CRC failure: {bad}")
        payload = {name: archive.read(name) for name in archive.namelist() if name != MANIFEST}
        if archive.read(MANIFEST) != make_manifest(payload):
            raise ValueError("Bundle checksum manifest mismatch")
        for name, content in payload.items():
            parts = Path(name).parts
            if (
                Path(name).is_absolute()
                or ".." in parts
                or name.startswith(("data/raw/WorkLiDAR-201/", "data/raw/archives/", ".venv/"))
                or Path(name).suffix.lower() in {".rar", ".pdf", ".pcd", ".pcap", ".key", ".pem"}
                or ".local." in name
            ):
                raise ValueError(f"Forbidden ZIP entry: {name}")
            if re.search(rb"(?i)C:[/\\]+Users[/\\]+", content):
                raise ValueError(f"Unsanitized profile path in {name}")
    return {
        "files": len(payload) + 1,
        "crc_ok": True,
        "manifest_ok": True,
        "profile_paths_redacted": True,
    }


def build_review(output: Path) -> dict:
    if output.exists():
        raise FileExistsError("Preserve completed artifacts; choose a new output filename")
    originals = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in review_paths()}
    (ROOT / MANIFEST).write_bytes(make_manifest(originals))
    payload = {name: sanitize(content) for name, content in originals.items()}
    payload[MANIFEST] = make_manifest(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 29, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    result = verify_bundle(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    result.update({"sha256": digest, "bytes": output.stat().st_size})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase_000_review.zip")
    args = parser.parse_args()
    print(build_review(args.output))
