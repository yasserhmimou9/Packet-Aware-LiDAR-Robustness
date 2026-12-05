"""Protect the sanitized review boundary and integrity verification."""

import importlib.util
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "build_review", Path(__file__).resolve().parents[1] / "scripts/build_review.py"
)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


def test_allowlist_excludes_sensitive_and_raw_files(tmp_path):
    files = [
        "README.md",
        "src/lidar_debias/a.py",
        "data/raw/README.md",
        "data/raw/a.pcd",
        "references/paper.pdf",
        ".env",
        ".venv/secret.py",
        "reports/phase_000/RAW_FILES_SHA256.local.txt",
        "docs/private.key",
        "reports/phase_000/ACCEPTANCE.json",
        "src/lidar_debias.egg-info/SOURCES.txt",
    ]
    for name in files:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("test")
    actual = {p.relative_to(tmp_path).as_posix() for p in review.review_paths(tmp_path)}
    assert actual == {
        "README.md",
        "src/lidar_debias/a.py",
        "data/raw/README.md",
        "reports/phase_000/ACCEPTANCE.json",
    }


def test_sanitization_of_plain_and_json_profile_paths():
    for separator in (b"\\", b"\\\\", b"/"):
        value = separator.join([b"C:", b"Users", b"someone", b"python.exe"])
        clean = review.sanitize(value)
        assert b"someone" not in clean
        assert b"<USER_PROFILE>" in clean


def test_bundle_detects_tampering(tmp_path):
    target = tmp_path / "review.zip"
    data = {"README.md": b"safe"}
    with zipfile.ZipFile(target, "w") as z:
        z.writestr("README.md", b"tampered")
        z.writestr(review.MANIFEST, review.make_manifest(data))
    with pytest.raises(ValueError, match="manifest mismatch"):
        review.verify_bundle(target)
