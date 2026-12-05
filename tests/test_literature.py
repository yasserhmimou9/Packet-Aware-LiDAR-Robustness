"""Meaningful review integrity, date, source identity and package-boundary checks."""

import hashlib
import zipfile

import pytest

from lidar_debias.literature import sources
from lidar_debias.literature.package import MANIFEST, allowed, make_manifest, verify_bundle
from lidar_debias.literature.review import (
    CRITERIA,
    WEIGHTS,
    check_preservation,
    cutoff_status,
    date_parts,
    weight_scenarios,
    weighted_score,
)
from lidar_debias.literature.sources import bib_fields, crossref_metadata, parse_primary_html


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([2026, 11, 30], "WITHIN_CUTOFF"),
        ([2026, 12, 1], "AFTER_CUTOFF"),
        ([2026, 11], "WITHIN_CUTOFF"),
        ([2026], "PARTIAL_DATE_REQUIRES_PRIMARY_CHECK"),
        ([2025], "WITHIN_CUTOFF"),
        ([], "UNRESOLVED_DATE"),
    ],
)
def test_cutoff_precision(parts, expected):
    assert cutoff_status(parts) == expected


def test_crossref_subtitle_and_issue_date():
    meta = crossref_metadata(
        {
            "title": ["Leakage in data mining"],
            "subtitle": ["Formulation, detection, and avoidance"],
            "author": [{"given": "A", "family": "B"}],
            "published-print": {"date-parts": [[2012, 10]]},
            "container-title": ["Journal"],
        }
    )
    assert meta["title"] == "Leakage in data mining: Formulation, detection, and avoidance"
    assert date_parts(meta["publication_date_source"]) == [2012, 10]
    assert meta["authors"] == ["A B"]


def test_nested_bibtex_and_primary_identity():
    text = (
        "@x{key,\n title = {Point {4D} Transformer},\n author = {A and B},"
        "\n year = {2021},\n booktitle = {CVPR}}"
    )
    assert bib_fields(text)["title"] == "Point {4D} Transformer"
    result = parse_primary_html(text.encode(), "https://example.org/paper")
    assert result["title"] == "Point 4D Transformer"
    assert result["authors"] == ["A", "B"]


def test_weight_sensitivity_normalization_and_dominance():
    a = dict.fromkeys(CRITERIA, 3)
    c = {**a, "defensibility": 4}
    for weights in weight_scenarios().values():
        assert sum(weights.values()) == pytest.approx(1)
        assert min(weights.values()) >= 0
        assert weighted_score(c, weights) >= weighted_score(a, weights)
    assert sum(WEIGHTS.values()) == pytest.approx(1)


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):
        weighted_score(dict.fromkeys(CRITERIA, 3), dict.fromkeys(CRITERIA, 0.5))


@pytest.mark.parametrize(
    ("title", "publication_date", "expected"),
    [
        ("Relevant point sequence method", "2026/11/30", True),
        ("Relevant point sequence method", "2026/12/01", False),
        ("Unrelated mathematical theorem", "2020/01/01", False),
    ],
)
def test_verifier_rejects_future_or_wrong_identity(
    monkeypatch, tmp_path, title, publication_date, expected
):
    html = (
        f'<meta name="citation_title" content="{title}">'
        '<meta name="citation_author" content="Author A">'
        f'<meta name="citation_date" content="{publication_date}">'
        '<meta name="citation_conference_title" content="Primary Proceedings">'
    )
    monkeypatch.setattr(sources, "retrieve", lambda *args, **kwargs: (html.encode(), {}))
    result = sources.verify_seed(
        {"id": "X", "title": "Relevant point sequence method", "url": "https://example.org/paper"},
        tmp_path,
    )
    assert result["bibliography_verified"] is expected


def test_preservation_detects_change(tmp_path):
    target = tmp_path / "previous.md"
    target.write_bytes(b"original")
    baseline = {"previous.md": hashlib.sha256(b"original").hexdigest()}
    assert check_preservation(tmp_path, baseline)["previous.md"] == "UNCHANGED"
    target.write_bytes(b"changed")
    assert check_preservation(tmp_path, baseline)["previous.md"] == "CHANGED_OR_MISSING"


@pytest.mark.parametrize(
    "name",
    [
        "outputs/phase_002/fulltexts/R001.txt",
        "references/paper.pdf",
        "data/raw/take.pcd",
        ".venv/lib/source.py",
        "reports/phase_001/participant.csv",
        "reports/phase_002/secret.local.json",
        "../escape.py",
        "C:/secret.py",
        "reports/phase_002/nested/cache.txt",
        "src/__pycache__/payload.py",
    ],
)
def test_archive_forbidden_paths(name):
    assert not allowed(name)


def test_archive_tampering_detected(tmp_path):
    target = tmp_path / "bundle.zip"
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("AGENTS.md", b"changed")
        archive.writestr(MANIFEST, make_manifest({"AGENTS.md": b"original"}))
    with pytest.raises(ValueError, match="manifest mismatch"):
        verify_bundle(target)


def test_archive_rejects_forbidden_payload_even_with_valid_hash(tmp_path):
    target = tmp_path / "bundle.zip"
    payload = {"outputs/phase_002/fulltexts/R001.txt": b"copyright text"}
    with zipfile.ZipFile(target, "w") as archive:
        for name, content in payload.items():
            archive.writestr(name, content)
        archive.writestr(MANIFEST, make_manifest(payload))
    with pytest.raises(ValueError, match="Forbidden entry"):
        verify_bundle(target)
