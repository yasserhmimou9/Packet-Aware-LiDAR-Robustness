"""Prevent cutoff inflation,duplicate papers and private-source archive disclosure."""

import zipfile

import pytest

from lidar_debias.literature.package import make_manifest
from lidar_debias.literature.targeted import MANIFEST, allowed, check_reference_rows, verify_archive


def reference(**overrides):
    return {
        "id": "B",
        "title": "A distinct paper",
        "authors": "A Author",
        "year": 2025,
        "venue": "Journal",
        "review_level": "ABSTRACT_ONLY",
        "doi": "10.1/paper",
        "eligible_at_cutoff": "True",
        "original_date_metadata": '"2025/12/09"',
        "edition_and_access_limits": "Dated author preprint",
        **overrides,
    }


def test_future_issue_not_backdated_from_doi():
    row = reference(
        year=2027,
        doi="10.1016/j.inffus.2026.104809",
        original_date_metadata='{"published-print":[[2027,3]]}',
    )
    with pytest.raises(ValueError, match="cutoff"):
        check_reference_rows([row], [])
    row["eligible_at_cutoff"] = "False"
    assert check_reference_rows([row], [])["eligible"] == 0


def test_partial_cutoff_year_not_automatically_included():
    with pytest.raises(ValueError, match="cutoff"):
        check_reference_rows([reference(original_date_metadata='"2026"')], [])


def test_duplicate_preprint_journal_title_rejected():
    with pytest.raises(ValueError, match="Duplicate work"):
        check_reference_rows([reference()], [{"title": "A distinct PAPER!"}])


def test_duplicate_doi_rejected_even_if_titles_differ():
    with pytest.raises(ValueError, match="Duplicate DOI"):
        check_reference_rows([reference(), reference(id="B2", title="Different edition")], [])


def test_prior_catalogue_doi_reuse_not_counted_as_addition():
    with pytest.raises(ValueError, match="Duplicate DOI"):
        check_reference_rows([reference()], [{"title": "Old title variant", "doi": "10.1/paper"}])


@pytest.mark.parametrize(
    "name",
    [
        "outputs/phase_002b/sources/decoder.js",
        "outputs/phase_002b/literature/B001.pdf",
        "reports/phase_001/participant.csv",
        "data/raw/take/calibration.json",
        "reports/phase_002b/private.local.json",
        "src/../raw.py",
        "src\\raw.py",
        "reports/phase_002b/third_party.hpp",
        "reports/phase_002b/paper.pdf",
    ],
)
def test_private_and_third_party_payload_excluded(name):
    assert not allowed(name)


def test_valid_hash_does_not_authorize_cached_source_payload(tmp_path):
    path = tmp_path / "review.zip"
    payload = {"outputs/phase_002b/source.js": b"copyright source"}
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
        archive.writestr(MANIFEST, make_manifest(payload))
    with pytest.raises(ValueError, match="Forbidden"):
        verify_archive(path)


def test_modified_payload_detected(tmp_path):
    path = tmp_path / "review.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AGENTS.md", b"modified")
        archive.writestr(MANIFEST, make_manifest({"AGENTS.md": b"original"}))
    with pytest.raises(ValueError, match="Manifest mismatch"):
        verify_archive(path)
