"""Assemble targeted bibliographic and source evidence;never read participant recordings."""

import csv
import hashlib
import json
from pathlib import Path

from lidar_debias.literature.review import read_json, write_csv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase_002b"
OUT = ROOT / "outputs/phase_002b"


def assemble():
    if (REPORT / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed phase")
    config = read_json(ROOT / "configs/phase_002b_review.json")
    records, references, searches = [], [], []
    for seed in read_json(ROOT / "configs/phase_002b_reference_seeds.json"):
        rid = seed["id"]
        private = OUT / f"literature/{rid}_record.json"
        if private.exists():
            record = read_json(private)
        else:
            record = next(
                r for r in read_json(REPORT / "BIBLIOGRAPHIC_EVIDENCE.json") if r["id"] == rid
            )
        meta = dict(record["metadata"])
        note = config["notes"][rid]
        # Keep public bibliographic metadata,not abstracts or copyrighted full texts.
        meta.pop("abstract", None)
        clean_record = {**record, "metadata": meta}
        records.append(clean_record)
        references.append(
            {
                "id": rid,
                "title": meta["title"],
                "authors": "; ".join(note.get("authors_override", meta["authors"])),
                "year": meta["year"],
                "venue": note.get("venue_override", meta["venue"]),
                "doi": meta.get("doi", ""),
                "official_metadata_url": meta["official_url"],
                "reviewed_source_url": note["source_url"],
                "publication_status": note["publication_status"],
                "eligible_at_cutoff": note["eligible"],
                "cutoff": "2026-11-30",
                "review_level": note["review_level"],
                "evidence_location": note["evidence"],
                "already_contributes": note["already_solves"],
                "unresolved_local_question": note["remaining_question"],
                "edition_and_access_limits": note["edition_note"],
                "verification": "PRIMARY_OR_PUBLISHER_METADATA_IDENTITY_VERIFIED;NO_REPLICATION",
                "original_date_metadata": json.dumps(meta["publication_date_source"]),
                "source_sha256": ";".join(
                    x.get("sha256", "") for x in record["evidence"] if x.get("sha256")
                ),
            }
        )
        for query in record.get("search_queries", []):
            searches.append(
                {
                    "date": "2026-11-30",
                    "source": query["source"],
                    "query_or_url": query["query"],
                    "available_result_count": query["available_result_count"],
                    "returned_records": query["visible_results"],
                    "filter": "Exact identity,edition,cutoff,and direct relevance",
                    "type": "METADATA_QUERY",
                    "response_sha256": "",
                }
            )
    (REPORT / "BIBLIOGRAPHIC_EVIDENCE.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    for path in sorted((OUT / "search").glob("*.json")):
        batch = read_json(path)
        for query in batch.get("queries", batch.get("urls", [])):
            searches.append(
                {
                    "date": "2026-11-30",
                    "source": "Web discovery index",
                    "query_or_url": query,
                    "available_result_count": "NOT_EXPOSED_PER_QUERY",
                    "returned_records": "NOT_EXPOSED_PER_QUERY",
                    "filter": (
                        "Primary research;packet/beam/selection mechanism;no duplicate editions"
                    ),
                    "type": "SEARCH" if "queries" in batch else "PRIMARY_OPEN",
                    "response_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    initial = OUT / "literature/verification.json"
    if initial.exists():
        seen = {(str(r["source"]), str(r["query_or_url"])) for r in searches}
        for record in read_json(initial):
            for query in record.get("search_queries", []):
                key = (query["source"], query["query"])
                if key not in seen:
                    searches.append(
                        {
                            "date": "2026-11-30",
                            "source": query["source"],
                            "query_or_url": query["query"],
                            "available_result_count": query["available_result_count"],
                            "returned_records": query["visible_results"],
                            "filter": "Initial edition/date check retained after resolution",
                            "type": "INITIAL_METADATA_QUERY",
                            "response_sha256": "",
                        }
                    )
                    seen.add(key)
    snapshot = ROOT / "configs/phase_002b_search_snapshot.json"
    if not (OUT / "search").exists() and snapshot.exists():
        searches = read_json(snapshot)
    write_csv(REPORT / "TARGETED_SEARCH_LOG.csv", searches)
    snapshot.write_text(json.dumps(searches, indent=2) + "\n", encoding="utf-8")
    write_csv(REPORT / "ADDITIONAL_VERIFIED_REFERENCES.csv", references)
    reused_ids = {
        "R026",
        "R032",
        "R017",
        "R033",
        "R039",
        "R040",
        "R044",
        "R045",
        "R046",
        "R047",
        "R048",
        "R049",
        "R063",
        "R064",
        "R065",
        "R066",
        "R070",
        "R071",
        "R072",
    }
    prior = ROOT / "reports/phase_002/VERIFIED_REFERENCES.csv"
    if not prior.exists():
        prior = REPORT / "REUSED_REFERENCES.csv"
    with prior.open(encoding="utf-8", newline="") as f:
        reused = [r for r in csv.DictReader(f) if r["id"] in reused_ids]
    write_csv(REPORT / "REUSED_REFERENCES.csv", reused)
    counts = {
        "additional_verified_bibliographic_records": len(references),
        "eligible_additions": sum(r["eligible_at_cutoff"] for r in references),
        "post_cutoff_or_unresolved_watchlist": sum(not r["eligible_at_cutoff"] for r in references),
        "eligible_targeted_full_text_reviews": sum(
            r["eligible_at_cutoff"] and r["review_level"] == "FULL_TEXT_TARGETED"
            for r in references
        ),
        "reused_prior_references": len(reused),
        "historical_catalogue_unchanged": 70,
        "search_log_rows": len(searches),
        "search_not_exhaustive": True,
    }
    (REPORT / "REVIEW_COUNTS.json").write_text(
        json.dumps(counts, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    assemble()
