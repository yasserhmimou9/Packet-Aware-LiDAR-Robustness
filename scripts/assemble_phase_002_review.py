"""Assemble original review tables from verified public metadata and explicit reviewer notes."""

import json
from collections import Counter
from pathlib import Path

from lidar_debias.literature.review import (
    CRITERIA,
    UNKNOWN,
    cutoff_status,
    date_parts,
    read_json,
    sha256,
    weight_scenarios,
    weighted_score,
    write_csv,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase_002"
FIELDS = (
    "problem",
    "sensor_modality",
    "dataset_characteristics",
    "participants",
    "environments",
    "input_representation",
    "spatial_architecture",
    "temporal_architecture",
    "missing_observations",
    "irregular_timestamps",
    "quality_estimation",
    "robustness_evaluation",
    "uncertainty_abstention",
    "partitioning",
    "metrics",
    "main_contribution",
    "limitations",
    "code_availability",
    "external_pretraining",
    "relevance",
)


def assemble():
    if (REPORT / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed review; use a new revision")
    private_metadata = ROOT / "outputs/phase_002/verified_metadata.json"
    verified = read_json(
        private_metadata if private_metadata.exists() else REPORT / "BIBLIOGRAPHIC_EVIDENCE.json"
    )
    notes_config = read_json(ROOT / "configs/phase_002_evidence_notes.json")
    notes = notes_config["notes"]
    references, matrix, screening, searches = [], [], [], []
    bib = []
    for record in verified:
        rid = record["id"]
        meta = dict(record["metadata"])
        for query in record["search_queries"]:
            searches.append(
                {
                    "date": "2026-11-30",
                    "source": query["source"],
                    "query_or_url": query["query"],
                    "available_result_count": query["available_result_count"],
                    "returned_records": query["visible_results"],
                    "filter": (
                        "Exact title/author/year/venue and domain relevance;"
                        "no automatic title-only acceptance"
                    ),
                    "record_type": "METADATA_QUERY",
                    "evidence": query["url"],
                }
            )
        passed = bool(record["bibliography_verified"]) and rid not in {"R027", "R055"}
        reason = "Verified bibliographic edition;relevant to declared domain"
        if rid == "R027":
            reason = (
                "Author draft investigated separately;placeholder venue/arXiv citation "
                "unresolved;wrong search matches rejected;not counted as publication"
            )
        if rid == "R055":
            reason = (
                "AdaFocus query returned different CoViFocus title;identity unverified;"
                "excluded,not treated as a verified competitor"
            )
        if rid == "R013":
            reason = (
                "Initial PointLSTM title/PointStack match rejected;"
                "correct primary CVPR2020 title verified"
            )
        screening.append(
            {
                "candidate_id": rid,
                "row_type": "CANDIDATE",
                "queried_title": record["title"],
                "resolved_title": meta.get("title", ""),
                "decision": "INCLUDE" if passed else "EXCLUDE_FROM_VERIFIED_CORPUS",
                "reason": reason,
                "domain": record["domain"],
                "title_similarity": record["title_similarity"],
                "evidence_url": meta.get("official_url", ""),
            }
        )
        if not passed:
            continue
        note = notes[rid]
        level = note.get(
            "level",
            record.get(
                "review_level_hint",
                "ABSTRACT_ONLY" if meta.get("abstract", "").strip() else "METADATA_ONLY",
            ),
        )
        source = note.get("source_url") or meta.get("pdf_url") or meta["official_url"]
        if source.startswith("http://"):
            source = source.replace("http://", "https://", 1)
        date_note = "Bibliographic edition date;arXiv date is not a verified conference date"
        if rid == "R005":
            meta.update(
                year=2021,
                venue="International Conference on Learning Representations (ICLR)",
                official_url=note["source_url"],
            )
            date_note = (
                "ICLR2021 heading verified on primary PDF;"
                "arXiv2205.13713 is a later2022 deposit,not publication year"
            )
        if rid == "R007":
            date_note = (
                "TPAMI45(2),2023 issue;2022 appears in DOI/author manuscript "
                "and is not the issue year"
            )
        cutoff = cutoff_status(date_parts(meta.get("publication_date_source", "")))
        if cutoff != "WITHIN_CUTOFF":
            raise ValueError(f"Unresolved cutoff for {rid}: {cutoff}")
        ref = {
            "id": rid,
            "title": meta["title"],
            "authors": "; ".join(meta["authors"]),
            "year": meta["year"],
            "venue": meta["venue"],
            "doi": meta.get("doi", ""),
            "official_url": meta["official_url"],
            "review_source_url": source,
            "date_precision_and_edition": date_note,
            "original_date_metadata": json.dumps(
                meta["publication_date_source"], ensure_ascii=False
            ),
            "cutoff_status": cutoff,
            "review_level": level,
            "publication_status": "ARXIV_EDITION_NO_PEER_REVIEW_INFERRED"
            if "arxiv" in meta["venue"].lower()
            else "PUBLISHER_OR_PROCEEDINGS_RECORD_VERIFIED",
            "domain": record["domain"],
            "close_method_or_task_relation": rid in notes_config["close_ids"],
            "verification": "BIBLIOGRAPHY_VERIFIED;AUTHOR_CLAIMS_NOT_REPLICATED",
            "metadata_evidence_sha256": ";".join(
                e.get("sha256", "") for e in record["evidence"] if e.get("sha256")
            ),
        }
        references.append(ref)
        location = note.get(
            "location",
            "Author abstract in official record/Crossref"
            if level == "ABSTRACT_ONLY"
            else "Bibliographic record/title only",
        )
        matrix.append(
            {
                **{
                    k: ref[k]
                    for k in (
                        "id",
                        "title",
                        "authors",
                        "year",
                        "venue",
                        "doi",
                        "official_url",
                        "domain",
                    )
                },
                **{field: note.get(field, UNKNOWN) for field in FIELDS},
                "evidence_location": location,
                "evidence_url": source,
                "field_evidence_map": json.dumps(
                    {field: location for field in FIELDS if field in note}, ensure_ascii=False
                ),
                "review_level": level,
                "verification_status": ref["verification"],
                "independent_replication": "NONE;NO_MODELS_TRAINED",
                "close_method_or_task_relation": ref["close_method_or_task_relation"],
            }
        )
        journals = {
            "R003",
            "R007",
            "R017",
            "R019",
            "R020",
            "R021",
            "R022",
            "R033",
            "R042",
            "R049",
            "R051",
            "R058",
            "R062",
            "R063",
            "R064",
            "R065",
            "R066",
            "R068",
            "R069",
        }
        typ = (
            "misc"
            if "arxiv" in meta["venue"].lower()
            else "article"
            if rid in journals
            else "inproceedings"
        )

        def clean(value):
            return (
                str(value).replace("{", "").replace("}", "").replace("&", r"\&").replace("%", r"\%")
            )

        fields = {
            "title": meta["title"],
            "author": " and ".join(meta["authors"]),
            "year": meta["year"],
            "howpublished"
            if typ == "misc"
            else "journal"
            if typ == "article"
            else "booktitle": meta["venue"],
            "url": meta["official_url"],
            "note": date_note,
        }
        if meta.get("doi"):
            fields["doi"] = meta["doi"]
        bib.append(
            "@"
            + typ
            + "{"
            + rid
            + ",\n"
            + ",\n".join("  " + key + " = {" + clean(value) + "}" for key, value in fields.items())
            + "\n}\n"
        )
    initial = [
        '"LeaF" "point cloud" action recognition',
        '"Mamba4D" point cloud',
        '"3DinAction" human actions',
        '"LiDAR" "human activity recognition" 2025 2026 quality sparse',
        'site:openaccess.thecvf.com "LeaF" "Learning Frames"',
        'site:openaccess.thecvf.com "3DinAction"',
        'site:openaccess.thecvf.com "PST" "Transformer" point',
        'site:openaccess.thecvf.com "point" "corruptions" benchmark',
    ]
    for query in initial:
        searches.append(
            {
                "date": "2026-11-30",
                "source": "Web discovery index",
                "query_or_url": query,
                "available_result_count": "NOT_EXPOSED",
                "returned_records": "NOT_RETAINED",
                "filter": "Primary source follow-up;relevance across A–L;cutoff2026-11-30",
                "record_type": "SESSION_QUERY_RECONSTRUCTED",
                "evidence": "Query text recovered from session;initial result payload not retained",
            }
        )
    for path in sorted((ROOT / "outputs/phase_002/search").glob("web_*.json")):
        batch = read_json(path)
        for query in batch.get("queries", batch.get("urls", [])):
            searches.append(
                {
                    "date": "2026-11-30",
                    "source": "Web discovery index",
                    "query_or_url": query,
                    "available_result_count": "NOT_EXPOSED",
                    "returned_records": "NOT_EXPOSED_PER_QUERY",
                    "filter": (
                        "Primary-source resolution;cutoff2026-11-30;"
                        "reject irrelevant/duplicate records"
                    ),
                    "record_type": "LOGGED_WEB_QUERY_OR_OPEN",
                    "evidence": (
                        f"Private response hash {sha256(path)};"
                        "primary links retained in evidence matrix"
                    ),
                }
            )
    for record in verified:
        for item in record["evidence"]:
            searches.append(
                {
                    "date": "2026-11-30",
                    "source": "Public metadata endpoint",
                    "query_or_url": item["url"],
                    "available_result_count": "NOT_APPLICABLE_RETRIEVAL",
                    "returned_records": "ONE_RESPONSE_OR_ACCESS_FAILURE",
                    "filter": "Title/authors/date/venue identity;no training data",
                    "record_type": "SOURCE_RETRIEVAL",
                    "evidence": item.get("sha256", item.get("error", "")),
                }
            )
    # Preserve corrections as attempts,not additional unique papers.
    for rid, title, reason in [
        (
            "R013",
            "PointLSTM: Moving Point Processing and Aggregation",
            "Wrong PointStack Crossref hit rejected;corrected title subsequently included",
        ),
        (
            "R027",
            "https://arxiv.org/abs/2211.12203",
            (
                "Unrelated mathematical paper;guessed identifier rejected;"
                "author draft separately investigated"
            ),
        ),
    ]:
        screening.append(
            {
                "candidate_id": rid,
                "row_type": "REJECTED_LOOKUP_ATTEMPT",
                "queried_title": title,
                "resolved_title": "UNRELATED_RECORD_NOT_CITED",
                "decision": "REJECT_ATTEMPT",
                "reason": reason,
                "domain": "C" if rid == "R013" else "K",
                "title_similarity": "NOT_APPLICABLE",
                "evidence_url": "",
            }
        )
        searches.append(
            {
                "date": "2026-11-30",
                "source": "Initial lookup correction",
                "query_or_url": title,
                "available_result_count": "NOT_RETAINED",
                "returned_records": "NOT_RETAINED",
                "filter": "Reject incorrect identity",
                "record_type": "RECONSTRUCTED_REJECTED_ATTEMPT",
                "evidence": reason,
            }
        )
    search_snapshot = ROOT / "configs/phase_002_search_records.json"
    if not private_metadata.exists() and search_snapshot.exists():
        searches = read_json(search_snapshot)
    write_csv(REPORT / "VERIFIED_REFERENCES.csv", references)
    write_csv(REPORT / "RELATED_WORK_MATRIX.csv", matrix)
    write_csv(REPORT / "SCREENING_LOG.csv", screening)
    write_csv(REPORT / "SEARCH_LOG.csv", searches)
    (REPORT / "references.bib").write_text("\n".join(bib), encoding="utf-8")
    candidates = read_json(ROOT / "configs/phase_002_candidate_scores.json")["candidates"]
    comparison = []
    sensitivity = []
    for row in candidates:
        scores = {c: row[c] for c in CRITERIA}
        comparison.append({**row, "weighted_score_1_to_5": round(weighted_score(scores), 4)})
    for name, weights in weight_scenarios().items():
        scores = {
            row["direction"]: weighted_score({c: row[c] for c in CRITERIA}, weights)
            for row in candidates
        }
        eligible = [row["direction"] for row in candidates if row["essential_claim_supported"]]
        winner = max(eligible, key=lambda d: scores[d])
        sensitivity.append(
            {
                "scenario": name,
                **{c: weights[c] for c in CRITERIA},
                **scores,
                "eligible_winner": winner,
                "D_gate": "REJECTED_REGARDLESS_OF_SCORE",
            }
        )
    write_csv(REPORT / "CANDIDATE_COMPARISON.csv", comparison)
    write_csv(REPORT / "WEIGHT_SENSITIVITY.csv", sensitivity)
    summary = {
        "verified_references": len(references),
        "review_levels": dict(Counter(r["review_level"] for r in references)),
        "close_method_or_task_relations": sum(
            r["close_method_or_task_relation"] for r in references
        ),
        "recent_2025_2026": sum(r["year"] >= 2025 for r in references),
        "unique_screened_candidates": len(verified),
        "excluded_unique_candidates": 2,
        "search_log_rows": len(searches),
        "weight_scenarios": len(sensitivity),
        "source_reading_not_exhaustive": True,
    }
    (REPORT / "REVIEW_COUNTS.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    assemble()
