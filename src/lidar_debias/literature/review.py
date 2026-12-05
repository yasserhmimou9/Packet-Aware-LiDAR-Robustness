"""Deterministic review bookkeeping; no dataset access or model execution."""

import calendar
import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path

CRITERIA = (
    "originality",
    "defensibility",
    "dataset_suitability",
    "feasibility",
    "practical_significance",
    "reproducibility",
)
WEIGHTS = dict(zip(CRITERIA, (0.25, 0.25, 0.20, 0.15, 0.10, 0.05), strict=True))
UNKNOWN = "NOT_ESTABLISHED_IN_REVIEWED_PASS"


def cutoff_status(parts, cutoff=date(2026, 11, 30)):
    """Preserve date precision; never silently pass an ambiguous cutoff-year date."""
    if not parts or len(parts) > 3:
        return "UNRESOLVED_DATE"
    year = int(parts[0])
    month = int(parts[1]) if len(parts) > 1 else 1
    day = int(parts[2]) if len(parts) > 2 else 1
    earliest = date(year, month, day)
    last_month = month if len(parts) > 1 else 12
    latest = date(
        year,
        last_month,
        int(parts[2]) if len(parts) > 2 else calendar.monthrange(year, last_month)[1],
    )
    if earliest > cutoff:
        return "AFTER_CUTOFF"
    return "WITHIN_CUTOFF" if latest <= cutoff else "PARTIAL_DATE_REQUIRES_PRIMARY_CHECK"


def date_parts(value):
    if isinstance(value, dict):
        return next((item[0] for item in value.values() if item), [])
    return [int(p) for p in re.findall(r"\d+", str(value))[:3]]


def weighted_score(scores, weights=WEIGHTS):
    if set(scores) != set(CRITERIA) or set(weights) != set(CRITERIA):
        raise ValueError("All six criteria are required")
    if abs(sum(weights.values()) - 1) > 1e-9 or any(w < 0 for w in weights.values()):
        raise ValueError("Weights must be nonnegative and sum to one")
    if any(not 1 <= score <= 5 for score in scores.values()):
        raise ValueError("Ordinal scores must be in [1,5]")
    return sum(scores[c] * weights[c] for c in CRITERIA)


def weight_scenarios():
    scenarios = {"specified": WEIGHTS, "equal": dict.fromkeys(CRITERIA, 1 / 6)}
    for criterion in CRITERIA:
        for delta in (-0.10, 0.10):
            target = max(0, WEIGHTS[criterion] + delta)
            rest_scale = (1 - target) / (1 - WEIGHTS[criterion])
            scenarios[f"{criterion}_{delta:+.2f}"] = {
                c: target if c == criterion else w * rest_scale for c, w in WEIGHTS.items()
            }
    return scenarios


def write_csv(path: Path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_preservation(root, baseline):
    return {
        rel: "UNCHANGED"
        if (root / rel).is_file() and sha256(root / rel) == expected
        else "CHANGED_OR_MISSING"
        for rel, expected in baseline.items()
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
