"""Schema inventory, parsing and explicit consistency discrepancies."""

import json
from collections import Counter
from pathlib import Path, PurePosixPath

from .common import issue


def safe_reference(take_root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("Invalid relative PCD reference")
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("PCD reference escapes recording")
    target = take_root / relative
    if not target.resolve().is_relative_to(take_root.resolve()):
        raise ValueError("PCD reference escapes recording")
    return target


def duplicate_values(values):
    return {str(value): count for value, count in Counter(values).items() if count > 1}


def compare_fields(first, second, fields):
    return {
        field: (first.get(field), second.get(field))
        for field in fields
        if first.get(field) != second.get(field)
    }


def schema_inventory(value, counts, prefix=""):
    kind = "null" if value is None else type(value).__name__
    counts[prefix or "$", kind] += 1
    if isinstance(value, dict):
        for key, item in value.items():
            schema_inventory(item, counts, f"{prefix}.{key}".lstrip("."))
    elif isinstance(value, list):
        for item in value:
            schema_inventory(item, counts, prefix + "[]")


def read_json(path, issues, take):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object")
        return value
    except (OSError, ValueError) as exc:
        issue(issues, "HIGH", "metadata_unreadable_or_malformed", take, field=path.name, detail=exc)
        return {}


def read_jsonl(path, issues, take):
    values = []
    try:
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("Expected JSON object")
                    values.append(value)
                except ValueError as exc:
                    issue(issues, "HIGH", "malformed_jsonl_line", take, number, path.name, exc)
    except OSError as exc:
        issue(issues, "HIGH", "missing_or_unreadable_file", take, field=path.name, detail=exc)
    return values
