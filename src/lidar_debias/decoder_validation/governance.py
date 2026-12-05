"""Explicit preconditions,offline process guard and bounded metadata selection."""

import hashlib
import math
import socket
from contextlib import contextmanager


class PrerequisiteError(RuntimeError):
    pass


def execution_blockers(config, root):
    gate = config["governance"]
    missing = []
    for key in (
        "consent_conditions_established",
        "institutional_conditions_established",
        "software_use_conditions_established",
        "reviewed_source_and_dependencies",
        "isolated_local_execution_prepared",
        "no_external_transmission",
    ):
        if gate.get(key) is not True:
            missing.append(key)
    if not gate.get("supporting_evidence"):
        missing.append("documented_supporting_evidence")
    for evidence in gate.get("supporting_evidence", []):
        path = (root / evidence["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            missing.append("missing_or_outside_evidence")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != evidence.get("sha256"):
            missing.append("evidence_hash_mismatch")
    if config.get("maximum_takes") != 6:
        missing.append("maximum_six_takes_rule")
    return missing


def require_execution(config, root):
    if missing := execution_blockers(config, root):
        raise PrerequisiteError("Prerequisites not established: " + ", ".join(missing))


def select_recordings(rows, duration_field="duration_session_s"):
    """Select from audited metadata after the prerequisite gate,without match outcomes."""
    rows = sorted(rows, key=lambda row: row["take"])
    if not rows or len({r["take"] for r in rows}) != len(rows):
        raise ValueError("Nonempty unique audited take paths required")
    if any(
        not math.isfinite(float(r[duration_field])) or float(r[duration_field]) < 0 for r in rows
    ):
        raise ValueError("Finite nonnegative audited durations required")
    selected = {}
    for activity in ("standing", "walking", "sitting", "lying"):
        choices = [r for r in rows if r["activity"] == activity]
        if not choices:
            raise ValueError("Missing activity support")
        row = choices[0]
        selected.setdefault(row["take"], {"row": row, "reasons": []})["reasons"].append(
            "lexicographically_first_" + activity
        )
    for row, reason in [
        (min(rows, key=lambda r: (float(r[duration_field]), r["take"])), "shortest_duration"),
        (rows[-1], "lexicographically_last_overall"),
    ]:
        selected.setdefault(row["take"], {"row": row, "reasons": []})["reasons"].append(reason)
    if len(selected) > 6:
        raise ValueError("Pilot limit exceeded")
    return list(selected.values())


def scratch_directory(root, relative):
    root = root.resolve()
    target = (root / relative).resolve()
    allowed = (root / "outputs/phase_003a/scratch").resolve()
    if not target.is_relative_to(allowed) or target == allowed:
        raise ValueError("Write only to a new child of isolated pilot scratch")
    target.mkdir(parents=True, exist_ok=False)
    return target


@contextmanager
def deny_network():
    """Interpreter-level denial,not an OS firewall or security boundary for arbitrary code."""
    keys = ("socket", "create_connection", "getaddrinfo")
    originals = {key: getattr(socket, key) for key in keys}

    def denied(*args, **kwargs):
        raise PermissionError("Network disabled in offline pilot process")

    try:
        for key in keys:
            setattr(socket, key, denied)
        yield
    finally:
        for key, value in originals.items():
            setattr(socket, key, value)
