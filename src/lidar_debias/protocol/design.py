"""Deterministic provisional assignment and inference-contract validators."""

import hashlib
import math

CLASSES = ("standing", "walking", "sitting", "lying")
ROLES = ("train", "validation", "calibration", "test")
FORBIDDEN = {
    "activity",
    "participant_id",
    "take_id",
    "acquisition_order",
    "absolute_time",
    "tracker_semantics",
    "clean_point_count",
    "true_severity",
    "clean_geometry",
}


def rank(value, seed):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def groups(rows, size):
    rows = sorted(rows, key=lambda r: int(r["acquisition_order"]))
    run = 0
    position = 0
    previous = None
    result = []
    for row in rows:
        signature = (row["day"], row["activity"])
        if signature != previous:
            run += 1
            position = 0
        result.append(
            {**row, "run": f"run{run:02d}", "block": f"run{run:02d}_b{position // size:02d}"}
        )
        position += 1
        previous = signature
    return result


def candidate_partitions(rows, pilot, seed=20261130, size=10, embargo=1):
    if len({r["take"] for r in rows}) != len(rows):
        raise ValueError("Duplicate take")
    annotated = groups(rows, size)
    random = []
    for activity in CLASSES:
        pool = sorted(
            [r for r in annotated if r["activity"] == activity and r["take"] not in pilot],
            key=lambda r: rank(r["take"], seed),
        )
        assignments = {}
        start = 0
        for role, count in [("test", 10), ("calibration", 8), ("validation", 6)]:
            if len(pool) < start + count:
                raise ValueError("Insufficient class support")
            for row in pool[start : start + count]:
                assignments[row["take"]] = role
            start += count
        random.extend(
            {**r, "strategy": "take_stratified", "role": assignments.get(r["take"], "train")}
            for r in annotated
            if r["activity"] == activity
        )
    block = []
    members = {}
    for row in annotated:
        members.setdefault(row["block"], []).append(row)
    assignments = {}
    for activity in CLASSES:
        eligible = sorted(
            [
                name
                for name, values in members.items()
                if values[0]["activity"] == activity
                and len(values) >= 8
                and not any(v["take"] in pilot for v in values)
            ],
            key=lambda n: rank(n, seed),
        )
        if len(eligible) < 3:
            raise ValueError("Insufficient held-out class blocks")
        for role, name in zip(["test", "calibration", "validation"], eligible[:3], strict=True):
            assignments[name] = role
    for row in annotated:
        block.append(
            {
                **row,
                "strategy": "acquisition_blocks",
                "role": assignments.get(row["block"], "train"),
            }
        )
    # Purge both sides of cross-role neighboring boundaries,using original order.
    purged = set()
    for a, b in zip(block, block[1:], strict=False):
        if a["day"] == b["day"] and a["role"] != b["role"]:
            for row in block:
                if (
                    row["day"] == a["day"]
                    and min(
                        abs(int(row["acquisition_order"]) - int(a["acquisition_order"])),
                        abs(int(row["acquisition_order"]) - int(b["acquisition_order"])),
                    )
                    < embargo
                ):
                    purged.add(row["take"])
    for row in block:
        if row["take"] in purged:
            row["role"] = "purged"
    return random, block


def validate_partition(rows, pilot, blockwise=False):
    if len({r["take"] for r in rows}) != len(rows):
        raise ValueError("Take leakage/duplication")
    if any(r["take"] in pilot and r["role"] not in {"train", "purged"} for r in rows):
        raise ValueError("Exploratory take in confirmatory/tuning/calibration population")
    if blockwise:
        support = {}
        for row in rows:
            if row["role"] == "purged":
                continue
            support.setdefault(row["block"], set()).add(row["role"])
        if any(len(v) > 1 for v in support.values()):
            raise ValueError("Block leakage")
    for role in ROLES:
        if {r["activity"] for r in rows if r["role"] == role} != set(CLASSES):
            raise ValueError("Missing class support")
    return True


def validate_features(features):
    allowed = {
        "xyzi_centered",
        "point_validity",
        "spatial_proxies",
        "relative_host_times",
        "observed_spans",
        "observation_mask",
        "elapsed_time",
    }
    if set(features) - allowed or set(features) & FORBIDDEN:
        raise ValueError("Forbidden oracle/identifier feature")


def causal_observations(rows, anchor, horizon):
    """Availability time governs admission;individual point age is checked separately."""
    return [r for r in rows if anchor - horizon <= r["callback_time"] <= anchor]


def decision_count(duration, first=3, stride=1):
    return max(0, math.floor((duration - first) / stride) + 1)


def causal_point_indexes(point_times, callback_time, anchor, horizon):
    if callback_time > anchor:
        return []
    return [i for i, t in enumerate(point_times) if anchor - horizon <= t <= anchor]


def availability_clock(raw_times):
    result = []
    latest = -math.inf
    for value in raw_times:
        latest = max(latest, value)
        result.append(latest)
    return result


def weighted_confusion(decisions, classes=4):
    """Each take has equal total weight;empty/unavailable decisions need forced fallback."""
    counts = {}
    for take, _truth, _prediction in decisions:
        counts[take] = counts.get(take, 0) + 1
    matrix = [[0.0] * classes for _ in range(classes)]
    for take, truth, prediction in decisions:
        if truth not in range(classes) or prediction not in range(classes):
            raise ValueError("Every anchor requires a forced prediction and supported label")
        matrix[truth][prediction] += 1 / (len(counts) * counts[take])
    return matrix


def macro_f1(matrix):
    values = []
    for k, row in enumerate(matrix):
        tp = row[k]
        denominator = sum(row) + sum(r[k] for r in matrix)
        values.append(2 * tp / denominator if denominator else 0.0)
    return sum(values) / len(values)


def compact_parameter_count():
    point = sum((a + 1) * b for a, b in zip([4, 64, 128], [64, 128, 256], strict=True))
    projection = (256 + 1) * 128
    gru = 3 * 128 * (128 + 128) + 6 * 128
    return {
        "point_mlp": point,
        "projection": projection,
        "GRU": gru,
        "decay": 128,
        "time_embedding": (6 + 1) * 128,
        "evidence_MLP": (14 + 1) * 32 + 33,
        "geometry_attention": 129,
        "age_decay": 1,
        "classifier": 129 * 4,
    }


def selective_accounting(correct, selected, available):
    if not (len(correct) == len(selected) == len(available)):
        raise ValueError("Cardinality")
    if any(s and not a for s, a in zip(selected, available, strict=True)):
        raise ValueError("No-evidence decision selected")
    count = sum(selected)
    return {
        "decisions": len(correct),
        "coverage": count / len(correct) if correct else None,
        "risk": sum(s and not c for s, c in zip(selected, correct, strict=True)) / count
        if count
        else None,
        "unavailable": sum(not a for a in available),
    }
