"""Prespecified seeded masks over ordered MSOP ordinals;DIFOP is never selectable."""

import numpy as np


def packet_mask(msop_ordinals, rate, seed, model, burst_length=32):
    values = np.asarray(msop_ordinals, dtype="u4")
    if not 0 <= rate <= 1 or len(np.unique(values)) != len(values):
        raise ValueError("Valid rate and unique packet ordinals required")
    rng = np.random.default_rng(seed)
    if model == "independent":
        return values[rng.random(len(values)) < rate]
    if model != "burst" or burst_length < 1:
        raise ValueError("Unknown model or burst length")
    blocks = [values[start : start + burst_length] for start in range(0, len(values), burst_length)]
    chosen = []
    count = 0
    target = rate * len(values)
    for i in rng.permutation(len(blocks)):
        block = blocks[i]
        if abs(count + len(block) - target) <= abs(count - target):
            chosen.append(block)
            count += len(block)
        if count >= target:
            break
    return np.sort(np.concatenate(chosen)) if chosen else np.empty(0, dtype="u4")


def matched_point_mask(point_count, retained_count, seed):
    if not 0 <= retained_count <= point_count:
        raise ValueError("Invalid point budget")
    keep = np.zeros(point_count, dtype=bool)
    keep[np.random.default_rng(seed).choice(point_count, retained_count, replace=False)] = True
    return keep


def fixed_membership_mask(ownership, dropped):
    return ~np.isin(ownership[:, 0], dropped)


def provenance_keys(ownership):
    # Packet/block/slot uniquely identify software measurements,even for duplicate XYZI.
    value = ownership.astype("u8")
    return (value[:, 0] << 10) | (value[:, 1] << 5) | value[:, 2]


def membership_relations(clean_scan, native_scan):
    edges = set(zip(clean_scan, native_scan, strict=True))
    clean = {}
    native = {}
    for a, b in edges:
        clean.setdefault(int(a), set()).add(int(b))
        native.setdefault(int(b), set()).add(int(a))
    return {
        "clean_scans_split": sum(len(v) > 1 for v in clean.values()),
        "native_scans_merged": sum(len(v) > 1 for v in native.values()),
        "supported_edges": len(edges),
    }
