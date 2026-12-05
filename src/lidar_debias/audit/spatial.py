"""Descriptive occupancy and overlap; never train a classifier or freeze a split."""

from collections import defaultdict

import numpy as np


def grid_cell(x, y, resolution):
    if resolution <= 0:
        raise ValueError("Grid resolution must be positive")
    return int(np.floor(x / resolution)), int(np.floor(y / resolution))


def occupancy(rows, resolution, weighting="frame"):
    """Normalize within class; take weighting assigns every contributing take unit mass."""
    if weighting not in {"frame", "take"}:
        raise ValueError("Unknown weighting")
    counts = defaultdict(lambda: defaultdict(float))
    take_sizes = defaultdict(int)
    valid = [
        r
        for r in rows
        if r.get("center_x_m") is not None
        and r.get("center_y_m") is not None
        and np.isfinite([r["center_x_m"], r["center_y_m"]]).all()
    ]
    for r in valid:
        take_sizes[r["activity"], r["take"]] += 1
    for r in valid:
        cell = grid_cell(r["center_x_m"], r["center_y_m"], resolution)
        weight = 1.0 if weighting == "frame" else 1.0 / take_sizes[r["activity"], r["take"]]
        counts[r["activity"]][cell] += weight
    return {
        activity: {cell: n / sum(cells.values()) for cell, n in cells.items()}
        for activity, cells in counts.items()
    }


def overlap_coefficient(first, second):
    """Sum of min normalized cell masses; 0=disjoint, 1=identical distributions."""
    if not first or not second:
        return None
    return sum(
        min(first.get(cell, 0), second.get(cell, 0)) for cell in first.keys() | second.keys()
    )


def voxel_jaccard(first, second, resolution=0.1):
    """Scene occupancy approximation, ignoring point order and intensity; no duplicate verdict."""

    def cells(points):
        return {tuple(v) for v in np.floor(points / resolution).astype(np.int64)}

    a, b = cells(first), cells(second)
    return len(a & b) / len(a | b) if a or b else None
