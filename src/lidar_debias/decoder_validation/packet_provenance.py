"""Local point ownership bookkeeping;new decoded provenance is not original-row identity."""

import numpy as np

PROVENANCE_DTYPE = np.dtype(
    [
        ("packet", "<u8"),
        ("block", "u1"),
        ("slot", "u1"),
        ("native_laser", "u1"),
        ("return_group", "u1"),
        ("scan", "<u8"),
        ("calibration_revision", "<u4"),
        ("host_timestamp_ns", "<u8"),
    ]
)


def provenance_array(rows):
    array = np.array(rows, dtype=PROVENANCE_DTYPE)
    if len(array) and (
        np.any(array["packet"] == 0)
        or np.any(array["block"] >= 12)
        or np.any(array["slot"] >= 32)
        or np.any(array["native_laser"] != array["slot"] % 16)
        or np.any(array["return_group"] > 2)
        or np.any(array["scan"] == 0)
        or np.any(array["calibration_revision"] == 0)
    ):
        raise ValueError("Invalid point provenance")
    return array


def validate_provenance(points, provenance, scan):
    if len(points) != len(provenance):
        raise ValueError("Point/provenance cardinality mismatch")
    checked = provenance_array(list(provenance))
    if len(checked) and np.any(checked["scan"] != scan):
        raise ValueError("Scan ownership mismatch")
    return {
        "points": len(points),
        "traceable_new_points": len(checked),
        "physical_channel_correctness": "UNVERIFIED",
        "physical_point_timing": "UNVERIFIED",
    }
