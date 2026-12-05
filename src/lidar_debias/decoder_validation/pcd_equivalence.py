"""Exact float32 XYZI/multiset comparisons;duplicates and unmatched points stay visible."""

import hashlib

import numpy as np


def xyzi(values):
    array = np.ascontiguousarray(values, dtype="<f4")
    if array.ndim != 2 or array.shape[1] != 4 or not np.isfinite(array).all():
        raise ValueError("Finite Nx4 XYZI required")
    return array


def row_bytes(values):
    return xyzi(values).view("V16").reshape(-1)


def fingerprints(values):
    rows = row_bytes(values)
    return {
        "ordered": hashlib.sha256(rows.tobytes()).hexdigest(),
        "multiset": hashlib.sha256(np.sort(rows).tobytes()).hexdigest(),
    }


def ownership_ambiguity(values):
    _, counts = np.unique(row_bytes(values), return_counts=True)
    repeated = counts[counts > 1]
    return {
        "duplicate_groups": int(len(repeated)),
        "ambiguous_rows_from_geometry": int(repeated.sum()),
        "unique_original_row_ownership_from_geometry": len(repeated) == 0,
    }


def compare_xyzi(original, reconstructed):
    original = xyzi(original)
    reconstructed = xyzi(reconstructed)
    same_count = len(original) == len(reconstructed)
    ordered = same_count and original.tobytes() == reconstructed.tobytes()
    multiset = same_count and np.array_equal(
        np.sort(row_bytes(original)), np.sort(row_bytes(reconstructed))
    )
    result = {
        "original_points": len(original),
        "reconstructed_points": len(reconstructed),
        "point_count_equal": same_count,
        "ordered_float32_xyzi_equal": ordered,
        "multiplicity_preserving_multiset_equal": multiset,
        "intensity_equal_in_valid_correspondence": bool(ordered or multiset),
        "status": "EXACT_ORDERED"
        if ordered
        else "MULTISET_EQUIVALENT"
        if multiset
        else "GEOMETRIC_OR_INTENSITY_DISCREPANCY",
        **ownership_ambiguity(original),
    }
    # This diagnostic is row-index based,not a fitted or nearest-neighbor correspondence.
    result["row_index_max_abs_xyz_diagnostic"] = (
        float(np.max(np.abs(original[:, :3].astype("f8") - reconstructed[:, :3].astype("f8"))))
        if same_count and len(original)
        else None
    )
    result["row_index_diagnostic_not_permutation_invariant"] = True
    return result


def serialize_pcd(values):
    values = xyzi(values)
    header = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n"
        "TYPE F F F F\nCOUNT 1 1 1 1\n" + f"WIDTH {len(values)}\nHEIGHT 1\n"
        f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(values)}\nDATA binary\n"
    ).encode("ascii")
    return header + values.tobytes()


def parse_pcd(data):
    marker = b"DATA binary\n"
    end = data.find(marker, 0, 1024 * 1024)
    if end < 0:
        raise ValueError("Expected bounded binary PCD header")
    end += len(marker)
    fields = {}
    for line in data[:end].decode("ascii").splitlines():
        if line and not line.startswith("#"):
            key, *values = line.split()
            fields[key] = values
    if (
        fields.get("FIELDS") != ["x", "y", "z", "intensity"]
        or fields.get("SIZE") != ["4"] * 4
        or fields.get("TYPE") != ["F"] * 4
        or fields.get("COUNT") != ["1"] * 4
    ):
        raise ValueError("Unsupported XYZI layout")
    try:
        count = int(fields["POINTS"][0])
        width = int(fields["WIDTH"][0])
        height = int(fields["HEIGHT"][0])
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError("Invalid PCD dimensions") from exc
    if (
        count < 0
        or width < 0
        or height < 1
        or width * height != count
        or len(data) - end != count * 16
    ):
        raise ValueError("PCD point count/payload mismatch")
    points = np.frombuffer(data[end:], dtype="<f4").reshape(-1, 4)
    return xyzi(points), data[end:]


def compare_pcd(original_bytes, reconstructed):
    original, payload = parse_pcd(original_bytes)
    candidate = serialize_pcd(reconstructed)
    return {
        **compare_xyzi(original, reconstructed),
        "binary_payload_identical": payload == xyzi(reconstructed).tobytes(),
        "complete_pcd_identical": original_bytes == candidate,
    }
