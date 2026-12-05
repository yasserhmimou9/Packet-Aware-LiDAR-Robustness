"""Strict binary PCD v0.7 parsing with explicit little-endian assumption.

PCD headers do not standardize an endianness token. This reader records that absence
and uses little-endian, to be cross-checked with publisher documentation and Open3D.
No original bytes are rewritten. Peak storage is one file and derived point arrays.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class PCDFormatError(ValueError):
    """Malformed or unsupported PCD, associated with its path by the caller."""


@dataclass
class PCD:
    header: dict
    points: np.ndarray
    payload_offset: int
    endianness: str = "little-endian assumed; standard header has no endian declaration"


def read_pcd(path: Path) -> PCD:
    header = {}
    with path.open("rb") as stream:
        for _ in range(128):
            raw = stream.readline(4097)
            if not raw or len(raw) > 4096:
                raise PCDFormatError("Missing DATA header or oversized header line")
            try:
                line = raw.decode("ascii").strip()
            except UnicodeDecodeError as exc:
                raise PCDFormatError("Non-ASCII header") from exc
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            key = key.upper()
            if key in header:
                raise PCDFormatError(f"Duplicate header key {key}")
            header[key] = values
            if key == "DATA":
                break
        else:
            raise PCDFormatError("Header exceeds 128 lines")
        offset = stream.tell()
        required = {"VERSION", "FIELDS", "SIZE", "TYPE", "WIDTH", "HEIGHT", "POINTS", "DATA"}
        if required - header.keys():
            raise PCDFormatError(f"Missing keys: {sorted(required - header.keys())}")
        if header["VERSION"] not in (["0.7"], [".7"]):
            raise PCDFormatError("Unsupported PCD version")
        if any(len(header[key]) != 1 for key in ("WIDTH", "HEIGHT", "POINTS", "DATA")):
            raise PCDFormatError("Scalar header field has multiple values")
        if header.get("ENDIAN", ["little"]) not in (["little"], ["little_endian"]):
            raise PCDFormatError("Declared endian is unsupported; little-endian reader")
        if header["DATA"] != ["binary"]:
            raise PCDFormatError("Only uncompressed binary PCD is supported")
        fields = header["FIELDS"]
        if not fields or len(fields) != len(set(fields)):
            raise PCDFormatError("Empty or duplicate FIELDS")
        try:
            sizes = [int(x) for x in header["SIZE"]]
            counts = [int(x) for x in header.get("COUNT", ["1"] * len(fields))]
            types = header["TYPE"]
            width, height, n = (int(header[key][0]) for key in ("WIDTH", "HEIGHT", "POINTS"))
        except (ValueError, IndexError) as exc:
            raise PCDFormatError("Invalid numeric header") from exc
        if not (len(fields) == len(sizes) == len(types) == len(counts)):
            raise PCDFormatError("Field metadata lengths disagree")
        if width < 0 or height < 1 or n < 0 or width * height != n:
            raise PCDFormatError("WIDTH * HEIGHT differs from POINTS or negative dimensions")
        mapping = {
            ("F", 4): "<f4",
            ("F", 8): "<f8",
            ("I", 1): "i1",
            ("I", 2): "<i2",
            ("I", 4): "<i4",
            ("I", 8): "<i8",
            ("U", 1): "u1",
            ("U", 2): "<u2",
            ("U", 4): "<u4",
            ("U", 8): "<u8",
        }
        dtype_fields = []
        for field, size, kind, count in zip(fields, sizes, types, counts, strict=True):
            if (kind, size) not in mapping or count < 1:
                raise PCDFormatError(f"Unsupported field {field}: {kind}/{size}/{count}")
            entry = (field, mapping[kind, size])
            dtype_fields.append(entry if count == 1 else (*entry, (count,)))
        dtype = np.dtype(dtype_fields)
        expected = n * dtype.itemsize
        if path.stat().st_size - offset != expected:
            raise PCDFormatError(f"Payload length {path.stat().st_size - offset} != {expected}")
        payload = stream.read(expected)
        if len(payload) != expected:
            raise PCDFormatError("Truncated payload during read")
    if not {"x", "y", "z", "intensity"}.issubset(fields):
        raise PCDFormatError("Expected x/y/z/intensity fields are absent")
    if any(counts[fields.index(key)] != 1 for key in ("x", "y", "z", "intensity")):
        raise PCDFormatError("XYZ/intensity must be scalar fields")
    return PCD(header, np.frombuffer(payload, dtype=dtype, count=n), offset)


def quality(pcd: PCD) -> tuple[dict, np.ndarray]:
    names = ("x", "y", "z", "intensity")
    values = np.column_stack([pcd.points[key] for key in names])
    finite = np.isfinite(values)
    xyz = values[:, :3]
    valid_xyz = xyz[np.isfinite(xyz).all(axis=1)]
    intensity = values[:, 3][finite[:, 3]]
    result = {
        "points": len(values),
        "empty": len(values) == 0,
        "nan_values": int(np.isnan(values).sum()),
        "infinite_values": int(np.isinf(values).sum()),
        "nonfinite_points": int((~finite.all(axis=1)).sum()),
        "duplicate_exact_xyzi_points": len(values)
        - len(
            np.unique(
                np.ascontiguousarray(values).view(np.dtype((np.void, values.dtype.itemsize * 4)))
            )
        ),
        "duplicate_exact_xyz_points": len(valid_xyz)
        - len(
            np.unique(
                np.ascontiguousarray(valid_xyz).view(
                    np.dtype((np.void, valid_xyz.dtype.itemsize * 3))
                )
            )
        ),
    }
    for i, key in enumerate(names):
        result[f"{key}_nan"] = int(np.isnan(values[:, i]).sum())
        result[f"{key}_inf"] = int(np.isinf(values[:, i]).sum())
    for i, axis in enumerate("xyz"):
        result[f"{axis}_min_m"] = float(valid_xyz[:, i].min()) if len(valid_xyz) else None
        result[f"{axis}_max_m"] = float(valid_xyz[:, i].max()) if len(valid_xyz) else None
    for stat, value in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
        result[f"intensity_{stat}"] = float(value(intensity)) if len(intensity) else None
    return result, valid_xyz
