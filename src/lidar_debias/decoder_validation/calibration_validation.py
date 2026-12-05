"""Validate calibration snapshots and DIFOP correction fields;no physical-truth claim."""

import math
import struct
from dataclasses import dataclass

DIFOP_ID = bytes.fromhex("a5ff005a11115555")
MSOP_ID = bytes.fromhex("55aa055a")


def packet_kind(payload):
    if len(payload) != 1248:
        raise ValueError("LiDAR payload must have1248 bytes")
    if payload.startswith(MSOP_ID):
        return "MSOP"
    if payload.startswith(DIFOP_ID):
        return "DIFOP"
    raise ValueError("Unknown LiDAR payload signature")


@dataclass(frozen=True)
class Calibration:
    vertical: tuple
    horizontal: tuple
    dual: bool
    revision: int = 1


def validate_snapshot(snapshot, revision=1):
    arrays = []
    for name, lo, hi in [("verticalAnglesDeg", -90, 90), ("horizontalAnglesDeg", -180, 180)]:
        values = snapshot.get(name)
        if not isinstance(values, list) or len(values) != 16:
            raise ValueError("Exactly16 calibration angles required")
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not lo <= v < hi
            for v in values
        ):
            raise ValueError("Invalid calibration angle")
        arrays.append(tuple(float(v) for v in values))
    if type(snapshot.get("dualReturn")) is not bool:
        raise ValueError("Explicit boolean return mode required")
    return Calibration(*arrays, snapshot["dualReturn"], revision)


def calibration_from_difop(payload, revision=1):
    if packet_kind(payload) != "DIFOP":
        raise ValueError("Expected DIFOP")
    arrays = []
    for start in (468, 564):
        values = []
        for index in range(16):
            offset = start + 3 * index
            sign = payload[offset]
            if sign not in {0, 1}:
                raise ValueError("Calibration not ready or undocumented sign encoding")
            value = struct.unpack_from(">H", payload, offset + 1)[0] / 100
            values.append(-value if sign else value)
        arrays.append(values)
    return validate_snapshot(
        {
            "verticalAnglesDeg": arrays[0],
            "horizontalAnglesDeg": arrays[1],
            "dualReturn": payload[300] == 0,
        },
        revision,
    )
