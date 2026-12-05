"""First-party preparation prototype of documented decoding rules;not reference-validated.

Only synthetic fixtures have exercised this backend. Python/V8 numerical parity and
historical correspondence must not be inferred. No downloaded source is imported.
"""

import math
import struct
from dataclasses import dataclass

import numpy as np

from .calibration_validation import calibration_from_difop, packet_kind
from .packet_provenance import provenance_array


def source_round(value):
    scaled = value * 1000
    low = math.floor(scaled)
    return (low + int(scaled - low >= 0.5)) / 1000


@dataclass
class Scan:
    ordinal: int
    callback_index: int | None
    callback_packet: int | None
    callback_timestamp_ns: int | None
    points: np.ndarray
    provenance: np.ndarray
    boundary_status: str
    termination: str
    valid_callback: bool
    hardware_timestamp_raw_hex: str | None


class PreparationDecoder:
    backend = "FIRST_PARTY_PREPARATION_PROTOTYPE;REFERENCE_PARITY_UNVERIFIED"

    def __init__(self, calibration=None):
        self.calibration = calibration
        self.previous_azimuth = None
        self.scan_ordinal = 1
        self.callback_count = 0
        self.started_at_observed_wrap = False
        self.points = []
        self.ownership = []
        self.events = []
        self.malformed_in_scan = False
        self.last_hardware_raw = None
        self.packets_seen = 0

    def _finish(self, packet, tail=False):
        valid = not tail and len(self.points) >= 1000
        if valid:
            self.callback_count += 1
        if tail:
            boundary = "BOUNDARY_INCOMPLETE_TAIL"
        elif self.malformed_in_scan:
            boundary = "BOUNDARY_UNKNOWN_MALFORMED_BLOCK"
        elif not self.started_at_observed_wrap:
            boundary = "BOUNDARY_UNKNOWN_INITIAL_PREROLL"
        else:
            boundary = "INTERIOR_BOUNDARY_SUPPORTED"
        scan = Scan(
            self.scan_ordinal,
            self.callback_count if valid else None,
            packet.ordinal if packet and not tail else None,
            packet.timestamp_ns if packet and not tail else None,
            np.asarray(self.points, dtype="<f4").reshape(-1, 4),
            provenance_array(self.ownership),
            boundary,
            "EOF" if tail else "AZIMUTH_WRAP",
            valid,
            self.last_hardware_raw,
        )
        self.scan_ordinal += 1
        self.points = []
        self.ownership = []
        self.malformed_in_scan = False
        return scan

    def push(self, packet):
        self.packets_seen += 1
        kind = packet_kind(packet.payload)
        if kind == "DIFOP":
            revision = 1 if self.calibration is None else self.calibration.revision + 1
            try:
                self.calibration = calibration_from_difop(packet.payload, revision)
                self.events.append(
                    {
                        "packet": packet.ordinal,
                        "kind": "CALIBRATION_UPDATE",
                        "revision": revision,
                        "raw_return_mode": packet.payload[300],
                    }
                )
            except ValueError as exc:
                self.events.append(
                    {
                        "packet": packet.ordinal,
                        "kind": "INVALID_CALIBRATION",
                        "error": str(exc),
                        "previous_valid_calibration_retained": self.calibration is not None,
                    }
                )
                self.malformed_in_scan = True
            return []
        if self.calibration is None:
            self.events.append({"packet": packet.ordinal, "kind": "MSOP_WITHOUT_CALIBRATION"})
            return []
        data = packet.payload
        self.last_hardware_raw = data[20:30].hex()
        completed = []
        for block in range(12):
            offset = 42 + block * 100
            if data[offset : offset + 2] != b"\xff\xee":
                self.malformed_in_scan = True
                self.events.append(
                    {"packet": packet.ordinal, "kind": "INVALID_BLOCK", "block": block}
                )
                continue
            azimuth = struct.unpack_from(">H", data, offset + 2)[0]
            if azimuth >= 36000:
                raise ValueError("Azimuth outside documented range;do not silently normalize")
            if (
                self.previous_azimuth is not None
                and self.previous_azimuth > 30000
                and azimuth < 6000
            ):
                completed.append(self._finish(packet))
                self.started_at_observed_wrap = True
            difference = 20
            if block < 11 and data[offset + 100 : offset + 102] == b"\xff\xee":
                difference = struct.unpack_from(">H", data, offset + 102)[0] - azimuth
                if difference < 0:
                    difference += 36000
                if difference > 100:
                    difference = 20 if self.calibration.dual else 40
            for slot in range(32):
                base = offset + 4 + slot * 3
                distance = struct.unpack_from(">H", data, base)[0] * 0.0025
                if not 0.1 <= distance <= 180:
                    continue
                laser = slot % 16
                firing = (173 * (laser if self.calibration.dual else slot)) / 100
                fraction = firing / (55.56 if self.calibration.dual else 111.12)
                raw_h = (azimuth + difference * fraction) / 100
                horiz = math.radians(raw_h + self.calibration.horizontal[laser])
                vert = math.radians(self.calibration.vertical[laser])
                raw = math.radians(raw_h)
                radial = distance * math.cos(vert)
                point = (
                    source_round(radial * math.cos(horiz) + 0.03498 * math.cos(raw)),
                    source_round(-radial * math.sin(horiz) - 0.03498 * math.sin(raw)),
                    source_round(distance * math.sin(vert)),
                    data[base + 2],
                )
                self.points.append(point)
                self.ownership.append(
                    (
                        packet.ordinal,
                        block,
                        slot,
                        laser,
                        slot // 16 if self.calibration.dual else 2,
                        self.scan_ordinal,
                        self.calibration.revision,
                        packet.timestamp_ns,
                    )
                )
            self.previous_azimuth = azimuth
        return completed

    def finish(self):
        return (
            self._finish(None, tail=True)
            if self.points or self.previous_azimuth is not None
            else None
        )
