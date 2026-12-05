"""Streaming classic PCAP framing audit, not a sensor decoder or reconstruction."""

import struct
from pathlib import Path


def inspect_pcap(path: Path) -> dict:
    result = {
        "present": path.is_file(),
        "readable": False,
        "packets": 0,
        "truncated_records": 0,
        "malformed_records": 0,
        "timestamp_reversals": 0,
        "captured_bytes": 0,
        "short_capture_packets": 0,
    }
    if not path.is_file():
        return result
    try:
        with path.open("rb") as stream:
            header = stream.read(24)
            magic = header[:4]
            formats = {
                b"\xd4\xc3\xb2\xa1": ("<", 1e6),
                b"\xa1\xb2\xc3\xd4": (">", 1e6),
                b"\x4d\x3c\xb2\xa1": ("<", 1e9),
                b"\xa1\xb2\x3c\x4d": (">", 1e9),
            }
            if len(header) != 24 or magic not in formats:
                result["error"] = "Unsupported/truncated global header (pcapng not implemented)"
                return result
            endian, scale = formats[magic]
            major, minor, _, _, snaplen, linktype = struct.unpack(endian + "HHiiii", header[4:])
            result.update(
                {
                    "readable": True,
                    "format": "classic_pcap",
                    "link_type": linktype,
                    "version": f"{major}.{minor}",
                    "snaplen": snaplen,
                    "timestamp_resolution_s": 1 / scale,
                }
            )
            previous = None
            first = last = None
            while raw := stream.read(16):
                if len(raw) != 16:
                    result["truncated_records"] += 1
                    break
                seconds, fraction, captured, original = struct.unpack(endian + "IIII", raw)
                if captured > 16 * 1024 * 1024:
                    result["malformed_records"] += 1
                    result["error"] = "Packet length exceeds conservative 16 MiB framing bound"
                    break
                payload = stream.read(captured)
                if len(payload) != captured:
                    result["truncated_records"] += 1
                    break
                result["packets"] += 1
                result["captured_bytes"] += captured
                result["short_capture_packets"] += int(captured < original)
                if captured > original or captured > snaplen or fraction >= scale:
                    result["malformed_records"] += 1
                stamp = seconds + fraction / scale
                if previous is not None and stamp < previous:
                    result["timestamp_reversals"] += 1
                first = stamp if first is None else first
                last = previous = stamp
            result.update(
                {
                    "first_timestamp_s": first,
                    "last_timestamp_s": last,
                    "duration_s": last - first if first is not None else None,
                }
            )
    except OSError as exc:
        result["error"] = str(exc)
    return result
