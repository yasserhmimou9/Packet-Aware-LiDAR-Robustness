"""Streaming classic-PCAP reconstructed IPv4/UDP parsing,without reordering/removal."""

import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class Packet:
    ordinal: int
    timestamp_ns: int
    payload: bytes
    source_port: int
    destination_port: int


def _read(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated PCAP")
    return data


def udp_payload(data):
    if len(data) < 28 or data[0] >> 4 != 4 or data[9] != 17:
        raise ValueError("Expected reconstructed IPv4/UDP")
    ihl = (data[0] & 15) * 4
    if ihl < 20 or len(data) < ihl + 8:
        raise ValueError("Malformed IPv4 header")
    total = struct.unpack_from(">H", data, 2)[0]
    fragment = struct.unpack_from(">H", data, 6)[0]
    if fragment & 0x3FFF or total != len(data):
        raise ValueError("Fragmented/incomplete IP wrapper")
    source, destination, length = struct.unpack_from(">HHH", data, ihl)
    if length < 8 or ihl + length != len(data):
        raise ValueError("Incomplete UDP payload")
    return data[ihl + 8 :], source, destination


def iter_packets(stream):
    header = _read(stream, 24)
    variants = {
        b"\xd4\xc3\xb2\xa1": ("<", 1000),
        b"\xa1\xb2\xc3\xd4": (">", 1000),
        b"\x4d\x3c\xb2\xa1": ("<", 1),
        b"\xa1\xb2\x3c\x4d": (">", 1),
    }
    if header[:4] not in variants:
        raise ValueError("Unsupported PCAP/PCAPNG")
    endian, factor = variants[header[:4]]
    major, minor, _, _, snaplen, link = struct.unpack(endian + "HHIIII", header[4:])
    if (major, minor) != (2, 4) or link != 101 or not 28 <= snaplen <= 16 * 1024 * 1024:
        raise ValueError("Unsupported PCAP framing/linktype")
    ordinal = 0
    while raw := stream.read(16):
        if len(raw) != 16:
            raise ValueError("Truncated PCAP record header")
        sec, sub, captured, original = struct.unpack(endian + "IIII", raw)
        if captured != original or captured > snaplen or captured < 28 or sub >= 10**9 // factor:
            raise ValueError("Invalid/incomplete PCAP record")
        payload, source, destination = udp_payload(_read(stream, captured))
        ordinal += 1
        yield Packet(ordinal, sec * 10**9 + sub * factor, payload, source, destination)
