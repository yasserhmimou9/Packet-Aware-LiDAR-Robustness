"""Execute reviewed pinned JavaScript only on synthetic packets."""

import struct
from pathlib import Path

import numpy as np
import pytest
from test_decoder_validation import calibration, synthetic_msop

from lidar_debias.decoder_validation.decoder_adapter import PreparationDecoder
from lidar_debias.decoder_validation.pcap_reader import Packet
from lidar_debias.decoder_validation.reference_backend import ReferenceBackend

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js"


@pytest.mark.parametrize("dual", [False, True])
def test_reference_numerical_parity_and_instrumentation(dual):
    snapshot = {
        "verticalAnglesDeg": list(np.linspace(-15, 15, 16)),
        "horizontalAnglesDeg": list(np.linspace(-1, 1, 16)),
        "dualReturn": dual,
    }
    python = PreparationDecoder(calibration(dual))
    from lidar_debias.decoder_validation.calibration_validation import validate_snapshot

    python.calibration = validate_snapshot(snapshot)
    with (
        ReferenceBackend(ROOT, SOURCE, False) as original,
        ReferenceBackend(ROOT, SOURCE) as traced,
    ):
        original.calibration(snapshot)
        traced.calibration(snapshot)
        count = 0
        for ordinal, angle in enumerate([31000] * 3 + [1000] * 3 + [31000] * 3 + [1000], 1):
            packet = Packet(ordinal, ordinal * 10**6, synthetic_msop(angle), 6699, 6699)
            varied = bytearray(packet.payload)
            random = np.random.default_rng(20261130 + ordinal)
            for block in range(12):
                for slot in range(32):
                    distance = int(random.integers(40, 65536))
                    struct.pack_into(
                        ">HB",
                        varied,
                        46 + block * 100 + slot * 3,
                        distance,
                        int(random.integers(0, 256)),
                    )
            packet = Packet(ordinal, ordinal * 10**6, bytes(varied), 6699, 6699)
            a = original.push(packet)["completed"]
            b = traced.push(packet)["completed"]
            c = python.push(packet)
            assert len(a) == len(b) == len(c)
            for raw, owned, ported in zip(a, b, c, strict=True):
                assert raw["points"].tobytes() == owned["points"].tobytes()
                assert raw["points"].tobytes() == ported.points.tobytes()
                assert len(owned["ownership"]) == len(raw["points"])
                for packet_id, block, slot, laser, group, segment, revision in owned["ownership"]:
                    assert 1 <= packet_id <= ordinal and 0 <= block < 12 and 0 <= slot < 32
                    assert laser == slot % 16 and group == (slot // 16 if dual else 2)
                    assert segment == owned["segment"] and revision == 1
                count += 1
        assert count == 2


def test_reference_rejects_source_substitution(tmp_path):
    fake = tmp_path / "decoder.js"
    fake.write_text('throw Error("must not execute")', encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        ReferenceBackend(ROOT, fake)
