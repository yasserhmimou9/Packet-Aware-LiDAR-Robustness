"""Skip only reference-executing synthetic tests when the external decoder is absent."""

from pathlib import Path

import pytest

REFERENCE_TESTS = {
    "test_reference_numerical_parity_and_instrumentation",
    "test_native_backend_refuses_configuration_packet_removal",
    "test_packet_derived_anchors_match_full_reference_synthetic_replay",
    "test_native_zero_loss_and_all_dropped_empty_accounting",
}


def pytest_collection_modifyitems(items):
    root = Path(__file__).resolve().parents[1]
    source = root / "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js"
    if not source.exists():
        for item in items:
            if item.originalname in REFERENCE_TESTS:
                item.add_marker(
                    pytest.mark.skip(
                        reason="External pinned decoder not installed; see DATASET_SETUP.md"
                    )
                )
