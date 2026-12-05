"""Exact replay-clock tests and separately documented historical-clock uncertainty."""


def export_indices(callback_timestamps_ns, rate_hz, tolerance_ms=5):
    if rate_hz not in {1, 2, 5, 10} or tolerance_ms != 5:
        raise ValueError("Use documented sampling rates and fixed5ms source tolerance")
    last = 0
    indices = []
    for index, stamp in enumerate(callback_timestamps_ns):
        if stamp - last >= (1000 / rate_hz - tolerance_ms) * 10**6:
            indices.append(index)
            last = stamp
    return indices


def compare_timestamps(
    original_ns, callback_ns, clock_verified=False, offset_ns=0, offset_evidence=""
):
    if offset_ns and not offset_evidence:
        raise ValueError("A global offset requires documented evidence;no fitted offsets")
    delta = original_ns - (callback_ns + offset_ns)
    return {
        "host_timestamp_difference_ns": delta,
        "replay_clock_exact": delta == 0,
        "historical_clock_semantics_verified": clock_verified,
        "historical_temporal_equivalence": "EXACT"
        if clock_verified and delta == 0
        else "DISCREPANT"
        if clock_verified
        else "UNVERIFIED_CLOCK_SEMANTICS",
        "physical_point_timing": "UNVERIFIED",
    }


def boundary_evaluable(scan):
    return scan.valid_callback and scan.boundary_status == "INTERIOR_BOUNDARY_SUPPORTED"
