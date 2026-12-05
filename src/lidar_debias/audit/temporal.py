"""Timestamp-based descriptive summaries; nominal timing never defines missing frames."""

import numpy as np

from .common import numeric


def summarize_timestamps(timestamps, nominal_hz=5.0, large_gap_ms=1000):
    values = np.array([numeric(t) if numeric(t) is not None else np.nan for t in timestamps])
    valid = np.isfinite(values)
    intervals = np.diff(values)
    intervals = intervals[np.isfinite(intervals)]
    first = float(values[valid][0]) if valid.any() else None
    last = float(values[valid][-1]) if valid.any() else None
    duration = (last - first) / 1000 if first is not None else None
    summary = {
        "frames": len(values),
        "missing_or_invalid_timestamps": int((~valid).sum()),
        "first_timestamp_ms": first,
        "last_timestamp_ms": last,
        "observed_duration_s": duration,
        "mean_interval_ms": float(intervals.mean()) if len(intervals) else None,
        "median_interval_ms": float(np.median(intervals)) if len(intervals) else None,
        "effective_hz": (int(valid.sum()) - 1) / duration if duration and duration > 0 else None,
        "negative_intervals": int((intervals < 0).sum()),
        "duplicate_timestamps": int(valid.sum() - len(set(values[valid]))),
        "large_intervals": int((intervals > large_gap_ms).sum()),
        "max_interval_ms": float(intervals.max()) if len(intervals) else None,
        "nominal_count_duration_s": len(values) / nominal_hz,
        "nominal_span_duration_s": max(0, len(values) - 1) / nominal_hz,
    }
    return summary, intervals
