"""Packet-derived count/azimuth anchors;no geometry or physical timing claims."""

import numpy as np


def segment_anchors(packet_ordinals, azimuths, point_counts, timestamps, dropped=(), rate=5):
    keep = ~np.isin(np.asarray(packet_ordinals), dropped)
    az = np.asarray(azimuths)[keep]
    counts = np.asarray(point_counts)[keep]
    times = np.asarray(timestamps)[keep]
    if not len(az):
        return {
            "kept": keep,
            "block_segment": np.empty(0, dtype="i4"),
            "segments": [],
            "callbacks": 0,
            "exports": 0,
            "tail_points": 0,
        }
    wrap = np.r_[False, (az[:-1] > 30000) & (az[1:] < 6000)]
    ids = np.cumsum(wrap, dtype="i4") + 1
    starts = np.r_[0, np.flatnonzero(wrap)]
    totals = np.add.reduceat(counts, starts)
    result = []
    last = 0
    for i, (_start, count) in enumerate(zip(starts, totals, strict=True)):
        tail = i == len(starts) - 1
        timestamp = None if tail else float(times[starts[i + 1]])
        callback = not tail and count >= 1000
        sampled = callback and timestamp - last >= 1000 / rate - 5
        if sampled:
            last = timestamp
        result.append(
            {
                "segment": i + 1,
                "points": int(count),
                "tail": tail,
                "callback": bool(callback),
                "timestamp": timestamp,
                "sampled": bool(sampled),
            }
        )
    return {
        "kept": keep,
        "block_segment": ids,
        "segments": result,
        "callbacks": sum(s["callback"] for s in result),
        "exports": sum(s["sampled"] for s in result),
        "tail_points": result[-1]["points"],
    }
