"""Separate track binding availability from unverified geometry and identity predictions."""

import numpy as np

from .geometry import validate_bounds

STATES = ("MATCHED", "SELECTED_ABSENT", "NO_SELECTION", "MALFORMED_OR_UNAVAILABLE")


def selected_track(frame):
    operator = frame.get("operator")
    automatic = frame.get("automatic")
    if not isinstance(operator, dict) or not isinstance(automatic, dict):
        return STATES[3], None
    tracks = automatic.get("tracks")
    if not isinstance(tracks, list) or any(
        not isinstance(t, dict) or "id" not in t for t in tracks
    ):
        return STATES[3], None
    if "trackId" not in operator:
        return STATES[3], None
    identifier = operator["trackId"]
    if identifier is None:
        return STATES[2], None
    matches = [t for t in tracks if t["id"] == identifier]
    if len(matches) > 1:
        return STATES[3], None
    return (STATES[0], matches[0]) if matches else (STATES[1], None)


def provisional_bounds(track):
    """Symmetric center +/- size/2; recorded center may be a centroid, so not true bounds."""
    try:
        center = np.asarray(track["center"], dtype=float)
        size = np.asarray(track["size"], dtype=float)
        if center.shape != (3,) or size.shape != (3,):
            return None
        low, high = center - size / 2, center + size / 2
        return (low, high) if validate_bounds(low, high) else None
    except (KeyError, TypeError, ValueError):
        return None
