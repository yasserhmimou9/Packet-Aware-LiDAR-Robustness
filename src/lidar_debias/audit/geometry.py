"""Provisional automatic ROI geometry, never body segmentation ground truth."""

import numpy as np


def validate_bounds(lower, upper):
    try:
        low, high = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    except (TypeError, ValueError):
        return False
    return (
        low.shape == high.shape == (3,)
        and np.isfinite(low).all()
        and np.isfinite(high).all()
        and bool((high > low).all())
    )


def roi_statistics(xyz, lower, upper):
    if not validate_bounds(lower, upper):
        return {"roi_valid": False, "roi_points": None}, np.empty((0, 3))
    low, high = np.asarray(lower), np.asarray(upper)
    inside = xyz[((xyz >= low) & (xyz <= high)).all(axis=1)]
    dimensions = high - low
    stats = {
        "roi_valid": True,
        "roi_points": len(inside),
        "roi_volume_m3": float(np.prod(dimensions)),
        "roi_density_points_m3": len(inside) / float(np.prod(dimensions)),
    }
    for index, axis in enumerate("xyz"):
        stats[f"roi_bbox_{axis}_m"] = float(dimensions[index])
        stats[f"roi_observed_{axis}_extent_m"] = (
            float(np.ptp(inside[:, index])) if len(inside) else None
        )
    return stats, inside
