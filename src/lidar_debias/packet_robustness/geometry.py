"""Full-scene geometry proxies and fixed-query directional distance estimates."""

import numpy as np
from scipy.spatial import cKDTree


def geometry_metrics(clean, retained, voxel_sizes=(0.1, 0.25), azimuth_degrees=(1, 2), queries=128):
    xyz = np.asarray(retained[:, :3], dtype="f8")
    original = np.asarray(clean[:, :3], dtype="f8")
    result = {
        "clean_points": len(clean),
        "retained_points": len(retained),
        "retained_fraction": len(retained) / len(clean) if len(clean) else None,
        "empty": len(retained) == 0,
    }
    for width in voxel_sizes:
        occupied = len(np.unique(np.floor(xyz / width).astype("i4"), axis=0)) if len(xyz) else 0
        result[f"voxels_{width}"] = occupied
        result[f"points_per_occupied_voxel_{width}"] = len(xyz) / occupied if occupied else None
    angles = np.mod(np.degrees(np.arctan2(-xyz[:, 1], xyz[:, 0])), 360) if len(xyz) else []
    for width in azimuth_degrees:
        bins = np.unique(np.floor(np.asarray(angles) / width).astype(int))
        count = int(360 / width)
        result[f"azimuth_coverage_{width}"] = len(bins) / count
        result[f"largest_unsupported_degrees_{width}"] = (
            float((np.max(np.diff(np.r_[bins, bins[0] + count])) - 1) * width)
            if len(bins)
            else 360.0
        )
    for i, axis in enumerate("xyz"):
        result[f"extent_{axis}_m"] = float(np.ptp(xyz[:, i])) if len(xyz) else None
    if len(original) and len(xyz) and queries > 0:
        indexes = np.linspace(0, len(original) - 1, min(queries, len(original)), dtype=int)
        distances = cKDTree(xyz).query(original[indexes], workers=1)[0]
        result.update(
            directional_nn_mean_m=float(np.mean(distances)),
            directional_nn_p95_m=float(np.quantile(distances, 0.95)),
            retained_range_median_m=float(np.median(np.linalg.norm(xyz, axis=1))),
        )
    else:
        result.update(
            directional_nn_mean_m=None, directional_nn_p95_m=None, retained_range_median_m=None
        )
    return result
