"""Choose a jaw target from the measured cross-section of a tabletop block."""
import numpy as np


def block_grasp(points, table_z, clearance):
    lower, upper = np.percentile(points, (5, 95), axis=0)
    top = float(upper[2])
    height = top - table_z
    # Sink the jaw center below the top without directing the fingertips
    # through the table. Thin or tilted blocks naturally use a lower target.
    bite = float(np.clip(.3 * height, .006, .018))
    z = max(table_z + clearance + .008, top - bite)
    if z > top - .004:
        return None

    band = points[np.abs(points[:, 2] - z) <= .008]
    if len(band) < 24:
        # A top face can dominate the depth view. Use the nearest observed
        # surface samples instead of extrapolating an occluded side.
        by_height = np.argsort(np.abs(points[:, 2] - z))
        band = points[by_height[:max(24, len(points) // 3)]]
    edges = np.percentile(band[:, :2], (20, 80), axis=0)
    xy = edges.mean(axis=0)
    trimmed = points[np.all((points >= lower) & (points <= upper), axis=1)]
    tilt = None
    if len(trimmed) >= 24:
        _, singular, axes = np.linalg.svd(trimmed - trimmed.mean(axis=0), full_matrices=False)
        if singular[0] > 1.3 * singular[1]:
            tilt = float(np.degrees(np.arccos(np.clip(abs(axes[0, 2]), 0., 1.))))
    return {"grasp_xyz": [*xy.tolist(), z], "top_z": top, "grasp_samples": len(band), "tilt_deg": tilt}
