"""Measure tabletop grasp cross-sections and open receptacles."""
import cv2
import numpy as np


def container_opening(points, *, observed_outline=False):
    """Fit a tabletop opening from depth near the observed upper rim."""
    if len(points)<100:
        return None
    rim_z=float(np.percentile(points[:,2],95))
    rim=points[points[:,2]>=rim_z-.020,:2]
    if len(rim)<100:
        return None
    box=cv2.minAreaRect(rim.astype(np.float32))
    if not all(.04<=side<=.30 for side in box[1]):
        return None
    outline=cv2.boxPoints(box)
    center=np.asarray(box[0])
    if observed_outline:
        hull=cv2.convexHull(rim.astype(np.float32))
        outline=cv2.approxPolyDP(hull,.003,True).reshape(-1,2)
        if len(outline)<3 or cv2.contourArea(outline)<.0016:
            return None
        moments=cv2.moments(outline)
        center=np.array([moments['m10'],moments['m01']])/moments['m00']
    return {'center':[*center.tolist(),rim_z],'top_z':rim_z,'opening_xy':outline.tolist()}


def block_grasp(points, table_z, clearance):
    lower, upper = np.percentile(points, (5, 95), axis=0)
    top = float(upper[2])
    height = top - table_z
    # Engage thin parts near the middle of their measured height. Cap the
    # depth of engagement for taller parts and retain the table clearance.
    bite = float(np.clip(.45 * height, .006, .018))
    floor=table_z+clearance
    upper_grasp=top-.004
    if upper_grasp-floor<.006:
        return None
    preferred=max(floor+.008,top-bite)
    z=preferred if preferred<=upper_grasp else (floor+upper_grasp)/2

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
    return {"grasp_xyz": [*xy.tolist(), z], "top_z": top, "grasp_samples": len(band), "tilt_deg": tilt,
            "grasp_z_window_m":[floor,upper_grasp]}
