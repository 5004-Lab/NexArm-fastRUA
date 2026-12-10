"""Rigid alignment using measured 3D points and independent held-out validation."""
import numpy as np


def fit_transform(camera_points, base_points):
    a, b = np.asarray(camera_points, float), np.asarray(base_points, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 6:
        raise ValueError("Supply at least six matching 3-D camera/base points in metres")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite calibration points")
    x, y = a - a.mean(0), b - b.mean(0)
    # Non-collinear planar points are sufficient for rigid alignment.
    if np.linalg.svd(x, compute_uv=False)[1] < .005:
        raise ValueError("Calibration points must span at least two independent directions")
    u, _, vt = np.linalg.svd(x.T@y)
    r = vt.T@u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T@u.T
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, b.mean(0) - r@a.mean(0)
    return t


def errors_mm(t, camera_points, base_points):
    a, b = np.asarray(camera_points, float), np.asarray(base_points, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError("Mismatched validation points")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite validation points")
    return 1000 * np.linalg.norm(a@t[:3, :3].T + t[:3, 3] - b, axis=1)


def calibrate(data, max_error_mm=5):
    fit, heldout = data["fit"], data["validation"]
    if len(heldout["camera_m"]) < 3:
        raise ValueError("At least three held-out points are required")
    for p in heldout["camera_m"]:
        if any(np.linalg.norm(np.asarray(p)-q) < .001 for q in fit["camera_m"]):
            raise ValueError("Validation points must be independent from fit points")
    t = fit_transform(fit["camera_m"], fit["base_m"])
    fit_err = errors_mm(t, fit["camera_m"], fit["base_m"])
    val_err = errors_mm(t, heldout["camera_m"], heldout["base_m"])
    rms, worst = float(np.sqrt(np.mean(fit_err**2))), float(val_err.max())
    if rms > max_error_mm or worst > max_error_mm:
        raise ValueError(f"Calibration rejected: fit RMS {rms:.2f} mm, held-out max {worst:.2f} mm")
    if not data.get("serial") or data.get("mount") != "fixed":
        raise ValueError("Provide the actual fixed D405 serial and mount=fixed")
    return {"frame": "camera_optical_to_nexarm_base", "units": "m", "mount": "fixed",
            "serial": data["serial"], "resolution": data["resolution"], "verified": True,
            "T_base_camera": t.tolist(), "fit_rms_mm": rms, "validation_max_mm": worst,
            "fit_points": len(fit_err), "validation_points": len(val_err)}
