"""Geometric evidence for three-corner strokes and locally linear advances.

All estimators here operate on timed positions, without any clip metadata or
language. The estimates describe projections in the image plane.
"""

from itertools import combinations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _repeat_lag(t, xy):
    dt = np.median(np.diff(t))
    residual = xy - gaussian_filter1d(xy, 1.1 / dt, axis=0)
    scores = []
    for lag in range(1, int(0.80 * len(t))):
        x, y = residual[lag:], residual[:-lag]
        scores.append(np.sum(x * y) / max(1e-8, np.linalg.norm(x) * np.linalg.norm(y)))
    peaks = find_peaks(scores, prominence=0.16, height=0.55)[0]
    # A complete cycle and at least a half cycle of repeated motion.
    for peak in peaks:
        lag = int(peak + 1)
        if lag >= 9 and dt * lag >= 0.44 and 1.5 * lag <= len(t) - 1:
            return lag, float(scores[peak])
    return None


def triangle(t, xy, noise):
    """Require both three dominant corners and consistent circulation.

    A retraced crescent also encloses a triangular convex hull. Its signed
    swept areas, unlike a loop, cancel on the way back. A circular loop
    circulates consistently but is poorly approximated by three vertices.
    """
    repeat = _repeat_lag(t, xy)
    if not repeat:
        return
    lag, correlation = repeat
    centered = xy - gaussian_filter1d(xy, 0.45 * lag, axis=0, mode="nearest")
    swept = _cross(centered[:-1], centered[1:])
    circulation = abs(swept.sum()) / max(1e-8, abs(swept).sum())
    if circulation < 0.68:
        return
    phase = np.array([np.median(centered[j::lag], axis=0) for j in range(lag)])
    # The path is already smoothed in time. Keep the extra phase kernel
    # narrow, particularly when there are few frames per corner.
    phase = gaussian_filter1d(phase, max(0.15, lag * 0.015), axis=0, mode="wrap")
    phase -= phase.mean(axis=0)
    # Bound the number of combinations for long, high frame rate clips.
    ids = np.linspace(0, lag - 1, min(lag, 60), dtype=int)
    hull = ids[
        cv2.convexHull(phase[ids].astype(np.float32), returnPoints=False).ravel()
    ]
    area = cv2.contourArea(phase[hull].astype(np.float32))
    if len(hull) < 3 or area < 1:
        return
    triples = np.asarray(list(combinations(hull, 3)))
    a, b, c = phase[triples].transpose(1, 0, 2)
    areas = np.abs(_cross(b - a, c - a)) / 2
    largest = areas.argmax()
    corners = np.sort(triples[largest])
    vertices = phase[corners]
    sides = np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1)
    width = sides.max()
    fill = areas[largest] / area
    height = 2 * areas[largest] / width
    if (
        fill < 0.62
        or height < max(0.28 * width, 4 * noise, 3.0)
        or sides.min() < 0.25 * width
    ):
        return
    # Same-phase differences cancel the closed stroke without requiring
    # integer cycles at the ends of a window.
    drift = (xy[lag:] - xy[:-lag]).mean(axis=0)
    length = np.linalg.norm(drift)
    if length > max(1.0, noise):
        axial = drift / length
    else:
        axis = np.linalg.svd(phase, full_matrices=False)[2][0]
        axial = np.array([axis[1], -axis[0]])
        if drift @ axial < 0:
            axial = -axial
    transverse = centered @ np.array([-axial[1], axial[0]])
    periods = []
    for start in range(0, len(t) - lag, max(1, lag // 2)):
        end = start + lag
        amp = np.ptp(transverse[start : end + 1]) / 2
        periods.append([start, end, amp, 1 / (t[end] - t[start])])
    return (
        axial,
        periods,
        {
            "period": float(t[lag] - t[0]),
            "phase_advance_px_s": float((drift @ axial) / (t[lag] - t[0])),
            "correlation": correlation,
            "circulation": circulation,
            "fill": fill,
            "height_px": height,
            "phase_xy": phase.round(3).tolist(),
            "corners": corners.tolist(),
        },
    )


def local_advance(t, xy, noise):
    """Longest stable, contiguous advance despite a lead-in or trailing edit.

    Require a majority of the original window, high directionality at two
    resolutions and no repeated transverse motion. Return real time support.
    """
    if np.ptp(t) < 3.5:
        return
    coarse = gaussian_filter1d(xy, 0.24 / np.median(np.diff(t)), axis=0, mode="nearest")
    # Fixed time fractions, longest first. Use original coordinates for
    # transverse errors to avoid fitting a straight line by over-smoothing.
    bounds = np.rint(np.linspace(0, len(t) - 1, 21)).astype(int)
    for length in range(20, 11, -1):
        for left, right in zip(bounds, bounds[length:]):
            if t[right] - t[left] < 2.5:
                continue
            interval = slice(left, right + 1)
            path = coarse[interval]
            time = np.linspace(-0.5, 0.5, len(path))
            delta = path - path.mean(axis=0)
            v = time @ delta / (time @ time)
            travel = np.linalg.norm(v)
            if travel < max(12, 6 * noise):
                continue
            axis = v / travel
            advance = delta @ axis
            trend = (time @ advance) / (np.linalg.norm(time) * np.linalg.norm(advance))
            alignment = np.linalg.norm(advance) / np.linalg.norm(delta)
            if trend < 0.92 or alignment < 0.95:
                continue
            side = np.array([-axis[1], axis[0]])
            lateral = delta @ side
            spread = np.percentile(abs(lateral), 90)
            original = xy[interval] @ side
            if (
                spread > 0.18 * travel
                or np.percentile(abs(original - np.median(original)), 90)
                > 0.22 * travel
            ):
                continue
            # Reject regular small side-to-side oscillations even on a
            # globally straight centreline.
            if (
                _repeat_lag(t[interval], original[:, None]) is not None
                and np.ptp(lateral) > 4 * noise
            ):
                continue
            return axis, {
                "start": float(t[left]),
                "end": float(t[right]),
                "fraction": float((t[right] - t[left]) / np.ptp(t)),
                "travel_px": travel,
                "trend": trend,
                "lateral_p90_px": spread,
            }
