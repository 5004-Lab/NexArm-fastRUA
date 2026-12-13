"""Refine the arc proxy inside detected shots, in decoded pixel coordinates."""

import cv2
import numpy as np

from .tracking import frames

FLOW_TOLERANCE_PX = 1.4


def localize(frame, seed):
    """Recenter on the connected hot core and measure *local* halo support.

    A white plate next to a blue background should not look like a luminous
    core surrounded by scattered light. Assess angular support, not only area.
    """
    x, y = np.rint(seed).astype(int)
    radius = max(12, round(min(frame.shape[:2]) * 0.105))
    x0, y0 = max(0, x - radius), max(0, y - radius)
    roi = frame[y0 : y + radius + 1, x0 : x + radius + 1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sm = cv2.GaussianBlur(gray, (5, 5), 1.1)
    # A seed only identifies the search neighbourhood, never the final point.
    yy, xx = np.indices(gray.shape, dtype=np.float32)
    dist = np.hypot(xx + x0 - x, yy + y0 - y)
    _, _, _, (u, v) = cv2.minMaxLoc(sm - 55 * (dist / radius) ** 2)
    peak = float(sm[v, u])
    if peak < 165:
        return
    energy = np.maximum(0.0, sm.astype(np.float32) - max(152, 0.81 * peak))
    _, components = cv2.connectedComponents((energy > 0).astype(np.uint8))
    core = components == components[v, u]
    if not components[v, u] or core.sum() < 7:
        return
    # Soft aperture prevents a flare / wire connected to the core pulling
    # the centroid far away. No temporal smoothing of measurement coordinates.
    center = np.array([u, v], float)
    for _ in range(2):
        d2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
        mass = cv2.moments(energy * core / (1 + (d2 / (0.52 * radius) ** 2) ** 2))
        center = np.array([mass["m10"], mass["m01"]]) / mass["m00"]
    b, g, r = cv2.split(roi.astype(np.int16))
    high = np.maximum(b, g)
    dx, dy = xx - center[0], yy - center[1]
    region = dx**2 + dy**2 < radius**2
    color = region & (high > 142) & (high - r > 55)
    sector = (
        np.floor((np.arctan2(dy[color], dx[color]) + np.pi) * 4 / np.pi).astype(int) % 8
    )
    counts = np.bincount(sector, minlength=8)
    spread = np.mean(counts >= 0.0025 * region.sum())
    return (
        center + [x0, y0],
        spread,
        color.sum() / region.sum(),
        core.sum() / region.sum(),
        peak,
    )


def camera_motion(prev, gray, center, *, local=True):
    """Estimate image motion near the workpiece, away from the hot core.

    Under parallax, points on the operator and distant background can move
    quite differently from the workpiece. Prefer a well-supported local fit.
    """
    h, w = prev.shape
    radius = min(h, w)
    mask = np.zeros_like(prev)
    mask[
        int(0.10 * h) : int((0.96 if local else 0.87) * h),
        int(0.05 * w) : int(0.95 * w),
    ] = 255
    if local:
        yy, xx = np.ogrid[:h, :w]
        mask[(xx - center[0]) ** 2 + (yy - center[1]) ** 2 > (0.55 * radius) ** 2] = 0
    cv2.circle(
        mask,
        tuple(np.rint(center).astype(int)),
        round(radius * (0.13 if local else 0.16)),
        0,
        -1,
    )
    mask[prev > 215] = 0
    params = (200, 0.006, 5) if local else (130, 0.012, 7)
    p = cv2.goodFeaturesToTrack(prev, *params, mask=mask)
    if p is None or len(p) < 10:
        return
    q, found, err = cv2.calcOpticalFlowPyrLK(
        prev, gray, p, None, winSize=(19, 19), maxLevel=3
    )
    back, found2, _ = cv2.calcOpticalFlowPyrLK(
        gray, prev, q, None, winSize=(19, 19), maxLevel=3
    )
    ok = (
        (found[:, 0] > 0)
        & (found2[:, 0] > 0)
        & (err[:, 0] < (30 if local else 24))
        & (np.linalg.norm((p - back)[:, 0], axis=1) < 1.0)
    )
    if ok.sum() < 8:
        return
    a, b = p[ok, 0], q[ok, 0]
    mat, inliers = cv2.estimateAffinePartial2D(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=FLOW_TOLERANCE_PX
    )
    if mat is None or inliers.sum() < max(7, (0.36 if local else 0.48) * len(a)):
        return
    if np.linalg.norm(mat[:, :2] - np.eye(2)) > 0.12:
        return
    if np.ptp(a[inliers[:, 0] > 0], axis=0).min() < 0.11 * radius:
        return
    shift = mat @ np.r_[center, 1] - center
    if np.linalg.norm(shift) < 0.07 * radius:
        return shift


def solve_camera_path(count, edges):
    """Robustly reconcile short- and longer-baseline camera displacement.

    D[i] - D[j] approximates the measured optical flow from j to i. Anchor
    frame 0 and iteratively downweight mutually inconsistent registrations.
    """
    deltas = np.array(edges)
    mat = np.zeros((len(edges), count))
    rows = np.arange(len(edges))
    mat[rows, deltas[:, 0].astype(int)] = 1
    mat[rows, deltas[:, 1].astype(int)] = -1
    mat = mat[:, 1:]
    flow = deltas[:, 2:]
    weights = np.ones((len(edges), 1))
    for _ in range(5):
        shift = np.linalg.lstsq(mat * weights, flow * weights, rcond=None)[0]
        residual = np.linalg.norm(mat @ shift - flow, axis=1)
        weights = 1 / np.sqrt(1 + (residual[:, None] / 1.2) ** 2)
    return np.vstack((np.zeros(2), shift))


def stabilize(rows, images):
    """A bounded local motion graph for one continuous camera shot."""
    a = np.array(rows).reshape(-1, 10)
    if len(a) < 10 or a[:, 5].mean() < 0.7 or np.max(np.diff(a[:, 0])) > 0.24:
        return a
    increments = np.diff(a[:, 1:3] - a[:, 3:5], axis=0)
    # Subpixel drift is already within registration uncertainty. A second
    # registration at large gaps can fit moving hands rather than the plate.
    if np.percentile(np.linalg.norm(increments, axis=1), 90) <= FLOW_TOLERANCE_PX:
        return a
    edges = [(i, i - 1, *delta) for i, delta in enumerate(increments, 1)]
    for gap in (3, 6):
        for i in range(gap, len(a)):
            j = i - gap
            if a[i, 0] - a[j, 0] > 0.65:
                continue
            delta = camera_motion(images[j], images[i], a[j, 1:3])
            if delta is not None:
                edges.append((i, j, *delta))
    if len(edges) >= 1.5 * len(a):
        a[:, 3:5] = a[:, 1:3] - solve_camera_path(len(a), edges)
    return a


def remeasure(path, windows, progress=lambda t: None):
    """Decode only the registered cohort. Keep the window IDs and timestamps.

    Each old location seeds a local search. Never bridge runs or reuse a past
    label. The extra columns are angular halo, halo area, core area and peak.
    """
    output = [[] for _ in windows]
    guides = [np.asarray(w["observed"])[:, :3] for w in windows]
    i = 0
    if not windows:
        return []
    previous = point = None
    images = []
    shift = np.zeros(2)
    second = -1
    for t, img in frames(path):
        if int(t) != second:
            second = int(t)
            progress(t)
        while i < len(windows) and t > windows[i]["end"] + 0.001:
            output[i] = stabilize(output[i], images)
            images.clear()
            i += 1
            previous = None
            shift[:] = 0
        if i == len(windows):
            break
        if t < windows[i]["start"] - 0.001:
            continue
        obs = guides[i]
        j = np.argmin(abs(obs[:, 0] - t))
        if abs(obs[j, 0] - t) > 0.095:
            continue
        spot = localize(img, obs[j, 1:3])
        if spot is None:
            continue
        xy, *quality = spot
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        delta = None
        if (
            previous is not None
            and t - output[i][-1][0] <= 0.24
            and np.mean(gray[::8, ::8] > 50) > 0.24
        ):
            delta = camera_motion(previous, gray, point)
            if delta is None:
                delta = camera_motion(previous, gray, point, local=False)
        if delta is not None:
            shift += delta
        output[i].append((t, *xy, *(xy - shift), float(delta is not None), *quality))
        images.append(gray)
        point, previous = xy, gray
    if i < len(windows):
        output[i] = stabilize(output[i], images)
    return [np.asarray(x).reshape(-1, 10) for x in output]
