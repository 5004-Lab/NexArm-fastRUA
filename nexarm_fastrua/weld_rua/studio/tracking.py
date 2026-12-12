"""Video-independent, bounded-memory optical tracking of a visible compact work point."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter

from ...weld_human import locate


# Process independent continuous shots, never bridge cuts with interpolated motion.
def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("无法解码视频")
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        last = -1
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not np.isfinite(t) or t <= last:
                t = i / fps
            i += 1
            if t - last < 1 / 16:
                continue
            last = t
            scale = min(1.0, 640 / max(img.shape[:2]))
            if scale < 1:
                img = cv2.resize(
                    img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
            yield t, img
    finally:
        cap.release()


def _drift(prev, gray, point):
    mask = np.full_like(prev, 255)
    if point is not None:
        cv2.circle(
            mask, tuple(np.rint(point).astype(int)), round(prev.shape[1] * 0.1), 0, -1
        )
    p = cv2.goodFeaturesToTrack(prev, 80, 0.015, 8, mask=mask)
    if p is None or len(p) < 7:
        return None
    q, found, err = cv2.calcOpticalFlowPyrLK(
        prev, gray, p, None, winSize=(15, 15), maxLevel=2
    )
    delta = (q - p).reshape(-1, 2)[(found[:, 0] > 0) & (err[:, 0] < 18)]
    if len(delta) < 6:
        return None
    delta0 = np.median(delta, axis=0)
    valid = delta[np.linalg.norm(delta - delta0, axis=1) < 1.6]
    if len(valid) >= max(6, 0.6 * len(delta)):
        return np.median(valid, axis=0)
    return None


def _parts(pts, w, fixed):
    if len(pts) < 12:
        return
    p = np.asarray(pts)
    raw = p[:, 1:3] if fixed else p[:, 3:5]
    breaks = (np.diff(p[:, 0]) > 0.23) | (
        np.linalg.norm(np.diff(raw, axis=0), axis=1) > 0.045 * w
    )
    for chunk in np.split(p, np.flatnonzero(breaks) + 1):
        if len(chunk) < 12 or chunk[-1, 0] - chunk[0, 0] < 1.2:
            continue
        if not fixed and chunk[:, 5].mean() < 0.6:
            continue
        xy = chunk[:, 1:3] if fixed else chunk[:, 3:5]
        smooth = median_filter(xy, (5, 1), mode="nearest")
        length = np.linalg.norm(smooth[-1] - smooth[0])
        steps = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
        noise = np.median(np.linalg.norm(xy - smooth, axis=1))
        if (
            length < max(6.0, noise * 8)
            or steps.sum() > 4 * length
            or steps.max() > max(4, 0.22 * length)
        ):
            continue
        yield chunk, smooth, noise, length


def track(path, roi, fixed, progress):
    """One common search policy. Select the region by continuity and noise in each block."""
    if roi and (
        len(roi) != 4 or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)
    ):
        raise ValueError("工作区坐标无效")
    areas = (
        [roi]
        if roi
        else [[0, 0, 1, 1]]
        + [[x, y, x + 0.5, y + 0.5] for y in (0.0, 0.5) for x in (0.0, 0.5)]
    )
    pts = [[] for _ in areas]
    previous = [None] * len(areas)
    background = None
    shift = np.zeros(2)
    start = 0.0

    def best():
        candidates = []
        for k, group in enumerate(pts):
            chunks = list(_parts(group, w, fixed))
            score = sum(
                (c[-1, 0] - c[0, 0]) * np.log1p(dist / (noise + 0.5))
                for c, _, noise, dist in chunks
            )
            candidates.append((score, k, chunks))
        _, k, chunks = max(candidates, key=lambda a: a[0])
        for c, q, noise, length in chunks:
            yield c, q, noise, length, areas[k], w, h

    for i, (t, img) in enumerate(frames(path)):
        h, w = img.shape[:2]
        if t - start >= 24.0:
            yield from best()
            pts = [[] for _ in areas]
            start = t
        if i % 48 == 0:
            progress(t)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        diff = (
            _drift(background, gray, previous[0])
            if background is not None and not fixed
            else None
        )
        if diff is not None:
            shift += diff
        background = gray
        for k, area in enumerate(areas):
            point = locate(img, previous[k], area)
            previous[k] = point
            if point is not None:
                pts[k].append(
                    [t, *point, *(point - shift), float(fixed or diff is not None)]
                )
    if background is None:
        raise ValueError("视频没有可解码画面")
    yield from best()
