"""Inspect individual video frames and the exact sequence used by the tracker."""

from __future__ import annotations

import base64

import numpy as np
from scipy.ndimage import median_filter

from ...weld_human import luminous_core
from ..files import key, read


def track_data(rec, clip):
    uid = key(clip["id"])
    if clip.get("revision"):
        path = rec.work / "tracks" / uid / (key(clip["revision"]) + ".json")
        return read(path)["evidence"]
    path = rec.archive / "retracked" / (uid + ".json")
    if not path.exists():
        version = key(read(rec.archive / "summary.json")["version"])
        path = rec.study / "04_dataset" / version / "tracks" / (uid + ".json")
    return read(path)


def work_area(row):
    return row.get("roi") or (row.get("region_review") or {}).get("roi") or [0, 0, 1, 1]


def observations(rec, row):
    """Raw centre, LK-compensated centre, smoothed centre and background displacement."""
    track = track_data(rec, row)
    pts = np.asarray(track["points"], float)
    region = work_area(row)
    info = {
        "roi": region,
        "width": track["width"],
        "height": track["height"],
        "samples": len(pts),
        "measured": [],
        "window": 5,
        "source": "workpiece image",
        "travel_px": None,
    }
    if not row.get("span") or not len(pts):
        return info
    lo, hi = row["span"]
    t = pts[:, 0] - row["start"]
    p = pts[(t >= lo - 1e-4) & (t <= hi + 1e-4)]
    if not len(p):
        return info
    index = rec.study / "01_sources/index.json"
    sources = read(index) if index.exists() else []
    fixed = next(
        (bool(x.get("static")) for x in sources if x["id"] == row["source_id"]), None
    )
    if fixed is None:
        from ... import ROOT

        for path in [
            ROOT / "configs/welding_sources.json",
            ROOT / "configs/welding_expansion.json",
        ]:
            if path.exists():
                group = read(path)
                if isinstance(group, dict):
                    group = group.get("sources", [])
                for x in group:
                    if isinstance(x, dict) and x.get("id") == row["source_id"]:
                        fixed = bool(x.get("static"))
    raw = p[:, 1:3]
    displaced = p[:, 3:5]
    valid = bool(row.get("profile"))
    chosen = raw if fixed or not valid else displaced
    smooth = median_filter(chosen, (5, 1), mode="nearest")
    info.update(
        static=fixed,
        filtered=valid,
        measured=np.column_stack(
            (p[:, 0] - row["start"], raw, displaced, smooth, raw - displaced)
        )
        .round(6)
        .tolist(),
    )
    if valid:
        info.update(
            travel_px=float(np.linalg.norm(smooth[-1] - smooth[0])),
            motion_noise=float(np.median(np.linalg.norm(chosen - smooth, axis=1))),
        )
    return info


def detection(rec, uid, seconds, run=None):
    """Decode from the original clip at the requested presentation time. Keep overlays separate."""
    import cv2

    row = rec.clip(uid)
    if run:
        from .discovery import latest

        data = latest(rec, run)
        item = next((c for c in data["clips"] if c["id"] == uid), None)
        if item:
            span = next(
                (
                    v
                    for v in item["intervals"]
                    if v["start"] - 0.04 <= seconds <= v["end"] + 0.04
                ),
                None,
            )
            row["points"] = span["trace"] if span else []
            row["roi"] = span["roi"] if span else item.get("roi") or [0, 0, 1, 1]
    if not 0 <= seconds <= row["end"] - row["start"] + 0.15:
        raise ValueError("时间超出片段")
    import av

    with av.open(str(rec.video(uid))) as media:
        stream = media.streams.video[0]
        fps = float(stream.average_rate or 15)
        origin = stream.start_time or 0
        media.seek(
            origin + int(seconds / stream.time_base), stream=stream, backward=True
        )
        best = None
        for frame in media.decode(stream):
            if frame.pts is None:
                continue
            t = float((frame.pts - origin) * stream.time_base)
            if best is None or abs(t - seconds) < abs(best[0] - seconds):
                best = t, frame
            if t >= seconds:
                break
        if best is None:
            raise ValueError("请求帧不存在")
        at, frame = best
        im = frame.to_ndarray(format="bgr24")
    if run:
        scale = min(1.0, 640 / max(im.shape[:2]))
        if scale < 1:
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    score, mask, (x, y, right, bottom) = luminous_core(im, work_area(row))
    h, w = im.shape[:2]
    n, _, _, _ = cv2.connectedComponentsWithStats(mask)

    def png(matrix):
        return (
            "data:image/png;base64,"
            + base64.b64encode(cv2.imencode(".png", matrix)[1]).decode()
        )

    loc = None
    if row.get("points"):
        t, u, v = min(row["points"], key=lambda z: abs(z[0] - at))
        if abs(t - at) <= 0.55 / max(1.0, fps):
            loc = [round(u * w - x, 2), round(v * h - y, 2)]
    return {
        "pts": frame.pts,
        "time": round(at, 5),
        "fps": fps,
        "rect": list(map(int, (x, y, right, bottom))),
        "width": int(right - x),
        "height": int(bottom - y),
        "colour": png(im[y:bottom, x:right]),
        "response": png(score),
        "mask": png(mask * 255),
        "peak": int(score.max()),
        "threshold": float(max(score.max() * 0.85, 100)),
        "components": int(n - 1),
        "point": loc,
    }
