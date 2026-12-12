"""Paired cold demonstrations. Convert registered monocular measurements, never drive hardware."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from ..files import digest, inside, key, read, save
from .motion import describe, resample
from .pairs import EXTRA, events

COLUMNS = ("s_mm", "lateral_mm", "height_mm", "work_rad", "travel_rad")


def read_path(path, length):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    if not np.isfinite(length) or not length > 0 or len(data) < 12:
        raise ValueError("焊缝长度或帧数量无效")
    mask = []
    columns = []
    t = np.array([float(r["time_s"]) for r in data])
    if t[0] < 0 or np.diff(t).max() > 0.25:
        raise ValueError("请截取连续示范，时间应相对视频起点，最大缺帧间隔 250 ms")
    for j, col in enumerate(COLUMNS):
        values = [r.get(col, "").strip() for r in data]
        mask.append(bool(all(values)))
        if not mask[-1] and (j < 2 or any(values)):
            raise ValueError("通道须全段有效或整列留空 " + col)
        a = np.array(values, float) if mask[-1] else np.zeros_like(t)
        columns.append(a / length if j < 3 else np.unwrap(a))
    q = resample(t, np.stack(columns, axis=-1))
    if abs(q[0, 0]) > 0.08 or abs(q[-1, 0] - 1) > 0.08:
        raise ValueError("请核对焊缝方向、单位和起终点")
    return q, mask, float(t[0]), float(t[-1])


def import_pairs(manifest: Path, out: Path):
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        entries = list(csv.DictReader(f))
    rows = []
    measurements, spans, hashes = set(), {}, {}
    for r in entries:
        if not any(r.get(k) for k in EXTRA):
            continue
        if r.get("reviewed") != "yes" or not all(r[k].strip() for k in EXTRA):
            raise ValueError(r["id"] + " 的视频、解释、依据或审核信息不全")
        src = inside(manifest.parent, r["source"])
        track = inside(manifest.parent, r["track"])
        region = [float(r["left"]), float(r["right"])]
        length = float(r["seam_mm"])
        q, mask, a, b = read_path(track, length)
        if src not in hashes:
            hashes[src] = digest(src)
        sha, tr = hashes[src], digest(track)
        meta = track.with_suffix(".metadata.json")
        if meta.is_file():
            info = read(meta)
            if (
                info["video_sha256"] != sha
                or info["trajectory_sha256"] != tr
                or not np.isclose(info["length_mm"], length, rtol=1.0e-3, atol=0.1)
            ):
                raise ValueError("测量与视频、轨迹摘要或焊缝长度不符")
        if tr in measurements or any(a < y and x < b for x, y in spans.get(sha, [])):
            raise ValueError("重复测量或视频区间重叠 " + r["id"])
        spans.setdefault(sha, []).append((a, b))
        measurements.add(tr)
        cap = cv2.VideoCapture(str(src))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or fps <= 0 or cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps < b - 0.05:
                raise ValueError("视频无法读取或时间范围不符")
            cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("无法读取起始观测")
        finally:
            cap.release()
        uid = key(r["id"])
        for field in ("operator", "pair"):
            key(r[field])
        image = "images/" + uid + ".png"
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / image).write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        row = {
            k: r[k]
            for k in (
                "id",
                "operator",
                "condition",
                "side",
                "pair",
                "split",
                "process",
                "geometry",
                "description",
                "reason",
                "reviewer",
            )
        }
        actions = events(q, region, b - a)
        for ev in actions:
            ev["start"] += a
            ev["end"] += a
        row.update(
            mask=mask,
            kind="expert",
            group=r["operator"],
            reviewed=True,
            region=region,
            duration=b - a,
            seam_mm=length,
            image=image,
            source_hash=sha,
            source_span=[a, b],
            measurement_hash=tr,
            image_hash=digest(out / image),
            instruction="在仿真中沿接头生成一次连续运枪轨迹。",
            events=actions,
            q=q.tolist(),
            features=describe(q, region, mask),
        )
        rows.append(row)
    return rows


def tool_pose(image_points, camera, tool):
    """Calibrated PnP. Coordinates are in mm. Requires non-coplanar, rigid 3D landmarks."""
    objects = np.asarray(tool["landmarks_mm"], np.float64)
    points = np.asarray(image_points, np.float64)
    k = np.asarray(camera["K"], np.float64)
    dist = np.asarray(camera["distortion"], np.float64)
    if (
        objects.ndim != 2
        or objects.shape[1] != 3
        or len(objects) < 6
        or points.shape != (len(objects), 2)
        or np.linalg.matrix_rank(objects - objects.mean(0)) != 3
        or k.shape != (3, 3)
        or not all(np.isfinite(x).all() for x in [objects, points, k, dist])
    ):
        raise ValueError("至少 6 个已标定的非共面对应点")
    success, v, p = cv2.solvePnP(objects, points, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not success:
        raise ValueError("位姿求解失败")
    rot = cv2.Rodrigues(v)[0]
    if (objects @ rot.T + p.ravel())[:, 2].min() <= 0:
        raise ValueError("控制点在相机后方")
    projected = cv2.projectPoints(objects, v, p, k, dist)[0].reshape(-1, 2)
    rms = np.sqrt(np.mean(np.sum((projected - points) ** 2, axis=1)))
    if not np.isfinite(rms) or not rms <= camera["max_reprojection_px"]:
        raise ValueError("重投影误差超出采集方案允许范围")
    tip = rot @ np.asarray(tool["tcp_mm"], float) + p.ravel()
    axis = rot @ np.asarray(tool["axis"], float)
    if (
        not np.isfinite(tip).all()
        or not np.isfinite(axis).all()
        or tip.shape != (3,)
        or axis.shape != (3,)
        or np.linalg.norm(axis) < 1.0e-9
    ):
        raise ValueError("工具点或方向无效")
    return tip, axis / np.linalg.norm(axis), rms


def measure_markers(video: Path, registration: Path, output: Path):
    """Single RGB, fixed camera. Recover registered intervals, never invent depth."""
    setup = read(registration)
    tool, camera = setup["tool"], setup["camera"]
    if not 0 < camera["max_reprojection_px"] < float("inf"):
        raise ValueError("无效标定误差")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    detector = cv2.aruco.ArucoDetector(dictionary)
    if (
        len(set(tool["ids"])) != len(tool["ids"])
        or len(tool["landmarks_mm"]) != 4 * len(tool["ids"])
        or not all(isinstance(i, int) and 0 <= i < 100 for i in tool["ids"])
    ):
        raise ValueError("标记编号或刚体角点数不符")
    from .registration import SeamFrame

    local = SeamFrame(setup)
    lo, hi = setup.get("range_s", [0.0, float("inf")])
    if not 0 <= lo < hi:
        raise ValueError("无效片段时间")
    meta = output.with_suffix(".metadata.json")
    if output.exists() or meta.exists():
        raise FileExistsError(output)
    cap = cv2.VideoCapture(str(video))
    rows = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if list(frame.shape[1::-1]) != camera["resolution"]:
                raise ValueError("视频分辨率与标定不一致")
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t < lo:
                continue
            if t >= hi:
                break
            corners, ids, _ = detector.detectMarkers(frame)
            if ids is None:
                continue
            found = dict(zip(ids.flatten(), corners))
            if any(n not in found for n in tool["ids"]):
                continue
            points = np.vstack([found[n].reshape(-1, 2) for n in tool["ids"]])
            tip, axis, err = tool_pose(points, camera, tool)
            measurement = local.project(tip, axis, rows[-1][1] if rows else None)
            rows.append([t, *measurement, err])
    finally:
        cap.release()
    if len(rows) < 12 or not np.isfinite(rows).all():
        raise ValueError("有效标记点不足")
    times = np.array(rows)[:, 0]
    if np.diff(times).min() <= 0 or np.diff(times).max() > 0.25:
        raise ValueError("时间缺失或标记长时遮挡，请拆分片段")
    with output.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", *COLUMNS, "rms_px"])
        w.writerows(rows)
    save(
        meta,
        {
            "video_sha256": digest(video),
            "trajectory_sha256": digest(output),
            "registration_sha256": digest(registration),
            "length_mm": float(local.arc[-1]),
            "samples": len(rows),
            "range_s": [rows[0][0], rows[-1][0]],
            "rms_px_max": float(np.max(np.asarray(rows)[:, -1])),
        },
    )
    return len(rows)
