"""Four-pose, fixed-point tool calibration. All distances in this module are mm."""
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from . import ROOT
from .console import MotionRefused

PROFILE = ROOT / "configs/lento-tcp.local.json"
PENDING = ROOT / ".runs/lento-tcp/pivot.json"
DWELL = 2.5
MIN_ANGLE = 10.


def write(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def current():
    for path in (PENDING, PROFILE):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def revision(record):
    if not record:
        return "nominal"
    content = {k:record.get(k) for k in ("id", "signature", "samples", "fit")}
    return hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()


def archive(record):
    folder = ROOT / ".runs/calibration" / record["id"]
    write(folder / "pivot.json", record)


def activate(record, report):
    # Called only after independent live and held-out validation, under the gateway lock.
    if record.get("phase") != "verifying" or report.get("tcp_verified") is not True:
        raise MotionRefused("四点标定尚未完成复核")
    active = dict(record, phase="active", verified_at=time.time(), verification=report)
    if PROFILE.exists():
        archive(json.loads(PROFILE.read_text(encoding="utf-8")))
    archive(active)
    write(PROFILE, active)
    PENDING.unlink()


def rotation_distance(a, b):
    cosine = (np.trace(np.asarray(a).T @ np.asarray(b))-1)/2
    return math.degrees(math.acos(float(np.clip(cosine, -1., 1.))))


def solve(samples, limit):
    """Eliminate the unknown fixed reference by centring p_i + R_i d = c."""
    if len(samples) != 4:
        raise MotionRefused("需要四个姿态")
    rotations = np.asarray([s["rotation"] for s in samples], float)
    positions = np.asarray([s["tcp_mm"] for s in samples], float)
    if (rotations.shape != (4, 3, 3) or positions.shape != (4, 3)
            or not np.isfinite(positions).all() or not np.isfinite(rotations).all()
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1.e-6)
            or not np.allclose(np.linalg.det(rotations), 1.)):
        raise MotionRefused("四点位姿数据无效")
    design = (rotations - rotations.mean(axis=0)).reshape(-1, 3)
    rhs = (positions.mean(axis=0) - positions).ravel()
    d, _, rank, sv = np.linalg.lstsq(design, rhs, rcond=None)
    if rank != 3 or sv[-1] < .12 or sv[0]/sv[-1] > 15:
        raise MotionRefused("姿态变化集中在同一转轴，请换一个俯仰或滚转角度采集")
    points = positions + rotations @ d
    centre = points.mean(axis=0)
    errors = np.linalg.norm(points - centre, axis=1)
    if not np.isfinite(d).all() or np.linalg.norm(d) > 40:
        raise MotionRefused("求出的偏移超出夹指尺寸范围，请检查定位治具及固定参考点")
    if errors.max() > min(2., limit/2):
        raise MotionRefused(f"第 {int(errors.argmax())+1} 点残差最大，达 {errors.max():.2f} mm，请重新对准同一固定点")
    return {"offset_mm": d.tolist(), "reference_mm": centre.tolist(), "errors_mm": errors.tolist(),
            "max_mm": float(errors.max()), "rms_mm": float(np.sqrt(np.mean(errors**2))),
            "condition": float(sv[0]/sv[-1]), "frame": "firmware_tcp"}


class Collector:
    """Only a foreground calibration page requests samples. No actuator calls."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = None
        self.last = 0.

    def command(self, action, data, signature, limit, read_pose):
        rec = current()
        if action == "tcp-start":
            if PENDING.exists():
                raise MotionRefused("已有采集会话，请继续采集或先取消")
            identifier = str(time.time_ns())
            rec = {"id": identifier, "phase":"collecting", "signature": signature,
                   "created_at":time.time(), "samples":[], "fit":None}
            write(ROOT / ".runs/calibration" / identifier / "session.json",
                  dict(id=identifier, mode="tcp", created_at=rec["created_at"], min_samples=4))
            self.reset()
        elif not PENDING.exists() or rec["id"] != data.get("id"):
            raise MotionRefused("当前四点会话已变更，请刷新页面")
        elif action == "tcp-cancel":
            archive(dict(rec, phase="cancelled"))
            PENDING.unlink()
            self.reset()
            return {"message":"已取消，原配置未改动"}
        elif rec["signature"] != signature:
            raise MotionRefused("标定或模型已变化，请取消并新建四点会话")
        elif action == "tcp-undo":
            if rec["samples"]:
                rec["samples"].pop()
            rec.update(phase="collecting", fit=None, error=None)
            self.reset()
        elif action == "tcp-tick":
            if rec["phase"] != "collecting":
                return {"message":rec.get("error") or "等待独立复核"}
            try:
                sample = read_pose()
                progress = self._tick(rec, sample)
            except Exception:
                self.reset()
                raise
            if progress:
                return progress
            if len(rec["samples"]) == 4:
                try:
                    rec.update(fit=solve(rec["samples"], limit), phase="verifying")
                except MotionRefused as exc:
                    rec.update(phase="failed", error=str(exc))
        else:
            raise MotionRefused("未知四点标定操作")
        write(PENDING, rec)
        archive(rec)
        return {"id":rec["id"], "phase":rec["phase"], "count":len(rec["samples"]),
                "message":rec.get("error") or ("已采齐，正在自动复核" if rec["phase"]=="verifying"
                                               else f"已采集 {len(rec['samples'])} / 4")}

    def _tick(self, rec, s):
        now = time.monotonic()
        previous = rec["samples"]
        if previous:
            if abs(s["jaw_deg"]-previous[0]["jaw_deg"]) > 1.:
                raise MotionRefused("夹爪开度已变化，请保持与第一点相同的开度")
            distance = min(rotation_distance(s["rotation"], p["rotation"]) for p in previous)
            if distance < MIN_ANGLE:
                self.reset()
                return {"message":f"请换姿态对准同一参考点，当前与最近姿态相差 {distance:.1f}°，需至少 {MIN_ANGLE:g}°"}
            # A fixed tip cannot move by more than the chord traced by its offset.
            # Reject intermediate stops without fitting to the D405 check data.
            for ref in previous:
                angle = rotation_distance(s["rotation"], ref["rotation"])
                delta = np.subtract(s["tcp_mm"], ref["tcp_mm"])
                if np.linalg.norm(delta) > 80 * math.sin(math.radians(angle/2)) + 4.:
                    raise MotionRefused("当前位置与固定点不相符，等待重新对准")
                diff = np.subtract(s["rotation"], ref["rotation"])
                axis = np.linalg.svd(diff)[0][:, -1]
                if abs(float(axis @ delta)) > 4.:
                    raise MotionRefused("参考点沿旋转轴偏移过大，等待重新对准")
        a = self.anchor
        if (a is None or now-self.last > 2. or s["revision"] <= a["revision"]
                or np.linalg.norm(np.subtract(a["tcp_mm"], s["tcp_mm"])) > 1.
                or rotation_distance(a["rotation"], s["rotation"]) > .25):
            self.anchor, self.since = s, now
        self.last = now
        left = DWELL - (now-self.since)
        if left > 0:
            return {"message":f"第 {len(previous)+1} 点停稳采集中，剩余 {left:.1f} 秒", "remaining":left}
        previous.append(s)
        self.reset()
        return None
