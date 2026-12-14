"""Read-only field measurements for the Lento gripper centre, on the robot host."""
from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile
import time

import httpx
import numpy as np
from PIL import Image, ImageDraw

from . import ROOT
from .cameras import Cameras
from .console import Console, MotionRefused

RECORD = ROOT / ".runs" / "lento-tcp" / "measurements.json"
POINTS = ("基准点", "取物点", "放置点")
PENDING = "当前标定缺少夹持中心实测记录，请在下方完成 TCP 核验"


@lru_cache(maxsize=32)
def _digest(path, inode, size, mtime, ctime):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(config):
    files = [Path(config[key]) for key in ("calibration", "native_geometry", "realsense_geometry")]
    files += [Path(__file__).with_name(name) for name in ("native_kinematics.py", "console_overlay.py")]
    files += [Path(config["console_source"]) / name for name in
              ("src/joints.json", "nexarm/kinematics.py", "public/model/nexarm.urdf", "src/workcell.json")]
    values = [config[k] for k in ("table_z_m", "camera_mount", "kinematics_backend",
                                  "calibrated_console_overlay", "console_url", "workspace_m")]
    values.append(tolerance(config))
    for path in files:
        s = path.stat()
        values.append(_digest(path, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return hashlib.sha256(json.dumps(values, allow_nan=False).encode()).hexdigest()


def tolerance(config):
    limit = float(config.get("max_calibration_error_mm", 5))
    if not math.isfinite(limit) or limit <= 0:
        raise MotionRefused("标定误差配置无效")
    return min(limit, 5.)


def _point_error(config, point, previous):
    actual, predicted = (np.asarray(point[key], float) for key in ("reference_mm", "tcp_mm"))
    if (point["projection_confirmed"] is not True or actual.shape != (3,) or predicted.shape != (3,)
            or not np.isfinite([actual, predicted]).all()):
        raise MotionRefused("缺少有效的实测坐标或夹持中心投影确认")
    limit = tolerance(config)
    error = float(np.linalg.norm(actual - predicted))
    if error > limit:
        raise MotionRefused(f"三维偏差 {error:.2f} mm，超过 {limit:g} mm。请检查基准点、桌面高度和工具标定，重新采集")
    for prior in previous:
        if any(np.linalg.norm(np.subtract(point[k][:2], prior[k][:2])) <= 2 * limit
               for k in ("reference_mm", "tcp_mm")):
            raise MotionRefused("与已记录的点重合，请在不同位置核验取物点和放置点")
    return error


def _points(config, signature):
    try:
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        if record["signature"] != signature:
            return []
        points = record["points"]
        if not isinstance(points, list) or len(points) > len(POINTS):
            return []
        for i, point in enumerate(points):
            if (point["name"] != POINTS[i] or point["height_mm"] <= 0
                    or point["reference_mm"][2] != point["height_mm"] + config["table_z_m"] * 1000):
                return []
            _point_error(config, point, points[:i])
        return points
    except (OSError, KeyError, IndexError, TypeError, ValueError, OverflowError, MotionRefused):
        return []


def readiness(config):
    if config.get("tcp_verified") is True:
        return {"tcp_verified": True, "notice": ""}
    try:
        points = _points(config, fingerprint(config))
        limit = tolerance(config)
    except (OSError, KeyError, TypeError, ValueError, MotionRefused):
        return {"tcp_verified": False, "notice": "现场几何或标定文件不可用，请检查相机标定"}
    done = len(points) == len(POINTS)
    return {"tcp_verified": done, "notice": "" if done else PENDING,
            "completed": len(points), "total": len(POINTS), "limit_mm": limit,
            "next_point": None if done else POINTS[len(points)]}


def _save(signature, points):
    RECORD.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=RECORD.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump({"signature": signature, "points": points}, stream, allow_nan=False, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, RECORD)
    finally:
        temporary.unlink(missing_ok=True)


def _stationary(robot):
    state = robot.state()
    robot.check_joint_readiness(state)
    if state.get("armed") is not False or robot.owned:
        raise MotionRefused("核验前请停稳并解除使能")
    if (not robot.native or not robot.overlay_signature
            or state.get("fastrua_native_geometry_signature") != robot.native.signature):
        raise MotionRefused("当前控制器与现场模型不匹配")
    robot.target(np.asarray(state["tcp"]) / 1000)
    return state


def _unchanged(initial, current):
    if not (np.linalg.norm(np.subtract(initial["tcp"], current["tcp"])) <= 1.
            and np.max(np.abs(np.subtract(initial["angles"], current["angles"]))) <= .25):
        raise MotionRefused("夹爪或机械臂位姿已变化，请停稳后重新采集")


def _projection(robot, state):
    cameras = Cameras(robot, robot.config)
    frame = cameras.capture("head", refresh=True, not_before=time.monotonic())
    _, transform = cameras.calibration(frame=frame)
    centre = robot.native.pose({"feedback": frame.metadata["robot_feedback"]})[:3, 3]
    if not np.linalg.norm(centre * 1000 - state["tcp"]) <= 1.:
        raise MotionRefused("采集时位姿发生变化，请重新采集")
    x, y, z = transform[:3, :3].T @ (centre - transform[:3, 3])
    k = frame.metadata["intrinsics"]
    if not z > 0:
        raise MotionRefused("夹持中心不在相机前方，请检查手眼标定")
    u, v = k["fx"] * x / z + k["ppx"], k["fy"] * y / z + k["ppy"]
    image = Image.fromarray(frame.rgb)
    if not (0 <= u < image.width and 0 <= v < image.height):
        raise MotionRefused("夹持中心投影在画面外，请检查手眼标定")
    draw = ImageDraw.Draw(image)
    for color, width in (("white", 4), ("red", 2)):
        draw.line((u-13, v, u+13, v), fill=color, width=width)
        draw.line((u, v-13, u, v+13), fill=color, width=width)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=94)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), [float(u), float(v)]


class FieldCheck:
    """Called under the gateway's motion lock. No control lease or motion commands."""
    def __init__(self):
        self.sample = None

    def handle(self, config, op, data):
        if op not in ("tcp-sample", "tcp-verify"):
            raise MotionRefused("未知核验操作")
        signature = fingerprint(config)
        points = _points(config, signature)
        if config.get("tcp_verified") is True or len(points) == len(POINTS):
            raise MotionRefused("现场核验已完成，请刷新工作台")
        if op == "tcp-verify":
            sample = self.sample
            if (not sample or data.get("token") != sample["token"]
                    or sample["signature"] != signature or len(points) != sample["index"]
                    or time.monotonic() > sample["expires"]):
                raise MotionRefused("采集已过期或标定已变更，请重新采集")
        self.sample = None
        robot = Console(config, allow_motion=False)
        try:
            state = _stationary(robot)
            if op == "tcp-sample":
                jpeg, pixel = _projection(robot, state)
                _unchanged(state, _stationary(robot))
                token = secrets.token_hex(24)
                self.sample = dict(token=token, index=len(points), signature=signature, state=state,
                                   pixel=pixel, expires=time.monotonic()+300)
                return {"token": token, "jpeg": jpeg, "name": POINTS[len(points)]}
            _unchanged(sample["state"], state)
            x, y, height = (data.get(key) for key in ("x_mm", "y_mm", "height_mm"))
            if not all(type(v) in (int, float) and -2000 < v < 2000 for v in (x, y, height)) or height <= 0:
                raise MotionRefused("请填写基座 X、Y 和夹持中心距桌面的实测高度，单位为毫米")
            point = {"name": POINTS[len(points)], "time": time.time(), "height_mm": height,
                     "reference_mm": [x, y, height + config["table_z_m"] * 1000],
                     "tcp_mm": sample["state"]["tcp"], "pixel": sample["pixel"],
                     "projection_confirmed": data.get("projection_confirmed"),
                     "overlay": robot.overlay_signature, "native": robot.native.signature}
            point["error_mm"] = _point_error(config, point, points)
            if signature != fingerprint(config):
                raise MotionRefused("标定已变化，请重新采集")
            _save(signature, points + [point])
            return dict(readiness(config), error_mm=point["error_mm"], name=point["name"])
        except httpx.HTTPError:
            raise MotionRefused("无法获取现场反馈或腕部画面，请检查设备连接") from None
        finally:
            robot.close()
