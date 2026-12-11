"""Persistent calibration sessions and operator-controlled pose capture."""

from contextlib import contextmanager
import json
import re
import threading
import time

import cv2
import httpx
import numpy as np
from PIL import Image

from . import ROOT
from .calibration_workflows import MODES, depth_observation, solve
from .cameras import Cameras
from .chessboard import board_corners, capture_board, draw_board, object_points
from .cli import load_config
from .console import Console
from .handeye import rotation_deg
from .kinematic_pose import model_poses


DATA = ROOT / ".runs/calibration"
CONFIG = ROOT / "configs/nexarm.local.json"
EXPECTED_ERRORS = (ValueError, RuntimeError, OSError, cv2.error, httpx.HTTPError)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def session_folder(identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r"[0-9]{19}", identifier):
        raise ValueError("标定会话编号无效。")
    folder = DATA / identifier
    if not (folder / "session.json").is_file():
        raise ValueError("标定会话不存在。")
    return folder


def evidence(folder, item):
    if not re.fullmatch(r"sample-[0-9]{3}/(?:rgb|corners)\.jpg", item):
        raise ValueError("标定图像不存在。")
    path = folder / item
    if not path.is_file():
        raise ValueError("标定图像不存在。")
    return path


def sample_summary(folder, record):
    sample = folder / record["id"]
    preview = next((name for name in ("corners.jpg", "rgb.jpg") if (sample / name).is_file()), None)
    return {key: record.get(key) for key in ("id", "at", "error", "excluded", "tcp_mm", "feedback", "resolution",
                                             "validation_reprojection_max_px", "depth_summary")} | {
        "image": f"{sample.name}/{preview}" if preview else None,
    }


class CalibrationDashboard:
    def __init__(self, real):
        self.real = real
        self.command_lock = threading.Lock()
        self.cancel = threading.Event()
        self.console = None

    def status(self, identifier=None):
        sessions = [read(path) for path in sorted(DATA.glob("*/session.json"), reverse=True)[:30]]
        result = {"sessions": sessions, "robot": self.real.robot(), "busy": self.real.calibration_action}
        with self.real.lock:
            result["real_active"] = self.real.process is not None and self.real.process.poll() is None
        if identifier:
            folder = session_folder(identifier)
            rows = [sample_summary(folder, read(path)) for path in sorted(folder.glob("sample-*/sample.json"))]
            reports = sorted(folder.glob("report-*.json"), reverse=True)
            report = read(reports[0]) if reports else None
            current = [row["id"] for row in rows if not row["error"] and not row["excluded"]]
            result.update(session=read(folder / "session.json"), samples=rows, report=report,
                          stale=bool(report and report["sample_ids"] != current),
                          calculations=[{k: entry[k] for k in ("at", "passed", "error", "filename")}
                                        for entry in (read(path) for path in reports[:20])],
                          motions=[read(path) for path in sorted(folder.glob("motion-*.json"), reverse=True)[:20]])
        return result

    @contextmanager
    def reserve(self, action):
        with self.real.lock:
            if self.real.calibration_action or (self.real.process is not None and self.real.process.poll() is None):
                raise ValueError("真机任务或标定操作正在执行。")
            self.cancel.clear()
            self.real.calibration_action = action
        try:
            yield
        finally:
            with self.real.lock:
                self.real.calibration_action = None

    def create(self, data):
        mode = data.get("mode")
        columns, rows, square = (data.get(key) for key in ("columns", "rows", "square_mm"))
        if not isinstance(mode, str) or mode not in MODES or type(columns) is not int or type(rows) is not int or type(square) not in (int, float):
            raise ValueError("请选择标定类型并填写有效的棋盘参数。")
        object_points(columns, rows, square/1000)
        identifier = str(time.time_ns())
        folder = DATA / identifier
        folder.mkdir(parents=True)
        session = {"id": identifier, "mode": mode, "columns": columns, "rows": rows, "square_mm": square,
                   "created_at": time.time(), **MODES[mode]}
        write(folder / "session.json", session)
        return session

    def capture(self, folder, session):
        config = load_config(CONFIG)
        mode = session["mode"]
        if mode == "rgbd":
            # Sensor alignment uses synchronized image timestamps and a stationary board.
            config["camera_mount"] = "fixed"
        console = Console(config)
        slot = max((int(p.name.split("-")[-1]) for p in folder.glob("sample-*")), default=0) + 1
        if slot > 60:
            console.close()
            raise ValueError("本会话已记录 60 次采集，请新建会话。")
        sample = folder / f"sample-{slot:03d}"
        record = {"id": sample.name, "at": time.time(), "error": None, "excluded": False}
        columns, rows = session["columns"], session["rows"]
        try:
            cameras = Cameras(console, config)
            if mode == "external":
                record.update(self.capture_external(console, cameras, config, sample, columns, rows))
            else:
                frame = cameras.capture("head", not_before=time.monotonic())
                record.update(stamp=frame.stamp, intrinsics=frame.metadata["intrinsics"],
                              geometry_sha256=frame.metadata.get("geometry_sha256"))
                if mode == "wrist":
                    mounts = frame.metadata.get("T_base_mounts", {})
                    if "firmware_tcp" not in mounts:
                        raise ValueError("缺少已校准的 NexArm 六轴位姿。")
                    record.update(T_base_mounts=mounts, kinematics_sha256=frame.metadata["kinematics_sha256"],
                                  feedback=frame.metadata["robot_feedback"], tcp_mm=(np.asarray(mounts["firmware_tcp"])[:3,3]*1000).tolist())
                record.update(capture_board(frame, sample, columns=columns, rows=rows, square_mm=session["square_mm"]))
                if mode == "rgbd":
                    depth = depth_observation(record)
                    record["depth_summary"] = {key: depth[key] for key in ("distance_mm", "valid_percent", "valid_corners")}
            record.update(square_mm=session["square_mm"], inner_corners=[columns, rows])
            self.check_distinct(folder, record)
        except EXPECTED_ERRORS as exc:
            record["error"] = str(exc)
        finally:
            console.close()
        sample.mkdir(exist_ok=True)
        write(sample / "sample.json", record)
        return sample_summary(folder, record)

    @staticmethod
    def capture_external(console, cameras, config, sample, columns, rows):
        before = console.state()
        if not Cameras._pose_ready(before):
            raise ValueError("请等机械臂停稳后采集。")
        time.sleep(.12)
        frame = cameras.capture("external", not_before=time.monotonic())
        after = console.state()
        if (not Cameras._pose_ready(after)
                or np.max(np.abs(np.asarray(before["angles"][:5]) - np.asarray(after["angles"][:5]))) > .25
                or not before["revision"]-.15 <= frame.stamp <= after["revision"]+.15):
            raise ValueError("外部相机与关节反馈不同步。请在停稳后重新采集。")
        poses, signature = model_poses(after, config["console_source"], console.native)
        if "firmware_tcp" not in poses:
            raise ValueError("缺少已校准的 NexArm 六轴位姿。")
        sample.mkdir()
        Image.fromarray(frame.rgb).save(sample / "rgb.jpg")
        corners = board_corners(frame.rgb, columns, rows)
        draw_board(frame.rgb, corners, columns, rows).save(sample / "corners.jpg")
        return {"serial": "nexarm_console_external", "stamp": frame.stamp, "resolution": list(frame.rgb.shape[:2][::-1]),
                "pixels": corners.reshape(-1, 2).tolist(), "feedback": after["feedback"], "tcp_mm": after["tcp"],
                "T_base_mounts": poses, "kinematics_sha256": signature,
                "robot_revision_bracket_s": [before["revision"], after["revision"]]}

    @staticmethod
    def check_distinct(folder, record):
        for path in folder.glob("sample-*/sample.json"):
            prior = read(path)
            if prior["error"] or prior["excluded"]:
                continue
            if "depth_summary" in record:
                if abs(prior["depth_summary"]["distance_mm"] - record["depth_summary"]["distance_mm"]) < 15:
                    raise ValueError("该距离已采过。请改变棋盘到 D405 的距离后再采集。")
            else:
                old, new = (np.asarray(r["T_base_mounts"]["firmware_tcp"]) for r in (prior, record))
                if np.linalg.norm(old[:3,3]-new[:3,3]) < .01 and rotation_deg(old, new) < 5:
                    raise ValueError("当前姿态与已有样本太接近。请换一个位置或旋转方向。")

    @staticmethod
    def calculate(folder, session):
        records = [read(path) for path in sorted(folder.glob("sample-*/sample.json"))]
        selected = [record for record in records if not record["error"] and not record["excluded"]]
        limit = load_config(CONFIG).get("max_calibration_error_mm", 5)
        report = {"at": time.time(), "filename": f"report-{time.time_ns()}.json", "mode": session["mode"],
                  "sample_ids": [r["id"] for r in selected], "method": session["method"], "passed": False, "error": None}
        try:
            report.update(solve(session["mode"], selected, limit))
        except EXPECTED_ERRORS as exc:
            report["error"] = str(exc)
        write(folder / report["filename"], report)
        return report

    def jog(self, folder, data):
        joint, delta = data.get("joint"), data.get("delta_deg")
        if type(joint) is not int or not 1 <= joint <= 5 or type(delta) not in (int, float) or abs(delta) not in (1, 2, 5):
            raise ValueError("请选择 J1–J5，并使用 1°、2° 或 5° 点动。")
        console = Console(load_config(CONFIG), allow_motion=True, receipt_source="calibration")
        event = {"at": time.time(), "joint": joint, "delta_deg": delta}
        try:
            state = console.state()
            console.check_joint_readiness(state)
            if console.vendor_model is None:
                raise ValueError("缺少已校准的 NexArm 控制模型。")
            start = [row[0] for row in state["feedback"]]
            joint_idx = joint - 1
            target = start.copy()
            requested = console.vendor_model.angle(joint_idx, start[joint_idx]) + delta
            target[joint_idx] = console.vendor_model.position_for_angle(joint_idx, requested)
            angles = console.check_joint_command(state, target)
            event.update(start_pulses=start, target_pulses=target)
            with self.command_lock:
                if self.cancel.is_set():
                    raise ValueError("点动已停止。")
                self.console = console
                console._claim_control()
                console.post("move-joints", {"angles": angles})
            result = console.wait_motion(timeout=8)
            event.update(actual_pulses=[row[0] for row in result["feedback"]], tcp_mm=result["tcp"])
        except EXPECTED_ERRORS as exc:
            event["error"] = str(exc)
        finally:
            with self.command_lock:
                self.console = None
                try:
                    console.close()
                except EXPECTED_ERRORS as exc:
                    event.setdefault("error", str(exc))
        write(folder / f"motion-{time.time_ns()}.json", event)
        return event

    def stop(self):
        with self.command_lock:
            if self.real.calibration_action == "jog":
                self.cancel.set()
                if self.console:
                    self.console.stop()
        return {"ok": True}

    def operate(self, action, data):
        if action == "stop":
            return self.stop()
        with self.reserve(action):
            if action == "create":
                return self.create(data)
            folder = session_folder(data.get("id"))
            session = read(folder / "session.json")
            if action == "capture":
                return self.capture(folder, session)
            if action == "solve":
                return self.calculate(folder, session)
            if action == "jog":
                return self.jog(folder, data)
            if action == "exclude":
                identifier = data.get("sample")
                if not isinstance(identifier, str) or not re.fullmatch(r"sample-[0-9]{3}", identifier):
                    raise ValueError("无效样本。")
                path = folder / identifier / "sample.json"
                record = read(path)
                record["excluded"] = bool(data.get("excluded"))
                write(path, record)
                return sample_summary(folder, record)
            raise ValueError("未知的标定操作。")
