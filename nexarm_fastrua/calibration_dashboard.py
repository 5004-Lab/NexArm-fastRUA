"""Persistent calibration sessions, pose capture and automatic calibration runs."""

from contextlib import contextmanager
import json
import logging
import re
import secrets
import threading
import time

import cv2
import httpx
import numpy as np
from PIL import Image

from . import ROOT
from .auto_calibration import AutomaticCalibration
from .bridge_motion import PRECISION_TICKS
from .calibration_workflows import MODES, depth_observation, solve
from .cameras import Cameras
from .chessboard import board_corners, capture_board, draw_board, object_points
from .cli import load_config
from .console import Console, joint_motion_timeout, settled_receipt
from .handeye import rotation_deg
from .kinematic_pose import model_poses
from .lento_tcp import (begin_auto_pivot, check_calibration_stillness, operate_pivot, pivot_snapshot,
                        readiness, reset_pivot_dwell, save_auto_pivot)
from .tcp_automatic import AutoPivot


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


def recent_motions(folder, count=20):
    paths = sorted(folder.glob("motion-*.json"), reverse=True)
    return [read(path) for path in paths[:count]]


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
        self.automatic_session = None
        self.tcp_watch = None

    def status(self, identifier=None):
        sessions = [read(path) for path in sorted(DATA.glob("*/session.json"), reverse=True)[:30]]
        result = {"sessions": sessions, "robot": self.real.robot(), "busy": self.real.calibration_action}
        with self.real.lock:
            result["real_active"] = self.real.process is not None and self.real.process.poll() is None
        if identifier == "tcp":
            record, last = pivot_snapshot()
            if record.get("phase") == "automatic" and result["busy"] != "auto":
                record.update(phase="failed", error="自动标定已中断，取消本次标定后可重新点选。")
            pending = record.get("phase") == "verifying"
            check = readiness(load_config(CONFIG), idle=not (result["busy"] or result["real_active"])
                              and (pending or (record.get("phase") == "active" and not last)))
            motions = recent_motions(DATA / record["id"]) if record.get("id") else []
            result.update(pivot=record, check=check, motions=motions)
            return result
        if identifier:
            folder = session_folder(identifier)
            rows = [sample_summary(folder, read(path)) for path in sorted(folder.glob("sample-*/sample.json"))]
            reports = sorted(folder.glob("report-*.json"), reverse=True)
            report = read(reports[0]) if reports else None
            auto_path = folder / "automatic.json"
            automatic = read(auto_path) if auto_path.exists() else None
            if automatic and automatic["active"] and self.automatic_session != identifier:
                automatic.update(active=False, stage="interrupted", message="服务已重启，已采样本可查看和继续手工求解。")
            current = [row["id"] for row in rows if not row["error"] and not row["excluded"]]
            result.update(session=read(folder / "session.json"), samples=rows, report=report, automatic=automatic,
                          stale=bool(report and report["sample_ids"] != current),
                          calculations=[{k: entry[k] for k in ("at", "passed", "error", "filename")}
                                        for entry in (read(path) for path in reports[:20])],
                          motions=recent_motions(folder))
        return result

    @contextmanager
    def reserve(self, action):
        with self.real.lock:
            if self.real.manual and self.real.manual.status.get("active"):
                raise ValueError("机械臂控制台正在执行操作。")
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

    def capture(self, folder, session, *, frame=None, corners=None):
        config = load_config(CONFIG)
        mode = session["mode"]
        if mode == "rgbd":
            # Sensor alignment uses synchronized image timestamps and a stationary board.
            config["camera_mount"] = "fixed"
        slot = max((int(p.name.split("-")[-1]) for p in folder.glob("sample-*")), default=0) + 1
        if slot > 60:
            raise ValueError("本会话已记录 60 次采集，请新建会话。")
        console = Console(config) if frame is None else None
        sample = folder / f"sample-{slot:03d}"
        record = {"id": sample.name, "at": time.time(), "error": None, "excluded": False}
        columns, rows = session["columns"], session["rows"]
        try:
            if mode == "external":
                cameras = Cameras(console, config)
                record.update(self.capture_external(console, cameras, config, sample, columns, rows))
            else:
                if frame is None:
                    frame = Cameras(console, config).capture("head", not_before=time.monotonic())
                record.update(stamp=frame.stamp, intrinsics=frame.metadata["intrinsics"],
                              geometry_sha256=frame.metadata.get("geometry_sha256"))
                if mode == "wrist":
                    mounts = frame.metadata.get("T_base_mounts", {})
                    if "firmware_tcp" not in mounts:
                        raise ValueError("缺少已校准的 NexArm 六轴位姿。")
                    record.update(T_base_mounts=mounts, kinematics_sha256=frame.metadata["kinematics_sha256"],
                                  feedback=frame.metadata["robot_feedback"], tcp_mm=(np.asarray(mounts["firmware_tcp"])[:3,3]*1000).tolist())
                record.update(capture_board(frame, sample, columns=columns, rows=rows,
                                            square_mm=session["square_mm"], corners=corners))
                if mode == "rgbd":
                    depth = depth_observation(record)
                    record["depth_summary"] = {key: depth[key] for key in ("distance_mm", "valid_percent", "valid_corners")}
                    if console is None and depth["valid_percent"] < 60:
                        raise ValueError(f'此视角仅 {depth["valid_percent"]:.0f}% 的角点具有有效原生深度。')
            record.update(square_mm=session["square_mm"], inner_corners=[columns, rows])
            self.check_distinct(folder, record)
        except EXPECTED_ERRORS as exc:
            record["error"] = str(exc)
        finally:
            if console is not None:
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
            if (console.vendor_model is None or not console.overlay_signature
                    or not state.get("fastrua_pose_settling")):
                raise ValueError("缺少已校准的运动模型或 Fast-RUA 停稳回执支持。")
            check_calibration_stillness(state)
            start = [row[0] for row in state["feedback"]]
            joint_idx = joint - 1
            target = start.copy()
            requested = console.vendor_model.angle(joint_idx, start[joint_idx]) + delta
            target[joint_idx] = console.vendor_model.position_for_angle(joint_idx, requested)
            angles = console.check_joint_command(state, target)
            event.update(start_pulses=start, target_pulses=target, completion_mode="settled_pose")
            with self.command_lock:
                if self.cancel.is_set():
                    raise ValueError("点动已停止。")
                self.console = console
                console._claim_control()
                # Same single-segment contract as Fast-RUA. No endpoint trim or jaw command.
                console.post("move-joints", {"angles": [*angles[:5], None], "completion_mode": "settled_pose"})
            span = abs(target[joint_idx] - start[joint_idx])
            result = console.wait_motion(timeout=joint_motion_timeout(span), target=target, settle_to_pose=True)
            if (self.cancel.is_set() or not console.owned or not result.get("armed")
                    or not settled_receipt(result, target)):
                raise ValueError("点动已中断或停稳回执不匹配，未确认到位。")
            actual = [row[0] for row in result["feedback"]]
            measured = console.vendor_model.angle(joint_idx, actual[joint_idx])
            error = measured - angles[joint_idx]
            event.update(actual_pulses=actual, tcp_mm=result["tcp"], actual_deg=round(measured, 2),
                         target_deg=round(angles[joint_idx], 2), residual_deg=round(error, 2))
            # Stationary feedback is not proof of accurate arrival. Keep the existing
            # precision check on the requested axis, but never drive back to chase it.
            if abs(actual[joint_idx] - target[joint_idx]) > PRECISION_TICKS:
                event["error"] = f"J{joint} 已停稳，偏差 {error:+.2f}°。未自动补动，请重新核对位置。"
        except EXPECTED_ERRORS as exc:
            event["error"] = str(exc)
        finally:
            with self.command_lock:
                if self.cancel.is_set():
                    event.setdefault("error", "点动已停止。")
                self.console = None
                try:
                    console.close()
                except EXPECTED_ERRORS as exc:
                    event.setdefault("error", str(exc))
        write(folder / f"motion-{time.time_ns()}.json", event)
        return event

    def stop(self):
        with self.command_lock:
            if self.real.calibration_action in ("jog", "auto"):
                self.cancel.set()
                if self.console:
                    self.console.stop()
        return {"ok": True}

    def start_tcp_auto(self, data):
        point = data.get("click")
        if (not isinstance(point, list) or len(point) != 2 or
                not all(type(n) in (float, int) and 0 < n < 1 for n in point)):
            raise ValueError("请选择外部相机画面中的标记中心")
        config = load_config(CONFIG)
        reservation = self.reserve("auto")
        reservation.__enter__()
        try:
            record = begin_auto_pivot(config, data)
            watch = {"key": secrets.token_urlsafe(24), "at": 0., "ready": threading.Event()}
            self.tcp_watch = watch
        except BaseException:
            reservation.__exit__(None, None, None)
            raise

        def monitored():
            return self.tcp_watch is watch and time.monotonic() - watch["at"] < 4.

        def watchdog():
            while self.tcp_watch is watch and not self.cancel.wait(.25):
                if not monitored():
                    with self.command_lock:
                        if self.tcp_watch is watch and not monitored():
                            self.cancel.set()
                            if self.console:
                                self.console.stop()
                            return

        def run():
            try:
                # A lost or cancelled start response cannot cause unattended movement.
                if not watch["ready"].wait(5) or self.cancel.is_set() or not monitored():
                    raise RuntimeError("未收到标定页面的在线信号，已取消")
                threading.Thread(target=watchdog, name="tcp-page-watch", daemon=True).start()
                robot = Console(config, allow_motion=True, receipt_source="calibration")
                try:
                    with self.command_lock:
                        self.console = robot
                    fit = AutoPivot(robot, record, self.cancel, self.command_lock, monitored).run()
                finally:
                    with self.command_lock:
                        self.console = None
                        robot.close()
                with self.command_lock:
                    if self.cancel.is_set() or not monitored():
                        raise RuntimeError("标定已停止，未应用配置")
                    save_auto_pivot(dict(record, phase="verifying", fit=fit, message="四个姿态已采齐，正在独立核验"))
                    self.tcp_watch = None
            except Exception as exc:
                if not isinstance(exc, EXPECTED_ERRORS):
                    logging.exception("Automatic TCP calibration failed")
                reason = "已停止或页面连接中断，请现场确认停稳" if self.cancel.is_set() else str(exc)
                save_auto_pivot(dict(record, phase="failed", error=reason[:240] or "自动标定中断"))
            else:
                readiness(config, idle=True)
            finally:
                self.tcp_watch = None
                reservation.__exit__(None, None, None)

        try:
            threading.Thread(target=run, name="tcp-automatic", daemon=True).start()
        except BaseException:
            self.tcp_watch = None
            reservation.__exit__(None, None, None)
            raise
        return {"id": record["id"], "watch": watch["key"]}

    def start_automatic(self, folder, session, *, resume=False):
        if session["mode"] not in ("wrist", "rgbd"):
            raise ValueError("自动调姿适用于固定棋盘和腕部 D405。外部相机模式需把棋盘刚性安装在末端。")
        reservation = self.reserve("auto")
        reservation.__enter__()
        try:
            previous_path = folder / "automatic.json"
            previous = read(previous_path) if resume and previous_path.is_file() else None
            if resume and (not previous or previous["stage"] == "done"):
                raise ValueError("只有中断的自动标定会话可以继续采样。")
            records = []
            if resume:
                records = [read(p) for p in sorted(folder.glob("sample-*/sample.json"))]
            elif any(folder.glob("sample-*/sample.json")):
                session = self.create(session)
                folder = session_folder(session["id"])
        except BaseException:
            reservation.__exit__(None, None, None)
            raise
        self.automatic_session = session["id"]
        path = folder / "automatic.json"
        valid = sum(not record["error"] and not record["excluded"] for record in records)
        message = f"保留 {valid} 组有效样本，正在读取当前姿态。" if resume else "正在读取 D405 和六轴反馈。"
        now = time.time()
        progress = {"active": True, "stage": "starting", "message": message, "at": now,
                    "steps": [*(previous["steps"] if previous else []), {"stage": "starting", "message": message, "at": now}],
                    "valid": valid, "target": 16 if session["mode"] == "wrist" else 4}

        def publish(stage, message, **details):
            progress.update(stage=stage, message=message, active=stage not in ("done", "stopped", "failed"))
            progress.update(details)
            event = {"stage": stage, "message": message, "at": time.time(), **details}
            progress["steps"] = [*progress["steps"], event]
            write(path, progress)

        def run():
            try:
                config = load_config(CONFIG)
                with self.command_lock:
                    if self.cancel.is_set():
                        raise RuntimeError("自动标定已停止。")
                    self.console = Console(config, allow_motion=True, receipt_source="calibration")
                try:
                    automation = AutomaticCalibration(
                        self.console, config, session, self.cancel, self.command_lock, publish,
                        samples=lambda: [read(p) for p in sorted(folder.glob("sample-*/sample.json"))],
                        capture=lambda frame, corners: self.capture(folder, session, frame=frame, corners=corners),
                        calculate=lambda: self.calculate(folder, session),
                    )
                    report = automation.run()
                    if self.cancel.is_set():
                        publish("stopped", "自动标定已停止，已采样本已保存。")
                    else:
                        publish("done" if report["passed"] else "failed",
                                "自动标定与验证通过。" if report["passed"] else report["error"] or "已计算，精度验证未通过。")
                finally:
                    with self.command_lock:
                        console, self.console = self.console, None
                        console.close()
            except Exception as exc:
                if not isinstance(exc, EXPECTED_ERRORS):
                    logging.exception("Automatic calibration failed")
                if self.cancel.is_set():
                    publish("stopped", "自动标定已停止，已采样本已保存。")
                else:
                    publish("failed", str(exc) or "自动标定中断。")
            finally:
                self.automatic_session = None
                reservation.__exit__(None, None, None)

        try:
            write(path, progress)
            threading.Thread(target=run, name="nexarm-auto-calibration", daemon=True).start()
        except BaseException:
            self.automatic_session = None
            reservation.__exit__(None, None, None)
            raise
        return {"ok": True, "id": session["id"]}

    def operate(self, action, data):
        if action == "stop":
            return self.stop()
        if action == "tcp-auto":
            return self.start_tcp_auto(data)
        if action == "tcp-watch":
            watch = self.tcp_watch
            if not watch or data.get("watch") != watch["key"] or self.cancel.is_set():
                return {"active": False}
            now = time.monotonic()
            if watch["at"] and now-watch["at"] >= 4.:
                return {"active": False}
            watch["at"] = now
            watch["ready"].set()
            return {"active": True}
        if action == "auto":
            folder = session_folder(data.get("id"))
            return self.start_automatic(folder, read(folder / "session.json"), resume=data.get("resume") is True)
        with self.reserve(action):
            if action in ("tcp-start", "tcp-tick", "tcp-undo", "tcp-cancel"):
                if action == "tcp-undo" and pivot_snapshot()[0].get("method") == "d405_aruco23":
                    raise ValueError("自动四点会话不可混入手动采样，请取消后重新点选")
                if action == "tcp-tick":
                    last = recent_motions(session_folder(data.get("id")), count=1)
                    if last and last[0].get("error") and data.get("resume_after") != last[0]["at"]:
                        reset_pivot_dwell()
                        return {"paused": True, "message": "点动未到位，采集已暂停。请核对参考点后再继续。"}
                result = operate_pivot(load_config(CONFIG), action, data)
                if result.get("phase") == "verifying":
                    readiness(load_config(CONFIG), idle=True)
                return result
            if action == "create":
                return self.create(data)
            folder = session_folder(data.get("id"))
            session = read(folder / "session.json")
            if session.get("mode") == "tcp":
                record, _ = pivot_snapshot()
                if (action != "jog" or record.get("id") != session["id"]
                        or record.get("phase") != "collecting"):
                    raise ValueError("当前四点会话不允许此操作")
            if action == "capture":
                return self.capture(folder, session)
            if action == "solve":
                return self.calculate(folder, session)
            if action == "jog":
                reset_pivot_dwell()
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
