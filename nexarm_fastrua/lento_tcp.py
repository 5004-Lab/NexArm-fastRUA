"""Read-only field measurements for the Lento gripper centre, on the robot host."""
from __future__ import annotations

import logging
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
from tempfile import NamedTemporaryFile
import time

import httpx
import numpy as np
from PIL import Image

from . import ROOT, tcp_pivot as pivot
from .bridge_motion import ENCODER_JITTER_COUNTS, STATIONARY_SECONDS
from .cameras import Cameras
from .console import Console, MotionRefused
from .lento_jaws import jaw_centre, jaw_geometry

RECORD = ROOT / ".runs" / "lento-tcp" / "auto-result.json"


@lru_cache(maxsize=32)
def _digest(path, inode, size, mtime, ctime):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(config):
    files = [Path(config[key]) for key in ("calibration", "native_geometry", "realsense_geometry")]
    files += [Path(__file__).with_name(name) for name in ("native_kinematics.py", "console_overlay.py")]
    files += [Path(config["console_source"]) / name for name in
              ("src/joints.json", "nexarm/kinematics.py", "public/model/nexarm.urdf", "src/workcell.json",
               "public/model/meshes/left_jaw_link.STL", "public/model/meshes/right_jaw_link.STL")]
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


def _save(signature, result):
    RECORD.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=RECORD.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump({"signature": signature, "at": time.time(), **result}, stream, allow_nan=False, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, RECORD)
    finally:
        temporary.unlink(missing_ok=True)


def _stationary(robot):
    state = robot.state()
    robot.check_joint_readiness(state)
    if state.get("armed") is not False or robot.owned:
        raise MotionRefused("等待机械臂停稳并解除使能后自动核验")
    if (not robot.native or not robot.overlay_signature
            or state.get("fastrua_native_geometry_signature") != robot.native.signature):
        raise MotionRefused("当前控制器与现场模型不匹配")
    robot.target(np.asarray(state["tcp"]) / 1000)
    return state


def check_calibration_stillness(state, seconds=STATIONARY_SECONDS):
    """Examine the controller history between browser polls, including uncommanded motion."""
    scope = state.get("servo_scope") or {}
    samples = scope.get("samples") or []
    age = scope.get("age_ms")
    if not samples or age is None or not 0 <= age <= STATIONARY_SECONDS * 1000:
        raise MotionRefused("等待新鲜关节反馈，暂不点动或采集")
    end = previous = samples[-1][0]
    actual = [row[0] for row in state["feedback"]]
    for sample in reversed(samples):
        at, positions = sample[:2]
        if (sample[4] != "idle" or not 0 <= previous - at <= STATIONARY_SECONDS
                or len(positions) != 6 or any(abs(a-b) > ENCODER_JITTER_COUNTS
                                               for a, b in zip(positions, actual))):
            break
        if end - at >= seconds:
            return
        previous = at
    raise MotionRefused("关节反馈尚未持续稳定，暂不点动或采集。若持续晃动，请现场急停并排查。")


def _unchanged(initial, current):
    if not (np.linalg.norm(np.subtract(initial["tcp"], current["tcp"])) <= 1.
            and np.max(np.abs(np.subtract(initial["angles"], current["angles"]))) <= .25):
        raise MotionRefused("夹爪或机械臂位姿已变化，停稳后自动重采")


def _file_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _report(calibration):
    for path in sorted((ROOT / ".runs/calibration").glob("*/report-*.json"), reverse=True):
        report = _file_json(path)
        if (report.get("passed") is True and report.get("mode") == "wrist"
                and report.get("calibration") == calibration):
            return path.parent, report
    raise MotionRefused("缺少与当前手眼标定一致的原始记录")


def _held_out(robot, cal, mount, offset, correction):
    """Locate the tips in held-out frames using the board pose, not FK for that frame."""
    folder, report = _report(cal)
    ids = [entry["id"] for entry in cal["pose_errors"] if entry["validation"] is True]
    if len(set(ids)) != len(ids) or len(ids) != cal["validation_poses"] or len(ids) < 3:
        raise MotionRefused("当前标定缺少独立留出的多姿态图像")
    offsets, measured, poses = [], [], []
    for name in ids:
        if name not in report["sample_ids"] or not re.fullmatch(r"sample-\d+", name):
            raise MotionRefused("标定留出样本编号不一致")
        source = folder / name
        sample = _file_json(source / "sample.json")
        meta = _file_json(source / "camera_metadata.json")
        if (sample.get("excluded") or sample.get("error") or sample["id"] != name
                or sample["kinematics_sha256"] != robot.native.signature
                or sample["square_mm"] != cal["square_mm"] or sample["inner_corners"] != cal["inner_corners"]
                or sample["resolution"] != cal["resolution"]
                or sample["serial"] != meta["serial"] or meta["serial"] != cal["serial"]
                or sample["geometry_sha256"] != meta["geometry_sha256"]
                or meta["geometry_sha256"] != cal["geometry_sha256"]
                or meta.get("rgb_depth_registered") is not True
                or meta["robot_feedback"] != sample["feedback"] or sample["intrinsics"] != meta["intrinsics"]):
            raise MotionRefused("留出图像与当前相机、标定或同步反馈不匹配")
        with Image.open(source / "rgb.jpg") as image:
            rgb = np.asarray(image.convert("RGB"))
        depth = np.load(source / "depth_m.npy", allow_pickle=False)
        try:
            tip = jaw_centre(rgb, depth, meta["intrinsics"], mount, offset, robot, sample["feedback"])
        except MotionRefused as exc:
            raise MotionRefused(f"标定留出帧 {name} 无法核验，{exc}") from exc
        # Camera coordinates of the measured physical centre. Transform it via
        # the observed board rather than via the controller's own pose.
        camera = mount[:3,:3].T @ (tip - mount[:3,3] * 1000)
        base_camera = np.asarray(cal["T_base_board_reference"]) @ np.linalg.inv(sample["T_camera_board"])
        reference = base_camera[:3,:3] @ camera + base_camera[:3,3] * 1000
        pose = robot.native.pose(sample)
        expected = pose[:3,3] * 1000
        if not np.linalg.norm(expected - sample["tcp_mm"]) <= .5:
            raise MotionRefused("留出帧的原始反馈与记录位姿不匹配")
        poses.append(expected)
        offsets.append(tip)
        measured.append(reference - expected - pose[:3,:3] @ correction)
    distinct = []
    for xyz in poses:
        if all(np.linalg.norm(xyz-other) > 2*tolerance(robot.config) for other in distinct):
            distinct.append(xyz)
    if len(distinct) < 3:
        raise MotionRefused("留出图像的独立位置不足")
    return offsets, measured


def _inspect(config, correction):
    robot = Console(config, allow_motion=False)
    try:
        initial = _stationary(robot)
        cameras = Cameras(robot, config)
        offset = jaw_geometry(robot)
        live, stamps = [], set()
        for _ in range(3):
            frame = cameras.capture("head", refresh=True, not_before=time.monotonic())
            cal, _ = cameras.calibration(frame=frame)
            if (cal.get("mount_link") != "firmware_tcp" or cal["mount"] != "wrist"
                    or cal["kinematics_sha256"] != robot.native.signature
                    or frame.stamp in stamps or cal != _file_json(Path(config["calibration"]))):
                raise MotionRefused("相机、标定或帧时间不一致")
            stamps.add(frame.stamp)
            mount = np.asarray(cal["T_mount_camera"], float)
            _unchanged(initial, _stationary(robot))
            live.append(jaw_centre(frame.rgb, frame.depth, frame.metadata["intrinsics"],
                                   mount, offset, robot, frame.metadata["robot_feedback"]))
        history, board = _held_out(robot, cal, mount, offset, correction)
        _unchanged(initial, _stationary(robot))
        centre = np.median(live, axis=0)
        worst = max(float(np.linalg.norm(value)) for value in [v - correction for v in live + history] + board)
        spread = max(float(np.linalg.norm(value-centre)) for value in live)
        drift = float(np.linalg.norm(centre - np.median(history, axis=0)))
        limit = tolerance(config)
        if not np.isfinite([*centre, *np.ravel(board), worst, spread, drift]).all():
            raise MotionRefused("夹持中心测量数据无效")
        ok = worst <= limit and spread <= min(1.5, limit/2) and drift <= limit
        details = (f"现场 {len(live)} 帧 · 留出 {len(board)} 姿态 · 最大偏差 {worst:.2f} mm"
                   f" / 允许 {limit:g} mm · 帧间波动 {spread:.1f} mm · 历史差 {drift:.1f} mm")
        return {"tcp_verified": ok, "phase": "passed" if ok else "mismatch", "details": details,
                "notice": "自动核验通过，可启动真机任务" if ok else "夹持中心偏差或波动超标，需排查夹具安装与手眼标定",
                "offset_mm": correction.tolist(), "live_offset_mm": centre.round(2).tolist(), "max_error_mm": round(worst, 3),
                "live_mm": np.round(live, 3).tolist(), "board_residuals_mm": np.round(board, 3).tolist(),
                "history_mm": np.round(history, 3).tolist(), "limit_mm": limit}
    finally:
        robot.close()


class AutoCheck:
    """One read-only worker per gateway. Only an in-process result can authorize Lento."""
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.signature = None
        self.result = {}
        self.at = 0.
        self.collector = pivot.Collector()

    def operate(self, config, action, data):
        def read_pose():
            robot = Console(config, allow_motion=False)
            try:
                state = _stationary(robot)
                check_calibration_stillness(state, seconds=1.)
                pose = robot.native.pose(state)
                return {"at":time.time(), "revision":float(state["revision"]),
                        "rotation":pose[:3,:3].tolist(), "tcp_mm":state["tcp"],
                        "jaw_deg":float(state["angles"][5]), "feedback":state["feedback"]}
            finally:
                robot.close()

        with self.lock:
            result = self.collector.command(action, data, fingerprint(config), tolerance(config), read_pose)
            self.result = {}
            self.signature = None
            return result

    def snapshot(self):
        with self.lock:
            return pivot.current(), dict(self.result)


    def status(self, config, *, idle=False, starting=False):
        try:
            sig = fingerprint(config)
        except (OSError, KeyError, TypeError, ValueError, MotionRefused):
            return {"tcp_verified": False, "notice": "缺少当前标定或夹指模型，等待文件恢复", "phase": "waiting"}
        with self.lock:
            try:
                record = pivot.current()
                profile_id = pivot.revision(record)
                key = (sig, profile_id)
                if self.signature != key:
                    self.signature = key
                    self.result = {}
                if record and record.get("signature") != sig:
                    raise MotionRefused("标定或工具几何已变更，请重新进行 TCP 四点标定")
                if record and record.get("phase") not in ("verifying", "active"):
                    raise MotionRefused(record.get("error") or "TCP 四点采集未完成，自动执行暂停")
                correction = np.asarray(record["fit"]["offset_mm"] if record else [0., 0., 0.], float)
                if correction.shape != (3,) or not np.isfinite(correction).all() or np.linalg.norm(correction) > 40:
                    raise MotionRefused("工具点配置无效")
            except (OSError, KeyError, TypeError, ValueError, MotionRefused) as exc:
                self.result = {}
                return {"tcp_verified":False, "phase":"waiting",
                        "notice":str(exc) if isinstance(exc, MotionRefused) else "四点配置不可用"}
            age = time.monotonic() - self.at
            approved = self.result.get("tcp_verified") is True
            due = not self.result or age >= (120 if approved else 12)
            if idle and due and not self.running:
                self.running = True
                if approved:
                    self.result = {}
                threading.Thread(target=self._run, args=(config, key, record, correction), daemon=True,
                                 name="lento-tcp-measure").start()
            if self.running and not self.result:
                return {"tcp_verified": False, "phase": "measuring", "notice": "正在自动测量两侧夹指并核对留出姿态"}
            if starting and approved and due:
                return {"tcp_verified": False, "phase": "waiting", "notice": "等待最新一次自动核验"}
            result = dict(self.result or {"tcp_verified": False, "phase": "waiting",
                                          "notice": "等待设备空闲后自动采集"})
            if not result["tcp_verified"] and self.result:
                result["retry_s"] = max(0, math.ceil(12-age))
            return result

    def _run(self, config, key, record, correction):
        sig, profile_id = key
        result = {"tcp_verified": False, "phase": "waiting", "notice": "测量中断，等待重新采集"}
        try:
            if record:
                fit = pivot.solve(record["samples"], tolerance(config))
                if not np.allclose(fit["offset_mm"], correction, atol=1.e-6):
                    raise MotionRefused("工具配置与原始四点不匹配")
            result = _inspect(config, correction)
            result["profile_id"] = profile_id
            result["handeye_sha256"] = hashlib.sha256(Path(config["calibration"]).read_bytes()).hexdigest()
            if fingerprint(config) != sig:
                raise MotionRefused("采集过程中标定变化，等待重新核验")
            with self.lock:
                if self.signature != key or pivot.revision(pivot.current()) != profile_id:
                    raise MotionRefused("采集会话变化，等待重新核验")
                if result["tcp_verified"] and record.get("phase") == "verifying":
                    pivot.activate(record, result)
                _save(sig, result)
        except MotionRefused as exc:
            result = {"tcp_verified": False, "phase": "waiting", "notice": str(exc)[:160]}
        except httpx.HTTPError:
            result = {"tcp_verified": False, "phase": "waiting", "notice": "等待 D405 和控制器恢复连接"}
        except Exception:
            logging.exception("Lento TCP measurement unavailable")
            result = {"tcp_verified": False, "phase": "waiting", "notice": "相机或标定记录不可用，等待重新采集"}
        finally:
            with self.lock:
                self.running = False
                if key == self.signature:
                    self.result = result
                    self.at = time.monotonic()


_AUTO = AutoCheck()


def reset_pivot_dwell():
    with _AUTO.lock:
        _AUTO.collector.reset()


def begin_auto_pivot(config, data):
    """Reserve a dedicated session. Never mix operator samples and automatic measurements."""
    with _AUTO.lock:
        last = pivot.current()
        if pivot.PENDING.exists():
            if (last.get("id") != data.get("id") or last.get("phase") != "collecting"
                    or last.get("samples") or last.get("signature") != fingerprint(config)):
                raise MotionRefused("请先结束已有的四点会话，自动标定不会覆盖已采样本")
            record = last
        else:
            if (data.get("id") or "") != last.get("id", ""):
                raise MotionRefused("标定会话已变化，请刷新")
            _AUTO.collector.command("tcp-start", {}, fingerprint(config), tolerance(config), None)
            record = pivot.current()
        _AUTO.collector.reset()
        _AUTO.signature, _AUTO.result = None, {}
        record.update(phase="automatic", method="d405_aruco23", click=data["click"],
                      message="准备读取外部相机和腕部 D405")
        pivot.write(pivot.PENDING, record)
        pivot.archive(record)
        return record


def save_auto_pivot(record):
    with _AUTO.lock:
        old = pivot.current()
        if old.get("id") != record["id"] or old.get("phase") != "automatic":
            raise MotionRefused("当前自动标定会话已变更")
        pivot.archive(record)
        pivot.write(pivot.PENDING, record)
        _AUTO.signature, _AUTO.result = None, {}


readiness = _AUTO.status
operate_pivot = _AUTO.operate
pivot_snapshot = _AUTO.snapshot
