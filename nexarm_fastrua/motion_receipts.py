"""Persist observed motion outcomes outside the serial controller."""
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
from uuid import uuid4

import numpy as np

from . import ROOT
from .kinematic_pose import load_model


MOTION_ACTIONS = frozenset(("move-target", "move-joints", "park", "jog", "run", "board-run"))
DEFAULT_DATABASE = ROOT / ".runs/motion-receipts.sqlite3"
ENCODERS = re.compile(r"实测编码器 (\[-?\d[\d, -]*\])，目标 (\[-?\d[\d, -]*\])")


class Geometry:
    def __init__(self, source):
        self.model, _ = load_model(str(Path(source).resolve()))

    def joints(self, state):
        return state.get("fastrua_calibrated_model", {}).get("joints", self.model.JOINTS)

    def degrees(self, state, positions):
        return [round(math.degrees((pulse - joint["zero"]) * joint["sign"] / joint["ticks"]), 2)
                for pulse, joint in zip(positions, self.joints(state))]

    def pose(self, state, *, positions=None, degrees=None):
        if positions is not None:
            radians = [(pulse - joint["zero"]) * joint["sign"] / joint["ticks"]
                       for pulse, joint in zip(positions, self.joints(state))]
        else:
            radians = np.radians(degrees)
        # Use the controller's URDF, including the installed gripper frame and TCP offset.
        links = self.model.transforms(self.model.ZERO + np.asarray(radians) / self.model.SCALE)
        basis = links["gripper_link"][1]
        horizontal = math.hypot(basis[0, 0], basis[1, 0])
        pitch = math.atan2(-basis[2, 0], horizontal)
        if horizontal > 1e-8:
            roll = math.atan2(basis[2, 1], basis[2, 2])
            yaw = math.atan2(basis[1, 0], basis[0, 0])
        else:
            roll = 0.0
            yaw = math.atan2(-basis[0, 1], basis[1, 1])
        return {"xyz_mm": [round(float(v), 1) for v in self.model.tool_position(links)],
                "rpy_deg": [round(math.degrees(v), 1) for v in (roll, pitch, yaw)]}

    def live_pose(self, state):
        pose = {"frame": "base_link", "tool_frame": "gripper_link",
                "offset_mm": self.model.TOOL.tolist()}
        if state.get("connected") and state.get("feedback"):
            pose.update(self.pose(state, positions=[joint[0] for joint in state["feedback"]]))
        return pose


class Receipts:
    def __init__(self, geometry, database=DEFAULT_DATABASE):
        self.geometry = geometry
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS receipt (id TEXT PRIMARY KEY, submitted REAL, status TEXT, payload TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS receipt_recent ON receipt(submitted DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS receipt_status ON receipt(status,submitted)")

    def connect(self):
        return sqlite3.connect(self.database, timeout=0.25)

    def submitted(self, action, payload, answer, started, accepted, source):
        request = {key: payload[key] for key in ("xyz", "angles", "device", "angle", "group", "loops") if key in payload}
        if action == "jog" and accepted:
            request["angles"] = [request["angle"] if i == request["device"] else None for i in range(1, 7)]
        goal = answer.get("positions")
        if action == "run" and accepted:
            goal = [servo["pos"] for servo in payload["frames"][-1]["servos"]]
        record = {"id": uuid4().hex, "submitted_at": started, "accepted_at": time.time(),
                  "action": action, "source": source, "request": request,
                  "target_positions": goal, "status": "pending" if accepted else "refused"}
        if not accepted:
            record.update(finished_at=time.time(), reason=answer.get("error", "控制器拒绝请求"))
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO receipt VALUES(?,?,?,?)",
                       (record["id"], started, record["status"], json.dumps(record, ensure_ascii=False)))
        return record

    def recent(self):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT payload FROM receipt ORDER BY submitted DESC LIMIT 40").fetchall()
        return [json.loads(row[0]) for row in rows]

    def pending(self):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT payload FROM receipt WHERE status='pending' ORDER BY submitted").fetchall()
        return [json.loads(row[0]) for row in rows]

    def finish(self, record, state, *, reason=None, status=None):
        if status is None:
            status, reason = outcome(record, state)
        if status is None:
            return
        geometry = self.geometry
        result = state.get("result") or ""
        match = ENCODERS.search(result) if status == "settled" and record["action"] not in ("run", "board-run") else None
        positions, goal = (map(json.loads, match.groups()) if match else (None, record["target_positions"]))
        actual = (geometry.pose(state, positions=positions)["xyz_mm"] if positions else
                  state.get("console_model_tcp_mm", state.get("tcp")) if state.get("connected") else None)
        actual_angles = geometry.degrees(state, positions) if positions else state.get("angles") if state.get("connected") else None
        request = record["request"]
        target = request.get("xyz")
        target_angles = geometry.degrees(state, goal) if goal else request.get("angles")
        if target is None and goal:
            target = geometry.pose(state, positions=goal)["xyz_mm"]
        if target_angles and actual_angles:
            axis_residual = [round(real - wanted, 2) if wanted is not None else None
                             for real, wanted in zip(actual_angles, target_angles)]
        else:
            axis_residual = None
        record = {**record, "status": status, "reason": reason, "finished_at": time.time(),
                  "actual_mm": actual, "target_mm": target, "actual_deg": actual_angles, "target_deg": target_angles,
                  "residual_deg": axis_residual,
                  "residual_mm": round(math.dist(actual, target), 2) if actual and target else None}
        with closing(self.connect()) as db, db:
            db.execute("UPDATE receipt SET status=?,payload=? WHERE id=? AND status='pending'",
                       (status, json.dumps(record, ensure_ascii=False), record["id"]))

    def serve(self, upstream_port):
        def watch():
            while True:
                record = None
                try:
                    pending = self.pending()
                    if pending:
                        # The controller accepts only one move at a time; an older
                        # unobserved result must not be assigned to a later motion.
                        for item in pending[:-1]:
                            self.finish(item, {}, status="unknown", reason="后续运动已提交，本次终点反馈未捕获")
                        record = pending[-1]
                        with closing(HTTPConnection("127.0.0.1", upstream_port, timeout=0.5)) as link:
                            link.request("GET", "/api/state")
                            response = link.getresponse()
                            if response.status == 200:
                                self.finish(record, json.load(response))
                except (OSError, HTTPException, ValueError, sqlite3.Error):
                    if record and time.time() - record["accepted_at"] > 10:
                        try:
                            self.finish(record, {}, status="unknown", reason="控制器状态不可读取")
                        except sqlite3.Error:
                            pass
                time.sleep(.15 if record else .40)

        threading.Thread(target=watch, daemon=True, name="motion-receipts").start()


def outcome(record, state):
    if state.get("moving") or state.get("settling") or state.get("task") or state.get("board") is not None:
        return None, None
    result = state.get("result") or ""
    age = time.time() - record["accepted_at"]
    if not state.get("connected"):
        return ("interrupted", result or "六轴反馈中断") if age > .5 else (None, None)
    if "未到位" in result:
        return "interrupted", result
    if ("已停稳" in result or result.endswith("运动完成") or result in ("电脑在线运行结束", "板载动作组已结束")):
        return "settled", result
    if any(word in result for word in ("已停止", "中断", "超时", "失效", "控制已锁定", "跟踪偏差")):
        return "interrupted", result
    return ("unknown", result or "控制器未返回结束原因") if age > 5 else (None, None)
