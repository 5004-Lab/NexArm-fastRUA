"""Use the existing controller's ownership, voltage, IK and collision checks."""
from __future__ import annotations

import threading
import time
import uuid
from urllib.parse import urlsplit

import httpx
import numpy as np


class MotionRefused(RuntimeError):
    pass


def vector(value, length=3):
    if isinstance(value, (str, bytes)):
        raise ValueError("Expected a finite numeric vector")
    arr = np.asarray(value, dtype=float)
    if arr.shape != (length,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected {length} finite numeric values")
    return arr


class Console:
    def __init__(self, config, *, allow_motion=False, client=None):
        self.config = config
        self.url = config["console_url"].rstrip("/")
        parts = urlsplit(self.url)
        if parts.scheme != "http" or parts.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Use the local console or an SSH tunnel to its loopback listener")
        self.operator = str(uuid.uuid4())
        self.http = client or httpx.Client(base_url=self.url, timeout=30, trust_env=False)
        self.allow_motion = allow_motion
        self.owned = False
        self.key = None
        self._stop = threading.Event()
        self._heartbeat_error = None
        self._thread = None
        self.motion_calls = 0

    def get(self, path):
        r = self.http.get(path, headers={"X-Operator": self.operator})
        r.raise_for_status()
        return r

    def state(self):
        return self.get("/api/state").json()

    def post(self, action, data=None):
        if self.key is None:
            self.key = self.get("/api/session").json()["key"]
        r = self.http.post("/api/" + action, json=data or {}, headers={
            "Origin": self.url, "X-Control-Key": self.key, "X-Operator": self.operator})
        if r.is_error:
            try:
                reason = r.json().get("error", r.text)
            except ValueError:
                reason = r.text[:200]
            raise MotionRefused(f"Console refused {action}: {reason}")
        return r.json()

    def gates(self, state=None):
        s = state if state is not None else self.state()
        failures = []
        for key in ("connected", "power_ok"):
            if not s.get(key):
                failures.append(f"{key}=false (voltage={s.get('voltage')})")
        if s.get("hz", 0) <= 0:
            failures.append("No current joint feedback")
        if s.get("operator_busy") or s.get("read_only"):
            failures.append("Console busy or read-only")
        if not self.config.get("tcp_verified"):
            failures.append("NexArm fingertip TCP has not been physically verified")
        bounds = self.config.get("workspace_m")
        if not isinstance(bounds, list) or np.shape(bounds) != (2, 3):
            failures.append("Measured workspace_m [[min xyz], [max xyz]] is required")
        elif not np.isfinite(bounds).all() or np.any(np.asarray(bounds)[0] >= np.asarray(bounds)[1]):
            failures.append("Invalid workspace bounds")
        floor = self.config.get("table_z_m")
        if floor is None or not isinstance(floor, (int, float)) or not np.isfinite(floor):
            failures.append("Measured table_z_m is required")
        step = self.config.get("max_step_m", .04)
        if not isinstance(step, (int, float)) or not np.isfinite(step) or not 0 < step <= .05:
            failures.append("max_step_m must be positive and at most 0.05 m")
        if self._heartbeat_error:
            failures.append(f"Control heartbeat failed: {self._heartbeat_error}")
        return failures

    def target(self, xyz):
        xyz = vector(xyz)
        bounds = self.config.get("workspace_m")
        if bounds is not None:
            lo, hi = np.asarray(bounds, float)
            if np.any(xyz < lo) or np.any(xyz > hi):
                raise MotionRefused("Target lies outside the measured workspace")
        floor = self.config.get("table_z_m")
        if floor is not None and xyz[2] < float(floor) + self.config.get("minimum_tcp_clearance_m", .01):
            raise MotionRefused("TCP target is below the configured table clearance")
        return xyz

    def preview(self, xyz):
        target = self.target(xyz)
        # Upstream planner uses mm; the agent and all calibration files use metres.
        return self.post("preview-target", {"xyz": (1000 * target).tolist()})

    def arm(self):
        if not self.allow_motion:
            raise MotionRefused("Read-only episode: motion is disabled")
        failures = self.gates()
        if failures:
            raise MotionRefused("; ".join(failures))
        if self.owned:
            if not self.state().get("armed"):
                self.owned = False
                raise MotionRefused("Control ownership was lost; restart the episode after inspection")
            return
        self.post("arm")
        self.owned = True
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()

    def _heartbeat(self):
        while not self._stop.wait(.3):
            try:
                self.post("heartbeat")
            except Exception as exc:
                self._heartbeat_error = str(exc)
                # Losing the lease also stops the existing controller; request a stop immediately.
                try:
                    self.post("stop")
                except Exception:
                    pass
                return

    def _budget(self):
        if self.motion_calls >= int(self.config.get("max_motion_calls", 30)):
            raise MotionRefused("Episode motion budget exhausted")
        self.motion_calls += 1

    def wait_motion(self, timeout=40):
        deadline = time.monotonic() + timeout
        try:
            # The controller has a pending-command stage before moving becomes true.
            time.sleep(.25)
            while time.monotonic() < deadline:
                s = self.state()
                if not s.get("connected") or not s.get("power_ok") or not s.get("armed") or self._heartbeat_error:
                    raise MotionRefused("Motion interrupted: power, ownership or feedback lost")
                if not s.get("moving") and not s.get("settling") and not s.get("task"):
                    if not str(s.get("result", "")).startswith(("坐标运动完成", "关节运动完成")):
                        raise MotionRefused(f"Controller result: {s['result']}")
                    return s
                time.sleep(.1)
            raise TimeoutError("Robot motion timed out")
        except BaseException:
            self.stop()
            raise

    def move(self, xyz):
        failures = self.gates()
        if failures:
            raise MotionRefused("; ".join(failures))
        target = self.target(xyz)
        current = vector(self.state()["tcp"]) / 1000
        if np.linalg.norm(target - current) > float(self.config.get("max_step_m", .04)):
            raise MotionRefused("Move exceeds max_step_m; use short observed steps")
        self.preview(target)
        self.arm()
        self._budget()
        self.post("move-target", {"xyz": (target * 1000).tolist()})
        result = self.wait_motion()
        measured = vector(result["tcp"]) / 1000
        if np.linalg.norm(measured - target) > .003:
            self.stop()
            raise MotionRefused("Measured TCP missed the target by more than 3 mm")
        return {"reached": True, "xyz_m": measured.tolist(), "motion_executed": True}

    def gripper(self, opening):
        if isinstance(opening, str):
            if opening not in ("open", "close"):
                raise ValueError("Gripper expects open, close, or 0..1")
            opening = 1.0 if opening == "open" else 0.0
        value = float(opening)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Gripper opening must be within 0..1")
        self.arm()
        self._budget()
        closed, opened = self.config["gripper_closed_deg"], self.config["gripper_open_deg"]
        target = closed + value * (opened - closed)
        self.post("move-joints", {"angles": [None] * 5 + [target]})
        s = self.wait_motion()
        actual = float(s["angles"][5])
        if abs(actual - target) > 2:
            raise MotionRefused("Gripper stopped before target; inspect obstruction/contact")
        return {"opening": (actual - closed) / (opened - closed), "holding": None,
                "warning": "No force/contact sensor; visually verify grasp"}

    def stop(self):
        if self.owned:
            try:
                self.post("stop")
            finally:
                self.owned = False

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        try:
            self.stop()
        finally:
            self.http.close()
