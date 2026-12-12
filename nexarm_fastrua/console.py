"""Use the existing controller's ownership, voltage, IK and collision checks."""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from urllib.parse import urlsplit

import httpx
import numpy as np

_STOPPED_RESULTS = ("坐标运动已停稳", "关节运动已停稳", "坐标运动完成", "关节运动完成", "J6 单轴运动已停稳")
GRIPPER_OPEN_PULSE = 1191
GRIPPER_CLOSE_PULSE = 2350
GRIPPER_SPEED = 210


def joint_motion_timeout(span, speed=165):
    """Wait beyond the installed controller's trajectory deadline."""
    return max(4.5, 3 + 2.8 * span / speed) + 2


class JawContact:
    """Detect a closing jaw that advanced and then stopped under command."""

    def __init__(self, initial, target, pulse_for_angle):
        self.initial, self.target, self.pulse_for_angle = initial, target, pulse_for_angle
        self.sample = None

    def __call__(self, state):
        if not state.get("moving") or not state.get("action_angles"):
            return False
        revision = state["revision"]
        pulse = state["feedback"][5][0]
        commanded = self.pulse_for_angle(5, state["action_angles"][5])
        if pulse - self.initial < 24 or min(self.target, commanded) - pulse < 12:
            self.sample = None
        elif self.sample is None or abs(pulse - self.sample[1]) > 2:
            self.sample = revision, pulse
        else:
            return revision - self.sample[0] >= .45
        return False


class MotionRefused(RuntimeError):
    pass


class TrajectoryIncomplete(MotionRefused):
    """The controller stopped a timed-out trajectory and still has feedback."""


class SettledShortfall(MotionRefused):
    """A checked joint move stopped short with valid encoder feedback."""

    def __init__(self, message, *, controller_result=None):
        super().__init__(message)
        self.controller_result = message if controller_result is None else controller_result


def motion_failure_matches(state, error):
    return state.get("result") == getattr(error, "controller_result", str(error))


def matching_motion_target(outcome, target, *, jaw_only=False):
    reported = outcome.get("target") or []
    if target is None or len(reported) != 6:
        return False
    if jaw_only:
        axes=outcome.get("active_axes")
        return reported[5] == target[5] and (axes==[6] or (axes==[] and outcome.get("actual")==reported))
    # Joint moves leave J6 alone. Its feedback can change between reading the
    # pose and submitting the first five joint commands.
    return 6 not in (outcome.get("active_axes") or []) and reported[:5] == list(target[:5])


def settled_receipt(state, target, *, jaw_only=False):
    """Associate a final stationary report with this command, never a prior stop."""
    outcome = state.get("fastrua_motion_outcome") or {}
    if not outcome.get("settled") or not matching_motion_target(outcome, target, jaw_only=jaw_only):
        return False
    if outcome.get("leg") != outcome.get("legs"):
        return False
    reason = state.get("result") or ""
    if outcome.get("status") == "not_reached":
        # Older bridges release ownership on a terminal encoder shortfall.
        # A collision rejection or an unfinished trajectory is not a receipt.
        return (reason.startswith(("关节运动停稳未到位（", "J6 单轴运动停稳未到位（"))
                or reason in ("关节运动超时（停稳未到位）", "J6 单轴运动超时（停稳未到位）"))
    return (state.get("armed") and outcome.get("status") in ("settled_pose", "arrived")
            and reason.startswith(_STOPPED_RESULTS))


def vector(value, length=3):
    if isinstance(value, (str, bytes)):
        raise ValueError("Expected a finite numeric vector")
    arr = np.asarray(value, dtype=float)
    if arr.shape != (length,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected {length} finite numeric values")
    return arr


class Console:
    def __init__(self, config, *, allow_motion=False, client=None, receipt_source=None):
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
        self.native=None
        self.vendor_model=None
        self.native_missing=False
        self.overlay_signature=None
        if config.get("kinematics_backend")=="firmware":
            if not config.get("native_geometry"):
                self.native_missing=True
            else:
                from .native_kinematics import NativeGeometry
                from .kinematic_pose import load_model
                self.native=NativeGeometry(config["native_geometry"])
                self.vendor_model,_=load_model(config["console_source"])
                if config.get("calibrated_console_overlay"):
                    from .console_overlay import apply_calibration
                    _,self.overlay_signature=apply_calibration(self.vendor_model,self.native,config.get("table_z_m"))
        self.receipts = None
        self.motion_receipt = None
        self.receipt_source = receipt_source or os.environ.get("NEXARM_MOTION_RECEIPTS")
        if self.receipt_source and self.vendor_model is not None:
            from .motion_receipts import Geometry, Receipts
            try:
                self.receipts = Receipts(Geometry(config["console_source"]))
            except (OSError, sqlite3.Error) as error:
                logging.warning("Motion receipts unavailable: %s", error)

    def get(self, path):
        r = self.http.get(path, headers={"X-Operator": self.operator})
        r.raise_for_status()
        return r

    def state(self):
        state=self.get("/api/state").json()
        if self.native is not None:
            state["console_model_tcp_mm"]=state.get("tcp")
            state["tcp"]=(self.native.pose(state)[:3,3]*1000).tolist()
            state["native_angles_deg"]=self.native.angles(state).tolist()
            state["kinematics_frame"]="nexarm_firmware_base"
        return state

    def post(self, action, data=None):
        if self.key is None:
            self.key = self.get("/api/session").json()["key"]
        started = time.time()
        r = self.http.post("/api/" + action, json=data or {}, headers={
            "Origin": self.url, "X-Control-Key": self.key, "X-Operator": self.operator})
        if self.receipts and action in ("move-target", "move-joints", "park", "jog"):
            try:
                answer = r.json()
                if isinstance(answer, dict):
                    self.motion_receipt = self.receipts.submitted(action, data or {}, answer, started,
                                                                 not r.is_error, self.receipt_source)
            except (OSError, sqlite3.Error, ValueError) as error:
                logging.warning("Could not save motion receipt: %s", error)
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
        if self.native_missing:
            failures.append("Verified firmware geometry profile is missing; bootstrap observation only")
        if self.overlay_signature is not None and s.get("fastrua_control_model_signature")!=self.overlay_signature:
            failures.append("The calibrated hardware controller is not the active serial owner")
        if self.native is not None and not self.native.observed_posture(s):
            failures.append("Current posture is outside the observed calibration joint envelope; collect the intended operating poses")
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
        if self.native_missing:
            raise MotionRefused("Firmware geometry is not verified; Cartesian previews are unavailable")
        if self.native is not None:
            return self.native.plan(self.state(),target,self.vendor_model,self.config)
        # Upstream planner uses mm; the agent and all calibration files use metres.
        return self.post("preview-target", {"xyz": (1000 * target).tolist()})

    def arm(self):
        if not self.allow_motion:
            raise MotionRefused("Read-only episode: motion is disabled")
        failures = self.gates()
        if failures:
            raise MotionRefused("; ".join(failures))
        self._claim_control()

    def _claim_control(self):
        """Start the lease once the caller has checked its motion prerequisites."""
        if self.owned:
            state = self.state()
            if not state.get("armed") or self._heartbeat_error:
                reason = state.get("result") or self._heartbeat_error or "control ownership was lost"
                raise MotionRefused(f"控制中断：{reason}")
            return
        self.post("arm")
        self.owned = True
        self._heartbeat_error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._heartbeat, args=(self._stop,), daemon=True)
        self._thread.start()

    def _heartbeat(self, stop):
        while not stop.wait(.3):
            try:
                self.post("heartbeat")
            except Exception as exc:
                if stop.is_set():
                    return
                self._heartbeat_error = str(exc)
                # Losing the lease also stops the existing controller; request a stop immediately.
                try:
                    state=self.state()
                    if state.get('armed'):
                        self.post("stop")
                except Exception:
                    pass
                return

    def wait_motion(self, timeout=40, *, target=None, contact=None, settle_to_pose=False, jaw_only=False):
        deadline = time.monotonic() + timeout
        s = {}
        try:
            # The calibrated bridge registers a tracked motion before the POST
            # returns. Only legacy commands need a pending-command grace period.
            if not (settle_to_pose and target is not None and self.overlay_signature):
                time.sleep(.25)
            while time.monotonic() < deadline:
                s = self.state()
                moving = s.get("moving") or s.get("settling") or s.get("task")
                if not moving and self.motion_receipt and self.motion_receipt["status"] == "pending":
                    try:
                        self.receipts.finish(self.motion_receipt, s)
                    except (OSError, sqlite3.Error, ValueError) as error:
                        logging.warning("Could not finalize motion receipt: %s", error)
                if (settle_to_pose and not moving and not self._heartbeat_error
                        and settled_receipt(s,target,jaw_only=jaw_only)):
                    if not s.get("armed"):
                        self._stop.set()
                        self.owned = False
                    self.check_joint_readiness(s)
                    return dict(s, fastrua_pose_validation_pending=True)
                if not s.get("armed"):
                    # The controller already stopped and released the lease.
                    self._stop.set()
                    self.owned = False
                    reason = s.get("result") or "机械臂控制权已中断"
                    if (reason.endswith("（轨迹未执行完毕）") and s.get("connected")
                            and s.get("power_ok") and not moving):
                        raise TrajectoryIncomplete(reason)
                    outcome=s.get("fastrua_motion_outcome") or {}
                    if ((reason.startswith(("关节运动停稳未到位（","J6 单轴运动停稳未到位（"))
                            or reason in ("关节运动超时（停稳未到位）","J6 单轴运动超时（停稳未到位）"))
                            and outcome.get("status")=="not_reached"
                            and outcome.get("settled") and s.get("connected") and s.get("power_ok") and not moving):
                        raise SettledShortfall(reason)
                    raise MotionRefused(reason)
                if not s.get("connected") or not s.get("power_ok"):
                    raise MotionRefused(s.get("result") or "机械臂反馈或供电中断")
                if self._heartbeat_error:
                    raise MotionRefused(f"控制心跳中断：{self._heartbeat_error}")
                if not moving:
                    if not str(s.get("result", "")).startswith(_STOPPED_RESULTS):
                        raise MotionRefused(f"Controller result: {s['result']}")
                    outcome = s.get("fastrua_motion_outcome") or {}
                    if settle_to_pose and s.get("fastrua_pose_settling"):
                        raise MotionRefused("停稳回执与本次运动指令不匹配")
                    if (s.get("fastrua_bridge_completion") == "encoder_arrival"
                            and not outcome.get("arrived")):
                        raise MotionRefused("控制器未确认关节到位")
                    return s
                if contact is not None and contact(s):
                    # The vendor stop holds measured encoder positions before
                    # releasing the lease. No extra squeeze after contact.
                    self.stop()
                    stopped = None
                    hold_deadline = time.monotonic() + 1
                    while time.monotonic() < hold_deadline:
                        candidate = self.state()
                        if not candidate.get("connected") or not candidate.get("power_ok") or candidate.get("operator_busy"):
                            break
                        if candidate["revision"] > s["revision"] and not candidate.get("moving") and not candidate.get("settling"):
                            stopped = candidate
                            break
                        time.sleep(.025)
                    if stopped is None:
                        raise MotionRefused("夹爪接触后未收到有效的保持反馈")
                    reason = "夹爪接触后保持实测开度，待视觉确认夹持"
                    if self.motion_receipt and self.motion_receipt["status"] == "pending":
                        try:
                            self.receipts.finish(self.motion_receipt, stopped, status="settled", reason=reason)
                        except (OSError, sqlite3.Error, ValueError) as error:
                            logging.warning("Could not save jaw contact receipt: %s", error)
                    return dict(stopped, jaw_contact=True, result=reason)
                # Poll more closely only around contact and the final receipt.
                # Stationarity is still timed from fresh controller samples.
                finishing = (s.get("fastrua_motion_outcome") or {}).get("status") == "settling"
                time.sleep(.025 if finishing or contact is not None else .08)
            if target is not None and s.get("feedback") is not None:
                measured = np.asarray(s["feedback"])[:, 0]
                axis = int(np.argmax(np.abs(target - measured)))
                raise TimeoutError(f"轨迹等待超时，J{axis+1} 实测 {measured[axis]} / 目标 {target[axis]} 编码器计数")
            raise TimeoutError("轨迹等待超时，未收到控制器的完成反馈")
        except BaseException:
            try:
                self.stop()
            except Exception:
                pass
            raise

    def check_joint_readiness(self, state):
        if not state["connected"] or not state["power_ok"] or state.get("hz", 0) <= 0:
            raise MotionRefused("机械臂反馈或供电未就绪")
        if (state["operator_busy"] or state["moving"] or state.get("settling")
                or state.get("read_only") or state.get("task") or state.get("board") is not None):
            raise MotionRefused("请等待机械臂的当前动作结束")
        if self.overlay_signature and state.get("fastrua_control_model_signature") != self.overlay_signature:
            raise MotionRefused("控制器与已校准的机械臂模型不一致")
        if self.owned and (not state.get("armed") or self._heartbeat_error):
            raise MotionRefused(state.get("result") or self._heartbeat_error or "控制权已中断")

    def check_joint_command(self, state, target):
        """Validate the commanded interpolation of all six joints from live feedback."""
        self.check_joint_readiness(state)
        if self.overlay_signature and state.get("fastrua_bridge_completion") not in ("encoder_stationary", "encoder_arrival"):
            raise MotionRefused("真机控制器尚未加载新版 NexArm 运动模块")
        target = np.asarray(target)
        if target.shape != (6,) or not np.issubdtype(target.dtype, np.integer) or np.any((target < 0) | (target > 4095)):
            raise ValueError("NexArm 需要六个 0–4095 的整数编码器目标")
        measured = np.asarray(state["feedback"])[:, 0]
        try:
            self.vendor_model.check_path(measured, target, self.vendor_model.joint_limits(measured))
        except ValueError as exc:
            raise MotionRefused(f"运动前路径规划未通过：{exc}") from exc
        return [self.vendor_model.angle(i, int(pulse)) for i, pulse in enumerate(target)]

    def park_plan(self, state):
        """Use the NexArm park planner and hold the measured jaw aperture."""
        self.check_joint_readiness(state)
        model = self.vendor_model
        if model is None:
            raise MotionRefused("复位需要已加载的 NexArm 关节模型")
        positions = np.asarray(state["feedback"])[:,0]
        goal = np.asarray(model.SETUP["park_positions"], int).copy()
        goal[5] = positions[5]
        if np.array_equal(goal, positions):
            return {"positions": goal.tolist(), "phases": [], "path": [model.tcp(positions)]}
        try:
            nominal = model.plan_park(positions.tolist(), model.joint_limits(positions))
            phases = [(phase["name"], [*phase["positions"][:5], int(positions[5])]) for phase in nominal["phases"]]
            return model.stage_path(positions.tolist(), phases, model.joint_limits(positions))
        except ValueError as exc:
            raise MotionRefused(f"复位前无法规划路径：{exc}") from exc

    def park(self, plan=None, *, progress=None, tolerance_for=None, settle_to_pose=False, validate_segment=None):
        state = self.state()
        if plan is None:
            plan = self.park_plan(state)
        goal = np.asarray(plan["positions"])
        tolerance = None if settle_to_pose else 5
        for index, phase in enumerate(plan["phases"], 1):
            target = np.asarray(phase["positions"], int).copy()
            state = self.state()
            positions = np.asarray(state["feedback"])[:,0]
            target[5] = positions[5]
            if np.array_equal(target, positions):
                continue
            angles = self.check_joint_command(state, target)
            if validate_segment is not None:
                validate_segment(state, target)
            self._claim_control()
            if progress is not None:
                progress(index, len(plan["phases"]), phase["name"])
            if settle_to_pose:
                completion = {"completion_mode": "settled_pose"}
            else:
                tolerance = tolerance_for(state, target) if tolerance_for is not None else 5
                completion = {"completion_tolerance_ticks": tolerance}
            self.post("move-joints", {"angles": [*angles[:5], None], **completion})
            state = self.wait_motion(timeout=joint_motion_timeout(np.max(np.abs(target - positions))),
                                     target=target, settle_to_pose=settle_to_pose)
        actual = np.asarray(state["feedback"])[:, 0]
        final_error = int(np.max(np.abs(goal[:5] - actual[:5])))
        return dict(state, park_residual_ticks=final_error, park_tolerance_ticks=tolerance)

    def move_jaw(self, state, goal, *, closing=False, accept_settled=False, fine_close=False):
        target = np.asarray(state["feedback"], int)[:, 0].copy()
        initial = int(target[5])
        if initial == goal:
            return state
        target[5] = goal
        angles = self.check_joint_command(state, target)
        self._claim_control()
        contact = JawContact(initial, goal, self.vendor_model.position_for_angle) if closing else None
        # Only a single-axis command carries a speed on this controller.
        # J1–J5 remain at the controller's live pose. The bridge bounds J6
        # speed and checks the path again at every interpolation step.
        speed = 140 if closing and fine_close else GRIPPER_SPEED
        self.post("jog", {"device": 6, "angle": angles[5], "speed": speed})
        timeout = joint_motion_timeout(abs(goal-initial), speed)
        try:
            stopped=self.wait_motion(timeout=timeout,target=target,contact=contact,
                                     settle_to_pose=accept_settled,jaw_only=True)
            if not closing and stopped.get("fastrua_pose_validation_pending"):
                return dict(stopped,jaw_open_attempt_settled=True)
            return stopped
        except SettledShortfall as exc:
            stopped=self.state()
            outcome=stopped.get("fastrua_motion_outcome") or {}
            if (not accept_settled or not motion_failure_matches(stopped, exc)
                    or outcome.get("settled") is False or self._heartbeat_error
                    or not matching_motion_target(outcome, target, jaw_only=True)):
                raise
            self.check_joint_readiness(stopped)
            return dict(stopped,fastrua_pose_validation_pending=True,jaw_open_attempt_settled=not closing)

    def move(self, xyz):
        failures = self.gates()
        if failures:
            raise MotionRefused("; ".join(failures))
        target = self.target(xyz)
        current = vector(self.state()["tcp"]) / 1000
        if np.linalg.norm(target - current) > float(self.config.get("max_step_m", .04)):
            raise MotionRefused("Move exceeds max_step_m; use short observed steps")
        plan=self.preview(target)
        if self.native is not None:
            angles = self.check_joint_command(self.state(), plan["positions"])
            action, payload = "move-joints", {"angles":[*angles[:5],None],"completion_mode":"settled_pose"}
        else:
            action, payload = "move-target", {"xyz": (target * 1000).tolist()}
        self.arm()
        self.motion_calls += 1
        self.post(action, payload)
        if self.native is not None:
            result = self.wait_motion(target=plan["positions"], settle_to_pose=True)
        else:
            result = self.wait_motion()
        measured = vector(result["tcp"]) / 1000
        self.target(measured)
        return {"settled": True, "xyz_m": measured.tolist(), "goal_xyz":target.tolist(),
                "error_mm":float(np.linalg.norm(measured-target)*1000), "motion_executed": True}

    def gripper(self, opening):
        if isinstance(opening, str):
            if opening not in ("open", "close"):
                raise ValueError("Gripper expects open, close, or 0..1")
            opening = 1.0 if opening == "open" else 0.0
        value = float(opening)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Gripper opening must be within 0..1")
        closed, opened = self.config["gripper_closed_deg"], self.config["gripper_open_deg"]
        target = closed + value * (opened - closed)
        if self.vendor_model is not None:
            pulse = self.vendor_model.position_for_angle(5, target)
        self.arm()
        self.motion_calls += 1
        if self.vendor_model is not None:
            state = self.state()
            s = self.move_jaw(state, pulse, closing=pulse>state["feedback"][5][0], accept_settled=True)
        else:
            self.post("move-joints", {"angles": [None] * 5 + [target]})
            s = self.wait_motion()
        actual = float(s["angles"][5])
        return {"opening": (actual - closed) / (opened - closed), "holding": None,
                "warning": "No force/contact sensor; visually verify grasp"}

    def stop(self):
        self._release_control("stop")

    def _release_control(self, action):
        self._stop.set()
        if self.owned:
            try:
                self.post(action)
            finally:
                self.owned = False

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        try:
            self._release_control("disarm")
        finally:
            self.http.close()
