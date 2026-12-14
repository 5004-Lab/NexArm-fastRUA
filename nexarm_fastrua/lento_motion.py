"""Robot-side, operator-reviewed NexArm joint steps. No model text or Python execution."""
from __future__ import annotations

import logging
import math
import secrets
import threading
import time

import numpy as np

from .cli import load_config
from .console import (Console, GRIPPER_CLOSE_PULSE, GRIPPER_OPEN_PULSE,
                      MotionRefused, matching_motion_target)
from .lento_tcp import readiness
from .native_kinematics import forward

WATCHDOG = 3.0
JAW_SAME_POSE_DEG = 1.0


def vector(value):
    if (not isinstance(value, list) or len(value) != 3 or
            not all(type(x) in (float, int) and math.isfinite(x) and abs(x) <= 1.5 for x in value)):
        raise ValueError("三维坐标无效")
    return np.asarray(value, float)


def pulses(state):
    return np.asarray(state["feedback"], dtype=int)[:, 0]


def check(robot, state):
    status = readiness(robot.config)
    if status["tcp_verified"] is not True:
        raise MotionRefused(status["notice"])
    if getattr(robot, "profile_id", None) != status.get("profile_id"):
        raise MotionRefused("工具点标定已变化，请重新采集")
    robot.tool_offset = np.asarray(status["offset_mm"], float) / 1000
    robot.check_joint_readiness(state)
    if (not robot.native or not robot.overlay_signature or
            state.get("fastrua_native_geometry_signature") != robot.native.signature or
            state.get("fastrua_control_model_signature") != robot.overlay_signature):
        raise MotionRefused("关节模型与现场标定不一致")
    if not robot.owned and state.get("armed"):
        raise MotionRefused("其他操作员已启用控制")
    if not robot.config.get("workspace_m") or robot.config.get("table_z_m") is None:
        raise MotionRefused("缺少实测工作空间或桌面高度")


def grasp_point(robot, state):
    pose = robot.native.pose(state)
    return pose[:3, 3] + pose[:3, :3] @ robot.tool_offset


def nominal_goal(robot, state, goal):
    """Fast-RUA holds pitch and roll. Solve the base yaw for the offset point."""
    pose = robot.native.pose(state)
    yaw = -math.radians(robot.native.angles(state)[0])
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy, dz = pose[:3, :3] @ robot.tool_offset
    radial, transverse = c*dx+s*dy, -s*dx+c*dy
    radius = math.hypot(*goal[:2])
    if radius <= abs(transverse):
        raise MotionRefused("校准后的夹持中心超出当前姿态可达范围")
    angle = math.atan2(goal[1], goal[0]) - math.asin(transverse/radius)
    length = math.sqrt(radius**2-transverse**2) - radial
    if length <= 0:
        raise MotionRefused("目标超出夹持中心可达范围")
    return robot.target([length*math.cos(angle), length*math.sin(angle), goal[2]-dz])


def checked_path(robot, hover, first, last):
    """Retain the native checks and also check the swept calibrated contact point."""
    path = hover.segment_positions(first, last)
    if np.min(path[:, 2]) < robot.config["table_z_m"]+.020:
        raise MotionRefused("当前路径的桌面净空不足")
    corrected = []
    for raw, joint in zip(path, np.linspace(first, last, len(path))):
        robot.target(raw)
        angles = (joint*robot.native.slope + robot.native.intercept)/10
        direction = forward(angles, robot.native.parameters)[:3, :3]
        tip = robot.target(raw + direction @ robot.tool_offset)
        if tip[2] < robot.config["table_z_m"]+.020:
            raise MotionRefused("校准后的夹持中心净空不足")
        corrected.append(tip)
    return path[-1], corrected[-1]


def plan_route(robot, state, action, observed):
    """Package Fast-RUA's native motion plan for the Lento review ticket."""
    check(robot, state)
    start = pulses(state)
    origin = robot.target(grasp_point(robot, state))
    if np.linalg.norm(vector(observed)-origin) > .004:
        raise MotionRefused("观测后机械臂位姿已变化，请重新推理")
    name, arg = action.get("name"), action.get("arg")
    if action.get("require_open"):
        opened = robot.vendor_model.angle(5, GRIPPER_OPEN_PULSE)
        if not abs(state["angles"][5]-opened) <= JAW_SAME_POSE_DEG:
            raise MotionRefused("抓取前夹爪未张开，取消接近和下探，请核对夹持状态")
    if name == "set_gripper" and arg in ("open", "close"):
        goal = start.copy()
        goal[5] = GRIPPER_OPEN_PULSE if arg == "open" else GRIPPER_CLOSE_PULSE
        angles = robot.check_joint_command(state, goal)
        return [(goal, None)], {"jaw":arg, "tcp_m":origin.tolist(), "jaw_target_deg":float(angles[5])}
    if name not in ("move_pose", "move_delta"):
        raise MotionRefused("只支持位置和夹爪指令")
    xyz = vector(arg)
    dest = robot.target(xyz if name == "move_pose" else origin+xyz)
    distance = float(np.linalg.norm(dest-origin))
    if (name == "move_delta" and distance > .15001) or distance < .001:
        raise MotionRefused("位移超过限制或不足 1 毫米")
    from scripts.run_real_hover import Hover
    limit = min(float(robot.config["max_step_m"]), .04)
    if not 0 < limit <= .04:
        raise MotionRefused("现场步长配置无效")
    planner = Hover(robot, None, dest, [], None, False)
    route, waypoints = [], []
    # The site step size and the approved envelope still apply to Lento.
    # Fast-RUA chooses the IK solution and all intermediate joint paths.
    try:
        current = robot.target(np.asarray(state["tcp"])/1000)
        for end in np.linspace(origin, dest, math.ceil(distance/limit)+1)[1:]:
            route_part = planner.plan_motion(state, current, nominal_goal(robot, state, end), None)
            for i, (point, target) in enumerate(route_part):
                raw_end, tip_end = checked_path(robot, planner, start, target)
                tip = end if i == len(route_part)-1 else tip_end
                if (planner.check_joint_segment(start, target, current, point) > .004
                        or np.linalg.norm(tip_end-tip) > .003
                        or np.linalg.norm(raw_end-point) > .003):
                    raise MotionRefused("路径偏离目标或桌面净空不足")
                angles = robot.check_joint_command(state, target)
                route.append((target, tip))
                waypoints.append({"xyz_m":tip.tolist(), "joints_deg":angles[:5]})
                native_angles = np.rint(target*robot.native.slope + robot.native.intercept).astype(int)
                state = {**state, "feedback":np.c_[target, native_angles].tolist()}
                start = target
                current = robot.native.pose(state)[:3, 3]
                state["tcp"] = (current*1000).tolist()
    except (ValueError, MotionRefused) as exc:
        raise MotionRefused("当前姿态没有通过限位、碰撞和桌面净空检查的短步路径") from exc
    return route, {"tcp_m":origin.tolist(), "goal_m":dest.tolist(),
                   "joints_deg":waypoints[-1]["joints_deg"], "waypoints":waypoints}


def pose_snapshot(robot, state):
    return robot.native.pose(state).copy(), float(state["angles"][5])


def same_pose(robot, state, initial):
    previous, jaw = initial
    current, opening = pose_snapshot(robot, state)
    rotation = current[:3, :3].T @ previous[:3, :3]
    return (np.linalg.norm(current[:3,3]-previous[:3,3]) <= .003 and
            (np.trace(rotation)-1)/2 >= math.cos(math.radians(1.)) and abs(opening-jaw) <= JAW_SAME_POSE_DEG)


def jaw_already_set(state, step, previous):
    """Avoid driving the fingers again. This says nothing about grasp success."""
    actual = float(state["angles"][5])
    target = step["jaw_target_deg"]
    if not (math.isfinite(actual) and math.isfinite(target)):
        raise MotionRefused("夹爪开度反馈无效")
    if abs(actual - target) <= JAW_SAME_POSE_DEG:
        return True
    # A contact stop can be far from the empty-jaw end position.
    return (previous is not None and previous[0] == step["jaw"] == "close"
            and abs(actual - previous[1]) <= JAW_SAME_POSE_DEG)


def move_waypoint(robot, hover, state, target, goal, cancelled):
    """Use the calibrated Fast-RUA motion primitive and the measured pose it returns."""
    check(robot, state)
    if cancelled() or not robot.owned or not state.get("armed"):
        raise MotionRefused("机械臂控制权已释放")
    if not state.get("fastrua_pose_settling"):
        raise MotionRefused("当前控制器不支持停稳位姿回执")
    current = pulses(state)
    target = target.copy()
    target[5] = current[5]

    def validate_segment(first, last):
        if cancelled() or not robot.owned or not np.array_equal(last[:5], target[:5]):
            raise MotionRefused("本段已停止或与审核路径不匹配")
        checked_path(robot, hover, first, last)

    start = grasp_point(robot, state)
    nominal = forward((target*robot.native.slope+robot.native.intercept)/10, robot.native.parameters)[:3, 3]
    measured = hover.follow_route(state, [(nominal, target)], validate_segment)
    report = measured.get("fastrua_motion_outcome") or {}
    if (cancelled() or not robot.owned or not measured.get("armed")
            or not report.get("settled") or report.get("status") not in ("settled_pose","arrived")
            or not matching_motion_target(report, target)):
        raise MotionRefused("未收到匹配本次动作的有效停稳回执")
    check(robot, measured)
    actual = robot.target(grasp_point(robot, measured))
    if np.linalg.norm(actual-goal) >= np.linalg.norm(start-goal):
        raise MotionRefused("实测位置未向目标接近，请检查路径是否受阻")
    return measured


class JointSteps:
    def __init__(self, real, manual, config):
        self.real, self.manual, self.config = real, manual, config
        self.pending = self.active = None
        self.last_jaw = None
        self.result = {}

    def idle(self):
        if (not self.manual or self.manual.status.get("active") or self.real.calibration_action or
                (self.real.process and self.real.process.poll() is None)):
            raise MotionRefused("标定、控制台或真机任务占用机械臂")

    def dispatch(self, op, data):
        with self.real.lock:
            if op == "readiness":
                idle = data.get("idle") is True and not self.active and not self.pending
                if idle:
                    try:
                        self.idle()
                    except MotionRefused:
                        idle = False
                return readiness(load_config(self.config), idle=idle, starting=data.get("starting") is True)
            if op == "plan":
                self.idle()
                robot = Console(load_config(self.config))
                try:
                    state = robot.state()
                    robot.profile_id = data.get("profile_id")
                    target, summary = plan_route(robot, state, data["action"], data["observed"])
                    summary["profile_id"] = robot.profile_id
                    if summary.get("jaw") == "close":
                        opened = robot.vendor_model.angle(5, GRIPPER_OPEN_PULSE)
                        if (not jaw_already_set(state, summary, self.last_jaw)
                                and abs(state["angles"][5]-opened) > JAW_SAME_POSE_DEG):
                            raise MotionRefused("夹爪未充分张开或已有物体，不重复施加夹持力")
                    if summary.get("jaw") and jaw_already_set(state, summary, self.last_jaw):
                        # No ticket, no arm request and no J6 command for a redundant action.
                        self.pending = None
                        return {"step":dict(summary, unchanged=True, jaw_angle_deg=float(state["angles"][5]))}
                    ticket = secrets.token_hex(24)
                    self.pending = (ticket, target, summary, pose_snapshot(robot, state))
                    return {"ticket":ticket, "step":summary}
                finally:
                    robot.close()
            ticket = data.get("ticket")
            if not isinstance(ticket, str) or len(ticket) != 48:
                raise MotionRefused("缺少本步凭证")
            if op == "commit":
                self.idle()
                if not self.pending or ticket != self.pending[0]:
                    raise MotionRefused("本步计划已失效，请重新推理")
                _, target, summary, initial = self.pending
                self.pending = None
                job = {"ticket":ticket, "last":time.monotonic(), "stop":threading.Event()}
                self.active = job
                self.manual.status = {"active":True, "action":"lento", "message":"Lento 单步执行中"}
                threading.Thread(target=self.run, args=(job, target, summary, initial),
                                 name="lento-step", daemon=True).start()
                return {"running":True}
            if op not in ("pulse", "cancel"):
                raise MotionRefused("不支持的控制操作")
            if self.pending and self.pending[0] == ticket and op == "cancel":
                self.pending = None
                return {"cancelled": True}
            if self.active and self.active["ticket"] == ticket:
                if op == "cancel":
                    self.active["stop"].set()
                else:
                    self.active["last"] = time.monotonic()
                return {"running":True}
            if ticket == self.result.get("ticket"):
                return self.result["receipt"]
            raise MotionRefused("无对应动作")

    def run(self, job, route, summary, initial):
        robot = None
        finished = threading.Event()
        receipt = {"error":"动作中断，需查看现场", "executed":None}

        def cancelled():
            return job["stop"].is_set() or time.monotonic()-job["last"] > WATCHDOG

        def guard():
            while not finished.wait(.05):
                if cancelled():
                    job["stop"].set()
                    try:
                        robot.stop()
                    except Exception:
                        logging.exception("Failed to stop Lento joint command")
                    return

        try:
            from scripts.run_real_hover import Hover
            robot = Console(load_config(self.config), allow_motion=True, receipt_source="lento")
            robot.profile_id = summary["profile_id"]
            state = robot.state()
            check(robot, state)
            if not same_pose(robot, state, initial):
                raise MotionRefused("现场位姿已变化，原计划作废")
            hover = Hover(robot, None, None, [], None, True)
            post = robot.post

            def guarded_post(action, data=None):
                if action not in ("stop", "disarm", "heartbeat") and cancelled():
                    raise MotionRefused("本步已取消")
                return post(action, data)

            robot.post = guarded_post
            target = route[0][0]
            robot.check_joint_command(state, target)
            if cancelled():
                raise MotionRefused("已取消本步")
            hover.ensure_control(state)
            state = robot.state()
            check(robot, state)
            if not same_pose(robot, state, initial) or cancelled():
                raise MotionRefused("控制状态变化，原计划作废")
            robot.check_joint_command(state, target)
            threading.Thread(target=guard, name="lento-watchdog", daemon=True).start()
            jaw = summary.get("jaw")
            if jaw:
                measured = robot.move_jaw(state, int(target[5]), closing=jaw=="close", fine_close=True)
                check(robot, measured)
                receipt.update(jaw=jaw, jaw_contact=bool(measured.get("jaw_contact")))
            else:
                for index, (target, goal) in enumerate(route, 1):
                    state = robot.state()
                    check(robot, state)
                    if cancelled() or not robot.owned:
                        raise MotionRefused("本步已停止")
                    # Never report a previous waypoint's distance as this one's.
                    receipt = {"segment":index, "segments":len(route), "goal_m":goal.tolist(),
                               "executed":None, "settled":False}
                    measured = move_waypoint(robot, hover, state, target, goal, cancelled)
                    actual = (grasp_point(robot, measured)).round(5)
                    outcome = measured.get("fastrua_motion_outcome") or {}
                    receipt.update(executed=True, tcp_m=actual.tolist(), settled=True,
                                   phase="measured_pose", controller_status=outcome.get("status"),
                                   error_mm=round(float(np.linalg.norm(actual-goal)*1000),1))
            if cancelled():
                raise MotionRefused("操作员停止或通信超时，请检查实际位置")
            tcp = robot.target(grasp_point(robot, measured))
            receipt = {**receipt, "executed":True, "tcp_m":tcp.round(5).tolist(),
                       "jaw_angle_deg":float(measured["angles"][5]), "holding":None, "settled":True}
            receipt.pop("error", None)
            if not jaw:
                error = float(np.linalg.norm(tcp-summary["goal_m"])*1000)
                receipt["error_mm"] = round(error, 1)
        except Exception as exc:
            receipt["error"] = str(exc)[:180] if isinstance(exc, (MotionRefused, ValueError)) else "控制器通信异常，请检查机械臂"
            if robot:
                try:
                    robot.stop()
                except Exception:
                    logging.exception("Failed to stop Lento")
                try:
                    stopped = robot.state()
                    if stopped.get("connected") and not stopped.get("moving"):
                        receipt["tcp_m"] = (grasp_point(robot, stopped)).round(5).tolist()
                    outcome = stopped.get("fastrua_motion_outcome") or {}
                    if "segment" in receipt:
                        if "tcp_m" in receipt:
                            offset = np.subtract(receipt["tcp_m"], receipt["goal_m"])
                            receipt["error_mm"] = round(float(np.linalg.norm(offset)*1000),1)
                        receipt["reached"] = False
                        receipt["settled"] = bool(outcome.get("settled"))
                except Exception:
                    logging.exception("No final encoder report after interruption")
        finally:
            finished.set()
            if robot:
                try:
                    robot.close()
                except Exception:
                    receipt["error"] = "控制权释放异常，请检查机械臂"
            with self.real.lock:
                if summary.get("jaw"):
                    self.last_jaw = None
                    if receipt.get("jaw_contact") and receipt.get("executed") and not receipt.get("error"):
                        self.last_jaw = (summary["jaw"], receipt["jaw_angle_deg"])
                self.active = None
                self.manual.status = {"active":False, "action":"lento", "message":receipt.get("error","单步已停稳")}
                self.result = {"ticket":job["ticket"], "receipt":receipt}
