"""Robot-side, operator-reviewed NexArm joint steps. No model text or Python execution."""
from __future__ import annotations

import logging
import math
import secrets
import threading
import time

import numpy as np

from .cli import load_config
from .bridge_motion import TRANSIT_TICKS
from .console import (Console, GRIPPER_CLOSE_PULSE, GRIPPER_OPEN_PULSE,
                      MotionRefused, joint_motion_timeout)

WATCHDOG = 3.0


def vector(value):
    if (not isinstance(value, list) or len(value) != 3 or
            not all(type(x) in (float, int) and math.isfinite(x) and abs(x) <= 1.5 for x in value)):
        raise ValueError("三维坐标无效")
    return np.asarray(value, float)


def pulses(state):
    return np.asarray(state["feedback"], dtype=int)[:, 0]


def check(robot, state):
    robot.check_joint_readiness(state)
    if (not robot.native or not robot.overlay_signature or
            state.get("fastrua_native_geometry_signature") != robot.native.signature or
            state.get("fastrua_control_model_signature") != robot.overlay_signature):
        raise MotionRefused("关节模型与现场标定不一致")
    if not robot.owned and state.get("armed"):
        raise MotionRefused("其他操作员已启用控制")
    if not robot.config.get("workspace_m") or robot.config.get("table_z_m") is None:
        raise MotionRefused("缺少实测工作空间或桌面高度")


def plan_step(robot, state, action, observed):
    """Use the same measured joint path as supervised Fast-RUA, one short step only."""
    check(robot, state)
    start = pulses(state)
    origin = robot.target(np.asarray(state["tcp"], float)/1000)
    if np.linalg.norm(vector(observed)-origin) > .004:
        raise MotionRefused("观测后机械臂位姿已变化，请重新推理")
    name, arg = action.get("name"), action.get("arg")
    if name == "set_gripper" and arg in ("open", "close"):
        goal = start.copy()
        goal[5] = GRIPPER_OPEN_PULSE if arg == "open" else GRIPPER_CLOSE_PULSE
        robot.check_joint_command(state, goal)
        return goal, {"jaw":arg, "tcp_m":origin.tolist()}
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
    # The operator must see the complete checked route before any joint can move.
    for factor in (1., .75, .5, .25):
        goal = robot.target(origin + (dest-origin)*min(1., limit*factor/distance))
        try:
            target = planner.pulse_goal(state, goal)
            if planner.check_joint_segment(start, target, origin, goal) > .004:
                continue
            path = planner.segment_positions(start, target)
            if (np.min(path[:, 2]) < robot.config["table_z_m"]+.020 or
                    np.linalg.norm(path[-1]-goal) > .003):
                continue
            for point in path:
                robot.target(point)
            angles = robot.check_joint_command(state, target)
            return target, {"tcp_m":origin.tolist(), "goal_m":goal.round(5).tolist(),
                            "requested_m":dest.round(5).tolist(), "joints_deg":angles[:5],
                            "partial":bool(np.linalg.norm(dest-goal) > .001)}
        except (ValueError, MotionRefused):
            continue
    raise MotionRefused("当前姿态没有通过限位、碰撞和桌面净空检查的短步路径")


def plan_route(robot, state, action, observed):
    target, summary = plan_step(robot, state, action, observed)
    if summary.get("jaw"):
        return [(target, None)], summary
    requested = np.asarray(summary["requested_m"])
    origin = np.asarray(summary["tcp_m"])
    route = []
    waypoints = []
    while True:
        point = np.asarray(summary["goal_m"])
        route.append((target, point))
        waypoints.append({"xyz_m":point.tolist(), "joints_deg":summary["joints_deg"]})
        if not summary["partial"]:
            break
        angles = np.rint(target*robot.native.slope + robot.native.intercept).astype(int)
        state = {**state, "feedback":np.c_[target, angles].tolist()}
        xyz = robot.native.pose(state)[:3, 3]
        if np.linalg.norm(requested-xyz) >= np.linalg.norm(requested-summary["tcp_m"])-.0005:
            raise MotionRefused("无法规划持续接近目标的关节路径")
        state["tcp"] = (xyz*1000).tolist()
        if np.linalg.norm(requested-xyz) < .001:
            break
        target, summary = plan_step(robot, state, {"name":"move_pose","arg":requested.tolist()}, xyz.tolist())
    return route, {"tcp_m":origin.tolist(), "goal_m":requested.tolist(),
                   "joints_deg":waypoints[-1]["joints_deg"], "waypoints":waypoints}


class JointSteps:
    def __init__(self, real, manual, config):
        self.real, self.manual, self.config = real, manual, config
        self.pending = self.active = None
        self.result = {}

    def idle(self):
        if (not self.manual or self.manual.status.get("active") or self.real.calibration_action or
                (self.real.process and self.real.process.poll() is None)):
            raise MotionRefused("标定、控制台或真机任务占用机械臂")

    def dispatch(self, op, data):
        with self.real.lock:
            if op == "plan":
                self.idle()
                robot = Console(load_config(self.config))
                try:
                    state = robot.state()
                    target, summary = plan_route(robot, state, data["action"], data["observed"])
                    ticket = secrets.token_hex(24)
                    self.pending = (ticket, target, summary, pulses(state))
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
            state = robot.state()
            check(robot, state)
            if np.max(np.abs(pulses(state)-initial)) > 4:
                raise MotionRefused("关节已变化，原计划作废")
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
            if np.max(np.abs(pulses(state)-initial)) > 4 or cancelled():
                raise MotionRefused("控制状态变化，原计划作废")
            robot.check_joint_command(state, target)
            threading.Thread(target=guard, name="lento-watchdog", daemon=True).start()
            jaw = summary.get("jaw")
            if jaw:
                measured = robot.move_jaw(state, int(target[5]), closing=jaw=="close", fine_close=True)
            else:
                for index, (target, goal) in enumerate(route, 1):
                    state = robot.state()
                    check(robot, state)
                    if cancelled() or not robot.owned:
                        raise MotionRefused("本步已停止")
                    current = pulses(state)
                    target = target.copy()
                    target[5] = current[5]
                    hover.check_joint_segment(current, target)
                    path = hover.segment_positions(current, target)
                    if np.min(path[:, 2]) < robot.config["table_z_m"]+.020:
                        raise MotionRefused("当前路径的桌面净空不足")
                    for point in path:
                        robot.target(point)
                    angles = robot.check_joint_command(state, target)
                    # Intermediate vertices use the bridge's native transit contract.
                    # Leave precision arrival at the final destination unchanged.
                    command = {"angles":[*angles[:5], None]}
                    if index < len(route):
                        command["completion_tolerance_ticks"] = TRANSIT_TICKS
                    receipt.update(segment=index, segments=len(route), goal_m=goal.tolist())
                    robot.post("move-joints", command)
                    timeout = joint_motion_timeout(np.max(np.abs(target-current)))
                    measured = robot.wait_motion(timeout=timeout, target=target)
                    actual = (np.asarray(measured["tcp"])/1000).round(5)
                    outcome = measured.get("fastrua_motion_outcome") or {}
                    receipt.update(executed=True, tcp_m=actual.tolist(), settled=bool(outcome.get("settled")),
                                   reached=bool(outcome.get("arrived")), corrections=outcome.get("corrections",0),
                                   error_mm=round(float(np.linalg.norm(actual-goal)*1000),1))
                    if not outcome.get("arrived"):
                        raise MotionRefused("未收到关节到位回执")
            if cancelled():
                raise MotionRefused("操作员停止或通信超时，请检查实际位置")
            tcp = robot.target(np.asarray(measured["tcp"])/1000)
            receipt = {**receipt, "executed":True, "tcp_m":tcp.round(5).tolist(),
                       "jaw_ticks":int(pulses(measured)[5]), "holding":None, "settled":True}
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
                        receipt["tcp_m"] = (np.asarray(stopped["tcp"])/1000).round(5).tolist()
                    outcome = stopped.get("fastrua_motion_outcome") or {}
                    if "segment" in receipt:
                        receipt["residual"] = outcome.get("residual")
                        receipt["corrections"] = outcome.get("corrections")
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
                self.active = None
                self.manual.status = {"active":False, "action":"lento", "message":receipt.get("error","单步已停稳")}
                self.result = {"ticket":job["ticket"], "receipt":receipt}
