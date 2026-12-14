"""Run console presets using the browser's existing NexArm control lease."""
import logging
import threading
import time

import numpy as np

from .cli import load_config
from .console import (Console, GRIPPER_CLOSE_PULSE, GRIPPER_OPEN_PULSE,
                      MotionRefused, settled_receipt)


def coordinate_plan(console, state, xyz):
    """Use Fast-RUA's native IK for both the 3D preview and the submitted route."""
    from scripts.run_real_hover import Hover
    if (not isinstance(xyz, list) or len(xyz) != 3 or
            not all(type(v) in (int, float) and -600 <= v <= 600 for v in xyz)):
        raise ValueError("请输入有效的 X、Y、Z（毫米）")
    if (not console.native or not console.overlay_signature
            or state.get("fastrua_native_geometry_signature") != console.native.signature
            or not state.get("fastrua_pose_settling")):
        raise MotionRefused("控制器与 Fast-RUA 标定或停稳回执不匹配")
    goal = console.target(np.asarray(xyz, float) / 1000)
    hover = Hover(console, None, goal, [], None, console.owned)
    route, _ = hover.movement_plan(state, np.asarray(state["tcp"]) / 1000)
    route = hover.join_transit(state, route, None)
    start = [row[0] for row in state["feedback"]]
    model = console.vendor_model
    phases = [(f"Fast-RUA {i}/{len(route)}", target.tolist())
              for i, (_, target) in enumerate(route, 1)]
    plan = model.stage_path(start, phases, model.joint_limits(start))
    return plan, (hover, route, start)


class ManualMotion:
    def __init__(self, real, receipts, config_path):
        self.real = real
        self.receipts = receipts
        self.config_path = config_path
        self.status = {}

    def start(self, action, operator, opening=None, *, xyz=None):
        with self.real.lock:
            if (self.status.get("active") or self.real.calibration_action
                    or (self.real.process and self.real.process.poll() is None)):
                raise MotionRefused("机械臂正在执行其他工作台操作")
            preview = action == "preview-target"
            if not operator and not preview:
                raise MotionRefused("请先在本页启用控制")
            if action == "jog" and opening not in ("open", "close"):
                raise ValueError("请选择张开或闭合夹爪")
            console = Console(load_config(self.config_path))
            console.operator = operator or console.operator
            try:
                state = console.state()
                if not preview and not state.get("armed"):
                    raise MotionRefused("请先在本页启用控制")
                console.owned = not preview
                console.check_joint_readiness(state)
                motion = None
                if action in ("move-target", "preview-target"):
                    plan, motion = coordinate_plan(console, state, xyz)
                    if preview:
                        console.http.close()
                        return plan
                    request = {"xyz": xyz}
                    goal = plan["positions"]
                    message = "Fast-RUA 坐标运动中"
                elif action == "park":
                    plan = console.park_plan(state)
                    request = {}
                    goal = plan["positions"]
                    message = "复位准备"
                elif action == "jog":
                    plan = {}
                    pulse = GRIPPER_OPEN_PULSE if opening == "open" else GRIPPER_CLOSE_PULSE
                    goal = [row[0] for row in state["feedback"]]
                    goal[5] = pulse
                    angles = console.check_joint_command(state, goal)
                    request = {"device": 6, "angle": angles[5]}
                    message = "夹爪运动中"
                else:
                    raise MotionRefused("未知控制操作")
                started = time.time()
                self.status = {"active": True, "action": action, "started_at": started,
                               "message": message}
                worker = threading.Thread(target=self.run, args=(console, action, opening, plan, goal, request, started, motion),
                                          name="nexarm-manual-motion", daemon=True)
                worker.start()
            except BaseException:
                self.status = {}
                console.http.close()
                raise
        return plan or {"positions": goal}

    def run(self, console, action, opening, plan, goal, request, started, motion=None):
        result, status = {}, "interrupted"
        try:
            if action == "move-target":
                hover, route, start = motion

                # The browser owns the heartbeat. A stop or lost lease must
                # never let Hover start a second lease for a remaining leg.
                def lost_lease(state):
                    raise MotionRefused("控制已释放，已取消后续路径")

                hover.ensure_control = lost_lease
                current = console.state()
                console.check_joint_readiness(current)
                if max(abs(row[0] - expected) for row, expected in zip(current["feedback"], start)) > 16:
                    raise MotionRefused("当前姿态已变化，请重新检查目标")
                result = hover.follow_route(current, route)
                if (not console.owned or not result.get("armed") or
                        not settled_receipt(result, goal)):
                    raise MotionRefused("未收到与坐标目标匹配的停稳回执")
                distance = np.linalg.norm(np.subtract(result.get("console_model_tcp_mm") or result["tcp"],
                                                       request["xyz"]))
                message = f"Fast-RUA 已停稳，实测距目标 {distance:.1f} mm"
            elif action == "park":
                def progress(index, total, phase):
                    self.status = {**self.status, "message": f"复位 {index}/{total} · {phase}"}

                result = console.park(plan, progress=progress)
                message = f'复位停稳，J1–J5 最大残差 {result["park_residual_ticks"]} 计数。'
            else:
                result = console.move_jaw(console.state(), goal[5], closing=opening == "close")
                actual = result["feedback"][5][0]
                if opening == "open" and abs(actual - goal[5]) > 12:
                    raise MotionRefused(f"夹爪张开未到位，目标 {goal[5]} / 实测 {actual} 计数")
                message = (f"夹爪接触停稳，保持实测开度 {actual} 计数。" if result.get("jaw_contact")
                           else f"夹爪已停稳，目标 {goal[5]} / 实测 {actual} 计数。")
            status = "settled"
        except Exception as exc:
            message = str(exc)
            try:
                result = console.state()
            except (OSError, RuntimeError, ValueError):
                pass
        finally:
            try:
                if self.receipts:
                    record = self.receipts.submitted(action, request, {"positions": goal}, started, True, "console")
                    self.receipts.finish(record, result, status=status, reason=message)
            except Exception:
                logging.exception("Could not record manual motion receipt")
            finally:
                # The browser continues its original heartbeat on success.
                console.http.close()
                finished = {**self.status, "active": False, "message": message, "status": status}
                if action == "move-target" and status == "settled":
                    finished["target_positions"] = goal
                self.status = finished
