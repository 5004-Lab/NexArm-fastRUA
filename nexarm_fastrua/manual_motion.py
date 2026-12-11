"""Run console presets using the browser's existing NexArm control lease."""
import logging
import threading
import time

from .cli import load_config
from .console import Console, GRIPPER_CLOSE_PULSE, GRIPPER_OPEN_PULSE, MotionRefused


class ManualMotion:
    def __init__(self, real, receipts, config_path):
        self.real = real
        self.receipts = receipts
        self.config_path = config_path
        self.status = {}

    def start(self, action, operator, opening=None):
        with self.real.lock:
            if (self.status.get("active") or self.real.calibration_action
                    or (self.real.process and self.real.process.poll() is None)):
                raise MotionRefused("机械臂正在执行其他工作台操作")
            if not operator:
                raise MotionRefused("请先在本页启用控制")
            if action == "jog" and opening not in ("open", "close"):
                raise ValueError("请选择张开或闭合夹爪")
            console = Console(load_config(self.config_path))
            console.operator = operator
            try:
                state = console.state()
                if not state.get("armed"):
                    raise MotionRefused("请先在本页启用控制")
                console.owned = True
                console.check_joint_readiness(state)
                if action == "park":
                    plan = console.park_plan(state)
                    request = {}
                    goal = plan["positions"]
                else:
                    plan = {}
                    pulse = GRIPPER_OPEN_PULSE if opening == "open" else GRIPPER_CLOSE_PULSE
                    goal = [row[0] for row in state["feedback"]]
                    goal[5] = pulse
                    angles = console.check_joint_command(state, goal)
                    request = {"device": 6, "angle": angles[5]}
                started = time.time()
                self.status = {"active": True, "action": action, "started_at": started,
                               "message": "复位准备" if action == "park" else "夹爪运动中"}
                worker = threading.Thread(target=self.run, args=(console, action, opening, plan, goal, request, started),
                                          name="nexarm-manual-motion", daemon=True)
                worker.start()
            except BaseException:
                self.status = {}
                console.http.close()
                raise
        return plan or {"positions": goal}

    def run(self, console, action, opening, plan, goal, request, started):
        result, status = {}, "interrupted"
        try:
            if action == "park":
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
                self.status = {**self.status, "active": False, "message": message, "status": status}
