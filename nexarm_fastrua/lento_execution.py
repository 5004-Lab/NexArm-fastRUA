"""Bind each physical step to a live observation and the initiating browser."""
import asyncio
import secrets
import time

import numpy as np
from aiohttp import ClientError, ClientTimeout

from .lento_scene import SceneError, observe


class ViewPlanRejected(SceneError):
    """The gateway could not plan a viewpoint. No ticket or movement was issued."""


class ReviewedMotion:
    def __init__(self, http, robot, authorization, key, automatic=False):
        self.http, self.robot = http, robot
        self.headers = {"Authorization":authorization, "Origin":robot, "X-Sim-Key":key}
        self.owner = secrets.token_hex(24)
        self.waiter = None
        self.turn = None
        self.automatic = automatic
        self.last_seen = 0.
        self.tool = None

    def heartbeat(self, data):
        owner = data.get("owner")
        if not self.automatic or not isinstance(owner, str) or not secrets.compare_digest(
                self.owner.encode(), owner.encode()):
            return False
        if self.last_seen and time.monotonic()-self.last_seen > 5:
            return False
        self.last_seen = time.monotonic()
        return True

    def check_connection(self):
        if self.automatic and (not self.last_seen or time.monotonic()-self.last_seen>5):
            raise SceneError("真机执行页已断开，任务停止")

    async def request(self, op, payload):
        try:
            async with self.http.post(self.robot+"/fastrua/api/lento-joint/"+op, json=payload,
                                      headers=self.headers, allow_redirects=False, auto_decompress=True,
                                      timeout=ClientTimeout(total=6 if op=="plan" else 2.5)) as r:
                data = await r.json()
                if r.status != 200 or not isinstance(data, dict):
                    reason = str(data.get("error") or "机器人端拒绝本步")[:180]
                    if op == "plan" and r.status == 409 and reason in (
                            "当前姿态没有通过限位、碰撞和桌面净空检查的短步路径",
                            "无法规划持续接近目标的关节路径",
                            "Target lies outside the measured workspace"):
                        raise ViewPlanRejected(reason)
                    raise SceneError(reason)
                return data
        except (ClientError, asyncio.TimeoutError, ValueError, AttributeError):
            raise SceneError("机器人端通信中断，请检查真机状态，不会重发动作") from None

    def confirm(self, data):
        if not self.waiter or self.waiter.done() or data.get("turn") != self.turn:
            return False
        owner = data.get("owner")
        if not isinstance(owner, str) or not secrets.compare_digest(self.owner.encode(), owner.encode()):
            return False
        self.waiter.set_result(True)
        return True

    async def step(self, scene, action, turn, update, *, before_commit=None):
        self.check_connection()
        if scene.depth is None or len(scene.tcp) != 3:
            raise SceneError("本轮缺少已配准的深度或有效位姿，未授权运动")
        plan = await self.request("plan", {"action":action, "observed":scene.tcp,
                                           "profile_id":(self.tool or {}).get("profile_id")})
        step = plan["step"]
        if step.get("unchanged"):
            if (action["name"] != "set_gripper" or step.get("jaw") != action["arg"]
                    or plan.get("ticket")):
                raise SceneError("夹爪状态与本次请求不匹配，未执行动作")
            label = "合爪" if action["arg"] == "close" else "张爪"
            return {**step, "executed":False, "holding":None,
                    "reason":f"保持当前开度，未重复{label}。待画面判断夹持状态"}
        ticket = {"ticket":plan["ticket"]}
        self.turn = turn
        self.waiter = asyncio.get_running_loop().create_future()
        completed = False
        try:
            if not self.automatic:
                update(phase="review", pending=plan["step"],
                       message="请核对本步目标，确认人员和障碍物已离开运动范围")
                await self.waiter
            update(phase="action", message="正在复核相机与关节位姿", pending=None)
            fresh = await observe(self.http, self.robot, self.headers["Authorization"], self.tool)
            if (fresh.depth is None or fresh.depth.shape != scene.depth.shape or len(fresh.tcp)!=3 or
                    np.linalg.norm(np.subtract(fresh.tcp, scene.tcp)) > .003):
                raise SceneError("当前位姿或深度与规划时不符，请重新推理")
            shared = (scene.depth > 0) & (fresh.depth > 0) & np.isfinite(scene.depth) & np.isfinite(fresh.depth)
            if (shared.mean() < .1 or np.mean(np.abs(fresh.depth[shared]-scene.depth[shared]) > .025) > .04):
                raise SceneError("可用深度不足或画面已变化，请检查现场并重新推理")
            if before_commit is not None:
                await asyncio.to_thread(before_commit, fresh, step)
            self.check_connection()
            update(message="真机运动中，正在等待停稳回执", hardware_motion=True)
            result = await self.request("commit", ticket)
            end = time.monotonic()+42*max(1,len(plan["step"].get("waypoints", [])))
            while result.get("running"):
                self.check_connection()
                if time.monotonic()>end:
                    raise SceneError("未及时收到动作回执，请检查真机")
                await asyncio.sleep(.35)
                result = await self.request("pulse", ticket)
            completed = True
            if not result.get("settled") or not result.get("executed"):
                result.setdefault("error", "未收到停稳回执，请检查真机")
            return {**result, "step":plan["step"]}
        finally:
            self.waiter = None
            update(pending=None)
            if not completed:
                try:
                    await asyncio.shield(self.request("cancel", ticket))
                except SceneError:
                    update(stop_unconfirmed=True)
