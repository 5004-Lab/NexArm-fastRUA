"""Bind each physical step to a live observation and the initiating browser."""
import asyncio
import secrets
import time

import numpy as np
from aiohttp import ClientError, ClientTimeout

from .lento_scene import SceneError, observe


class ReviewedMotion:
    def __init__(self, http, robot, authorization, key):
        self.http, self.robot = http, robot
        self.headers = {"Authorization":authorization, "Origin":robot, "X-Sim-Key":key}
        self.owner = secrets.token_hex(24)
        self.waiter = None
        self.turn = None

    async def request(self, op, payload):
        try:
            async with self.http.post(self.robot+"/fastrua/api/lento-joint/"+op, json=payload,
                                      headers=self.headers, allow_redirects=False, auto_decompress=True,
                                      timeout=ClientTimeout(total=6 if op=="plan" else 2.5)) as r:
                data = await r.json()
                if r.status != 200 or not isinstance(data, dict) or data.get("error"):
                    raise SceneError(str(data.get("error") or "机器人端拒绝本步")[:180])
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

    async def step(self, scene, action, turn, update):
        if scene.depth is None or len(scene.tcp) != 3:
            raise SceneError("本轮缺少已配准的深度或有效位姿，未授权运动")
        plan = await self.request("plan", {"action":action, "observed":scene.tcp})
        ticket = {"ticket":plan["ticket"]}
        self.turn = turn
        self.waiter = asyncio.get_running_loop().create_future()
        completed = False
        try:
            timeout = min(35, plan["expires_in"]-8)
            update(phase="review", pending=plan["step"], expires=time.time()+timeout,
                   message="请核对本步目标，确认人员和障碍物已离开运动范围")
            try:
                await asyncio.wait_for(self.waiter, timeout)
            except asyncio.TimeoutError:
                raise SceneError("本步确认超时，未下发动作") from None
            update(phase="action", message="正在复核相机与关节位姿", pending=None)
            fresh = await observe(self.http, self.robot, self.headers["Authorization"])
            if (fresh.depth is None or fresh.depth.shape != scene.depth.shape or len(fresh.tcp)!=3 or
                    np.linalg.norm(np.subtract(fresh.tcp, scene.tcp)) > .003):
                raise SceneError("当前位姿或深度与规划时不符，请重新推理")
            shared = (scene.depth > 0) & (fresh.depth > 0) & np.isfinite(scene.depth) & np.isfinite(fresh.depth)
            if (shared.mean() < .1 or np.mean(np.abs(fresh.depth[shared]-scene.depth[shared]) > .025) > .04):
                raise SceneError("可用深度不足或画面已变化，请检查现场并重新推理")
            update(message="已确认本步，正在等待编码器回执", hardware_motion=True)
            result = await self.request("commit", ticket)
            end = time.monotonic()+42
            while result.get("running"):
                if time.monotonic()>end:
                    raise SceneError("未及时收到动作回执，请检查真机")
                await asyncio.sleep(.35)
                result = await self.request("pulse", ticket)
            completed = True
            if not result.get("settled") or not result.get("executed"):
                raise SceneError("未收到停稳回执，请检查真机")
            return {**result, "step":plan["step"]}
        finally:
            self.waiter = None
            update(pending=None, expires=None)
            if not completed:
                try:
                    await asyncio.shield(self.request("cancel", ticket))
                except SceneError:
                    update(stop_unconfirmed=True)
