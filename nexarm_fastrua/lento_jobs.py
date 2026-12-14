"""Bounded Lento sessions for the authenticated GPU console."""
from __future__ import annotations

import asyncio
import base64
from itertools import count
from contextlib import AsyncExitStack, suppress
import json
import logging
import math
import os
from pathlib import Path
import re
import time
import uuid

from aiohttp import web

from . import ROOT
from . import lento_policy as policy
from .lento_container import GreenBox, box_request, green_box
from .lento_execution import ReviewedMotion, ViewPlanRejected
from .lento_grasp import RedPick, red_task, refine_red
from .lento_views import VIEW_COUNT, require_view, view_goals
from .lento_workspace import outside, reachable_point
from .lento_scene import SceneError, Simulator, observe, simulator_available

MODELS = Path(os.environ.get("LENTO_MODELS", "/mnt/disk_2T/wangji/models"))
MAX_RECORDS = 30
HEADERS = {"Cache-Control": "private, no-store"}


def motion_feedback(scene, action):
    """Return a planning receipt only for proposals that have never been sent."""
    name = action["name"]
    if name not in ("move_pose", "move_delta", "replan_delta"):
        return None
    if len(scene.tcp) != 3 or scene.depth is None:
        raise SceneError("缺少配准深度或实测 TCP，未发送动作")
    xyz = action["arg"] if name == "move_pose" else [
        a+b for a,b in zip(scene.tcp, action["arg"])]
    distance = math.dist(scene.tcp, xyz)
    offset = outside(scene.workspace, xyz)
    receipt = {"executed": False, "requested_m": xyz, "tcp_m": scene.tcp,
               "distance_m": round(distance, 5)}
    if offset:
        return dict(receipt, replan="workspace", outside_workspace=True,
                    reason="目标超出实测工作区，未发送动作。基座坐标需调整 " + offset)
    if name == "replan_delta":
        return dict(receipt, replan="long_delta",
                    reason=f"相对位移 {distance*1000:.1f} mm，原指令未发送，改为分步规划")
    if distance < .001:
        return dict(receipt, replan="near", reason="目标距当前 TCP 不足 1 mm，未发送微动，重新判断下一步")
    return None


def progress():
    spec = json.loads((ROOT / "deploy/lento-manifest.json").read_text())
    folder = MODELS / "Lento-1.0"
    total = used = done = 0
    for name, (size, _) in spec["files"].items():
        if not name.endswith(".safetensors"):
            continue
        total += size
        try:
            stat = (folder / name).stat()
            used += min(size, getattr(stat, "st_blocks", 0)*512)
            done += int(stat.st_size == size and not (folder / (name + ".aria2")).exists())
        except FileNotFoundError:
            continue
    return {"bytes": used, "total": total, "done": done, "revision": spec["revision"],
            "converted": (MODELS / "Lento-1.0-GGUF/verified.json").is_file()}


class LentoJobs:
    def __init__(self, data=ROOT / ".runs/lento"):
        self.data = data
        self.instance = uuid.uuid4().hex
        self.worker = None
        self.tcp_check = asyncio.Lock()
        self.motion = None
        self.current = None
        self.records = {}
        for path in sorted(data.glob("*/run.json"), reverse=True)[:MAX_RECORDS]:
            try:
                job = json.loads(path.read_text())
                if not re.fullmatch("[a-f0-9]{32}", path.parent.name) or path.parent.name != job["id"]:
                    continue
                if job["state"] == "running":
                    job.update(state="stopped", pending=None, message="服务重启，任务已中止")
                self.records[job["id"]] = job
            except (ValueError, KeyError, OSError):
                continue
        self.current = next(iter(self.records.values()), None)

    @property
    def busy(self):
        return self.worker is not None and not self.worker.done()

    async def close(self):
        if self.busy:
            self.worker.cancel()
            with suppress(asyncio.CancelledError):
                await self.worker
            if self.current["state"] == "running":
                self.update(state="stopped", pending=None, message="已停止", ended=time.time())
        self.motion = None

    def update(self, **values):
        self.current.update(values)
        folder = self.data / self.current["id"]
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = folder / "run.tmp"
        temp.write_text(json.dumps(self.current, ensure_ascii=False, allow_nan=False))
        temp.replace(folder / "run.json")

    def capture(self, scene, index):
        for name, encoded in scene.images.items():
            (self.data / self.current["id"] / f"{index}-{name}.jpg").write_bytes(base64.b64decode(encoded))
        self.update(frame=index, cameras=list(scene.images), tcp=scene.tcp, depth=scene.depth is not None,
                    note=scene.reason, camera=scene.camera)

    async def ground_real(self, http, robot, scene, entry, container, opening, is_box, pick):
        job = self.current
        motion = self.motion
        query = entry["action"]["arg"]
        moves = []

        async def locate():
            if is_box:
                result = dict(opening, camera="wrist", query=query, engine="D405 · 盒口测量",
                              reference="opening_center_at_rim_height")
            else:
                result = await policy.ground(http, query, scene, fast=job["fast"])
                if pick and pick.stage in ("locate","approach"):
                    result = await asyncio.to_thread(refine_red, scene, result)
                result = await asyncio.to_thread(reachable_point, scene, result, job["task"])
            if moves:
                result.update(view_moves=len(moves), fresh_tcp_m=scene.tcp)
            entry["receipt"] = result
            if result.get("outside_workspace") or (result.get("error") and not result.get("needs_view")):
                raise SceneError(result["error"])
            return not result.get("needs_view")

        async def recapture():
            nonlocal scene, opening
            motion.check_connection()
            scene = await observe(http, robot, motion.headers["Authorization"])
            self.capture(scene, job["frame"]+1)
            entry.update(frame=job["frame"], regions=None)
            require_view(scene)
            if container:
                opening = await asyncio.to_thread(container.locate, scene, job["frame"])

        if await locate():
            return scene, opening
        self.update(phase="observe", message="目标未看清，原位重新采集 RGB-D")
        await recapture()
        if await locate():
            return scene, opening
        if not motion.automatic:
            raise SceneError(entry["receipt"]["error"])

        entry["views"] = moves
        entry["view_plans"] = []
        visited = [scene.tcp]
        for index in range(VIEW_COUNT):
            choices = await asyncio.to_thread(
                lambda: list(view_goals(scene, index, query, is_box, entry["receipt"], visited, job["turns"])))
            while choices:
                motion.check_connection()
                self.update(phase="policy", message=f"Lento 正在看双视角，判断第 {index+1} 次取景位置")
                selected, reason, timing = await policy.choose_view(
                    http, job["task"], query, scene, choices, entry["receipt"]["error"], moves)
                decision = {"frame":job["frame"], "reason":reason, "timing":timing}
                entry["view_plans"].append(decision)
                if selected is None:
                    entry["receipt"]["error"] = reason + "，已停止取景"
                    raise SceneError(entry["receipt"]["error"])
                label, goal = choices.pop(selected)
                decision.update(label=label, goal_m=goal)
                self.update(phase="action", message=f"取景 {index+1}/{VIEW_COUNT} · {reason}，{label}")
                try:
                    move = {"name":"move_pose", "arg":goal}
                    if pick and pick.stage in ("locate","approach"):
                        move["require_open"] = True
                    guard = (lambda fresh, step: pick.precommit(fresh, step, container)) if pick else None
                    result = await motion.step(scene, move, job["turn"], self.update, before_commit=guard)
                except ViewPlanRejected as exc:
                    # Re-select from the remaining views only on a rejected preflight.
                    decision["rejected"] = str(exc)
                    continue
                except SceneError as exc:
                    entry["receipt"] = {"error":str(exc), "executed":None}
                    raise
                moves.append({"label":label, "reason":reason, "goal_m":goal, "tcp_m":result.get("tcp_m"),
                              "settled":result.get("settled",False), "from_frame":job["frame"]})
                if result.get("error") or not (result.get("settled") and result.get("executed")):
                    entry["receipt"] = result
                    raise SceneError(result.get("error") or "取景动作未确认停稳")
                break
            else:
                break
            self.update(phase="ground", message=f"{label}已停稳，重新定位同一目标")
            await recapture()
            moves[-1].update(frame=job["frame"], tcp_m=scene.tcp)
            if pick:
                await asyncio.to_thread(pick.after, scene, move, result)
            if await locate():
                return scene, opening
            visited.append(scene.tcp)
        target = "完整绿色盒口和有效深度" if is_box else "目标和有效深度"
        detail = f"已换位 {len(moves)} 次" if moves else "未找到可用的取景路径"
        reason = f"{detail}，仍未确认{target}。已停止，未继续抓放。"
        entry["receipt"]["error"] = reason
        raise SceneError(reason)

    async def run(self, http, robot, auth, sim, preview):
        job = self.current
        real = sim is None
        try:
            async with AsyncExitStack() as stack:
                if real:
                    if self.motion:
                        readiness = await self.motion.request("readiness", {})
                        if readiness.get("tcp_verified") is not True:
                            raise SceneError(readiness.get("notice") or "真机夹爪中心尚未核验")
                    scene = await observe(http, robot, auth)
                    auth = None
                else:
                    await stack.enter_async_context(sim)
                    scene, info = await sim.step()
                    self.update(task=info["instruction"], success=info["success"], steps=info["step"])
                self.capture(scene, 0)
                container = GreenBox() if self.motion and green_box(job["task"]) else None
                pick = RedPick() if container and red_task(job["task"]) else None
                opening = measured_frame = None
                replanned = set()
                message = "已获取观测，未调用模型"
                for i in (() if preview else (range(job["limit"]) if job["limit"] else count())):
                    if self.motion and i:
                        self.motion.check_connection()
                    if container and measured_frame != job["frame"]:
                        measured_frame = job["frame"]
                        opening = await asyncio.to_thread(container.locate, scene, measured_frame)
                    if scene.regions is None and not job["fast"]:
                        self.update(phase="observe", message="正在检查可见物体与深度")
                        scene.regions = await policy.semantic_map(http, scene)
                        self.update(regions=scene.regions)
                    self.update(phase="policy", message="正在生成下一步", turn=i+1)
                    entry = await policy.decide(http, job["task"], scene, job["turns"], real,
                                                execute=job["execute"], replan_delta="long_delta" in replanned,
                                                pick=pick.prompt() if pick else None)
                    action = entry["action"]
                    name = action["name"]
                    entry["frame"] = job["frame"]
                    entry["regions"] = scene.regions
                    entry["receipt"] = {}
                    job["turns"].append(entry)
                    if name == "ground":
                        self.update(phase="ground", message="正在定位目标并检查深度")
                        if self.motion:
                            is_box = box_request(action["arg"], job["task"])
                            if pick and pick.stage in ("proof_lift","released"):
                                raise SceneError("夹持验证尚未完成或已松爪，不执行额外搜索动作")
                            if is_box and container is None:
                                container = GreenBox()
                                measured_frame = job["frame"]
                                opening = await asyncio.to_thread(container.locate, scene, measured_frame)
                            scene, opening = await self.ground_real(http, robot, scene, entry, container, opening, is_box, pick)
                            if pick:
                                pick.grounded(entry["receipt"])
                            measured_frame = job["frame"]
                            if entry["receipt"].get("view_moves"):
                                replanned.clear()
                        else:
                            entry["receipt"] = await policy.ground(http, action["arg"], scene, fast=job["fast"])
                        message = entry["receipt"].get("error", "已返回目标位置")
                    elif name == "finish":
                        if pick and action["status"] == "success" and pick.stage != "released":
                            raise SceneError("尚无夹持、提升和盒口松爪的完整回执，不能报告成功")
                        if not real and action["status"] == "success" and not job.get("success"):
                            message = "LIBERO 尚未判定成功，继续检查观测"
                            entry["receipt"] = {"error": "task_not_complete"}
                            continue
                        message = action["arg"]
                        entry["receipt"] = {"reason": message}
                        break
                    elif self.motion:
                        feedback = motion_feedback(scene, action)
                        if pick and not feedback:
                            feedback = await asyncio.to_thread(pick.before, scene, action, opening, container)
                            if pick.stage in ("locate","approach") and name != "set_gripper":
                                action["require_open"] = True
                        if feedback:
                            entry["receipt"] = feedback
                            cause = feedback["replan"]
                            if cause in replanned:
                                feedback["error"] = "重新规划后仍未找到可执行的下一步，未发送该动作"
                                raise SceneError(feedback["error"])
                            replanned.add(cause)
                            message = feedback["reason"]
                            self.update(phase="observe", message=message)
                            self.motion.check_connection()
                            scene = await observe(http, robot, self.motion.headers["Authorization"])
                            self.capture(scene, job["frame"]+1)
                            if scene.depth is None or len(scene.tcp) != 3:
                                raise SceneError("重新规划未取得配准深度和实测 TCP，未发送动作")
                            feedback["fresh_tcp_m"] = scene.tcp
                            continue
                        try:
                            guard = (lambda fresh, step: pick.precommit(fresh, step, container)) if pick else None
                            entry["receipt"] = await self.motion.step(scene, action, i+1, self.update, before_commit=guard)
                        except SceneError as exc:
                            reason = str(exc)
                            if "outside the measured workspace" in reason:
                                reason = "机器人端拒绝了超出实测工作区的位置或路径，请将目标移入可达区域"
                            entry["receipt"] = {"error":reason}
                            raise SceneError(reason) from None
                        if entry["receipt"].get("error"):
                            if entry["receipt"].get("tcp_m"):
                                self.update(tcp=entry["receipt"]["tcp_m"])
                            raise SceneError(entry["receipt"]["error"])
                        unchanged = entry["receipt"].get("unchanged")
                        if unchanged:
                            message = entry["receipt"]["reason"]
                        else:
                            replanned.clear()
                            message = "已停稳，正在重新采集实测位姿和画面"
                        self.update(phase="observe", message=message)
                        self.motion.check_connection()
                        scene = await observe(http, robot, self.motion.headers["Authorization"])
                        self.capture(scene, job["frame"]+1)
                        entry["receipt"]["fresh_tcp_m"] = scene.tcp
                        if pick:
                            await asyncio.to_thread(pick.after, scene, action, entry["receipt"])
                        if not unchanged:
                            message = "已执行并重新观测"
                    elif real:
                        message = "已生成动作预览，未向机械臂发送指令"
                        entry["receipt"] = {"executed": False, "reason": message}
                        break
                    else:
                        self.update(phase="action", message="正在 LIBERO 中执行并重新观测")
                        scene, info = await sim.step(action)
                        entry["receipt"] = dict(info["receipt"], tcp_m=scene.tcp, width_m=scene.width)
                        self.capture(scene, job["frame"]+1)
                        self.update(success=info["success"], steps=info["step"])
                        message = "已完成本轮仿真"
                        if info["over"] or info["success"]:
                            message = "LIBERO 判定成功" if info["success"] else "仿真步数已用完"
                            break
                self.update(state="done", phase="result", message=message, ended=time.time())
        except asyncio.CancelledError:
            msg = "已请求停止，请核对真机是否停稳" if job.get("hardware_motion") else "已停止"
            self.update(state="stopped", phase="result", pending=None, message=msg, ended=time.time())
            raise
        except SceneError as exc:
            if job["turns"] and job["turn"] == len(job["turns"]):
                job["turns"][-1]["receipt"]["error"] = str(exc)
            self.update(state="failed", phase="result", message=str(exc), ended=time.time())
        except Exception:
            logging.exception("Lento run failed")
            self.update(state="failed", phase="result", message="观测或仿真异常，请检查服务日志", ended=time.time())
        finally:
            self.motion = None

    def start(self, body, http, robot, auth, key=None):
        mode = body.get("mode")
        task = body.get("task", "")
        limit = body.get("limit", 0 if body.get("execute") else 3)
        preview = body.get("preview", False)
        execute = body.get("execute", False)
        automatic = body.get("automatic", False)
        if type(automatic) is not bool or (automatic and not execute):
            raise SceneError("无效的自动执行参数")
        fast = body.get("fast", False)
        if type(execute) is not bool or type(fast) is not bool or (execute and (mode!="real" or preview or not key)):
            raise SceneError("真机执行参数无效")
        if (mode not in ("real", "sim") or not isinstance(task, str) or len(task) > 500 or
                type(limit) is not int or limit < 0 or
                (mode=="real" and not execute and not 1 <= limit <= 4) or
                type(preview) is not bool or not isinstance(body.get("bench", ""), str)):
            raise SceneError("任务参数不正确")
        if mode == "real" and not task.strip() and not preview:
            raise SceneError("请填写任务")
        sim = Simulator(body.get("bench", ""), body.get("seed", 0)) if mode == "sim" else None
        identifier = f"{time.time_ns():016x}" + uuid.uuid4().hex[:16]
        self.current = {"id": identifier, "mode": mode, "task": task.strip() if not sim else sim.task,
                        "bench": sim.task if sim else None, "seed": sim.seed if sim else None,
                        "turns": [], "limit": limit, "started": time.time(), "turn": 0,
                        "state": "running", "hardware_motion": False, "preview": preview,
                        "execute":execute, "fast":fast, "automatic":automatic,
                        "model": policy.MODEL, "phase": "observe", "message": "正在获取观测"}
        self.records = {identifier: self.current, **self.records}
        if len(self.records) > MAX_RECORDS:
            old = self.records.pop(next(reversed(self.records)))
            folder = self.data / old["id"]
            for path in [folder / "run.json", *folder.glob("[0-9]*-*.jpg")]:
                path.unlink(missing_ok=True)
            with suppress(OSError):
                folder.rmdir()
        self.update()
        self.motion = ReviewedMotion(http, robot, auth, key, automatic) if execute else None
        self.worker = asyncio.create_task(self.run(http, robot, auth if sim is None else None, sim, preview))

    async def dispatch(self, console, request):
        def reply(data, status=200):
            return web.json_response(data, status=status, headers=HEADERS)

        op = request.path.removeprefix("/fastrua/api/lento/")
        if request.method == "POST" and op in ("tcp-sample", "tcp-verify"):
            if (not console.robot_key or not console.valid_key(request)
                    or request.headers.get("X-Sim-Key") != console.robot_key):
                return reply({"error": "请刷新真机工作台后重试"}, 403)
            try:
                body = await request.json()
                if not isinstance(body, dict) or request.content_length > 1024:
                    raise ValueError
                if self.busy or self.tcp_check.locked():
                    return reply({"error": "请等待当前任务或采集结束后再进行现场核验"}, 409)
                client = ReviewedMotion(console.http, console.robot, request.headers["Authorization"], console.robot_key)
                async with self.tcp_check:
                    return reply(await client.request(op, body))
            except SceneError as exc:
                return reply({"error": str(exc)}, 409)
            except (ValueError, TypeError, RecursionError):
                return reply({"error": "核验数据格式无效"}, 400)
        if request.method == "POST" and op in ("start", "stop", "confirm", "live"):
            if not console.valid_key(request):
                return reply({"error": "请刷新工作台后重试"}, 403)
            try:
                body = await request.json()
                if not isinstance(body, dict):
                    raise SceneError("任务格式无效")
                if op == "live":
                    if not self.busy and self.current and body.get("id") == self.current["id"]:
                        return reply({"ended":True})
                    if (not self.busy or not self.motion or body.get("id") != self.current["id"]
                            or not self.motion.heartbeat(body)):
                        return reply({"error":"任务已结束或工作台连接中断"}, 409)
                elif op == "confirm":
                    if (not self.busy or not self.motion or not console.robot_key or
                            request.headers.get("X-Sim-Key") != console.robot_key or
                            body.get("id") != self.current["id"] or not self.motion.confirm(body)):
                        return reply({"error":"请在发起任务的页面确认当前步骤"}, 409)
                elif op == "stop":
                    if not self.busy or body.get("id") != self.current["id"]:
                        return reply({"error": "该任务已结束或已更换"}, 409)
                    await self.close()
                elif self.busy:
                    return reply({"error": "已有 Lento 任务正在运行"}, 409)
                elif self.tcp_check.locked():
                    return reply({"error": "TCP 核验尚未结束，暂时无法启动任务"}, 409)
                else:
                    key = console.robot_key if request.headers.get("X-Sim-Key") == console.robot_key else None
                    self.start(body, console.http, console.robot, request.headers["Authorization"], key)
                    if self.motion:
                        return reply({"id":self.current["id"], "owner":self.motion.owner})
                return reply({"id": self.current["id"]})
            except (SceneError, ValueError, TypeError, RecursionError):
                return reply({"error": "请检查任务、轮数和仿真参数"}, 400)
        if request.method == "GET" and op == "readiness":
            if not console.robot_key:
                return reply({"tcp_verified":None, "notice":"等待机械臂会话"})
            try:
                client = ReviewedMotion(console.http, console.robot, request.headers["Authorization"], console.robot_key)
                return reply(await client.request("readiness", {}))
            except SceneError:
                return reply({"tcp_verified":None, "notice":"未收到机械臂就绪信息，正在重连"})
        if request.method in ("GET", "HEAD") and op in ("status", "frame", "record"):
            identifier = request.query.get("id")
            job = self.records.get(identifier) if identifier else self.current
            if identifier and not job:
                return reply({"error": "记录不存在"}, 404)
            if op == "status":
                history = [{k: j.get(k) for k in ("id", "started", "mode", "task", "state", "execute")}
                           for j in self.records.values()]
                model, perception = await asyncio.gather(policy.health(console.http), policy.perception(console.http))
                return reply({"job": job, "history": history, "perception": perception, "instance": self.instance,
                              "active": self.current["id"] if self.busy else None,
                              "model": model, "files": progress(),
                              "sim": simulator_available()})
            if job and op == "record":
                return reply(job)
            frame, view = request.query.get("n", ""), request.query.get("view", "")
            if job and re.fullmatch("[0-9]{1,16}", frame) and view in ("wrist", "external"):
                path = self.data / job["id"] / f"{frame}-{view}.jpg"
                if path.is_file() and not path.is_symlink():
                    return web.FileResponse(path, headers=HEADERS)
        return reply({"error": "资源不存在"}, 404)
