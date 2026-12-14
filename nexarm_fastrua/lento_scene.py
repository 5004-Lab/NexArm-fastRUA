"""Read-only NexArm observations and a separate, disposable LIBERO process."""
from __future__ import annotations

import asyncio
import base64
import hashlib
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import re

from aiohttp import ClientTimeout, ClientError
import numpy as np
from PIL import Image

from . import ROOT
from .cameras import Cameras, Frame, decode_depth
from .native_kinematics import NativeGeometry
from .lento_workspace import read_workspace

RUNTIME = Path(os.environ.get("LENTO_RUNTIME", "/mnt/disk_2T/wangji/projects/lento-runtime"))
SIM_ROOT = Path(os.environ.get("LENTO_SIM_ROOT", "/mnt/disk_2T/wangji/projects/NexArm-fastRUA"))
SIM_PY = Path(os.environ.get("LIBERO_PYTHON", "/mnt/disk_2T/wangji/envs/nexarm-fastrua-libero/bin/python"))
BENCH = re.compile(r"libero_(?:spatial|object|goal|10)_t[0-9]")


class SceneError(Exception):
    pass


def jpeg(image):
    stream = BytesIO()
    Image.fromarray(image).save(stream, "JPEG", quality=90)
    return base64.b64encode(stream.getvalue()).decode()


@dataclass
class Scene:
    images: dict
    tcp: list
    camera: str
    depth: np.ndarray | None = None
    k: list | None = None
    pose: np.ndarray | None = None
    reason: str = ""
    width: float | None = None
    regions: list | None = None
    workspace: np.ndarray | None = None
    jaw_angle_deg: float | None = None

    def locate(self, x, y):
        if self.depth is None or self.pose is None or self.k is None:
            return {"error": self.reason or "没有配准深度"}
        h, w = self.depth.shape
        u, v = round(x * (w - 1) / 1000), round(y * (h - 1) / 1000)
        patch = self.depth[max(0, v-2):v+3, max(0, u-2):u+3]
        z = patch[np.isfinite(patch) & (patch > 0)]
        if len(z) < 5 or float(np.percentile(z, 80) - np.percentile(z, 20)) > .025:
            return {"error": "目标处原始深度不足或位于深度边界，无法测距"}
        d = float(np.median(z))
        fx, fy, cx, cy = self.k
        point = self.pose @ [(u - cx)*d/fx, (v - cy)*d/fy, d, 1.]
        if not np.isfinite(point).all():
            return {"error": "三维坐标无效"}
        return {"pixel": [u, v], "depth_m": round(d, 4), "xyz_m": point[:3].round(4).tolist()}


def rectify(rgb, packet, before, after, stamp, directory, tool=None):
    if not Cameras._pose_ready(before) or not Cameras._pose_ready(after):
        raise ValueError("机械臂尚未停稳")
    if np.max(np.abs(np.subtract(after["angles"][:5], before["angles"][:5]))) > .25:
        raise ValueError("采集期间关节位姿发生变化")
    # All three timestamps are monotonic readings on the robot. The trailing
    # encoder sample arrives after the HTTP transfer of the full depth plane.
    start, end = float(before["revision"]), float(after["revision"])
    if not (0 <= end-start <= 5 and start-.15 <= stamp <= end+.15):
        raise ValueError("腕部图像与编码器信号不同步")
    native = NativeGeometry(directory / "native.json")
    if native.signature != after.get("fastrua_native_geometry_signature"):
        raise ValueError("当前控制器与标定模型不匹配")
    sensor = Cameras(None, {"realsense_geometry": directory / "factory.npz",
                            "calibration": directory / "handeye.json", "camera_mount": "wrist"})
    depth, meta = decode_depth(packet)
    rgb, depth, meta = sensor.geometry.apply(rgb, depth, meta)
    meta.update(T_base_mounts={"firmware_tcp": native.pose(after)}, kinematics_sha256=native.signature)
    _, pose = sensor.calibration(frame=Frame(rgb, stamp, depth, meta))
    k = [meta["intrinsics"][key] for key in ("fx", "fy", "ppx", "ppy")]
    result = jpeg(rgb), depth, k, pose
    if tool is None:
        return result
    if hashlib.sha256((directory / "handeye.json").read_bytes()).hexdigest() != tool["handeye_sha256"]:
        raise ValueError("当前控制器与 GPU 手眼标定不一致")
    # The camera is still mounted to the nominal frame. Only the grasp point moves.
    nominal = meta["T_base_mounts"]["firmware_tcp"]
    point = nominal[:3, 3] + nominal[:3, :3] @ np.asarray(tool["offset_mm"], float) / 1000
    return (*result, point.round(5).tolist())


async def observe(client, robot, authorization, tool=None):
    # These are the only hardware requests in this module. No credentials reach inference.
    async def get(path, state=False):
        try:
            async with client.get(robot + "/api/" + path, headers={"Authorization": authorization},
                                  timeout=ClientTimeout(total=5), auto_decompress=True,
                                  allow_redirects=False) as r:
                if r.status == 200:
                    if state:
                        return await r.json()
                    return await r.read(), float(r.headers["X-Camera-Time"])
        except (ClientError, TimeoutError, ValueError, KeyError):
            pass
        return {} if state else (None, 0)

    before = await get("state", True)
    external, wrist, depth = await asyncio.gather(get("camera/external"), get("camera/realsense"), get("depth"))
    after = await get("state", True)
    for attempt in range(3):
        if wrist[0] and depth[0] and abs(wrist[1] - depth[1]) <= .045:
            break
        if not wrist[0] and not depth[0]:
            if external[0] or attempt:
                break
            # Retry a complete network dropout once. Never reuse an old frame.
            await asyncio.sleep(.3)
            after = await get("state", True)
        # A new exposure needs its own encoder bracket. Do not use a timestamp
        # taken before several network round trips for a later exposure.
        before = after
        external, wrist, depth = await asyncio.gather(
            get("camera/external"), get("camera/realsense"), get("depth"))
        after = await get("state", True)
    images = {key: base64.b64encode(data).decode() for key, (data, _) in
              (("external", external), ("wrist", wrist)) if data}
    if not images:
        raise SceneError("未取得新鲜 RGB 图像，请检查外部相机与 D405")
    tcp = [round(float(v)/1000, 5) for v in (after.get("tcp") or [])] if after.get("connected") else []
    scene = Scene(images, tcp, "wrist" if "wrist" in images else "external")
    if tool is not None:
        scene.tcp = []
    angles = after.get("angles") or []
    if (after.get("connected") and len(angles) == 6 and type(angles[5]) in (int, float)
            and np.isfinite(angles[5])):
        scene.jaw_angle_deg = float(angles[5])
    scene.workspace = read_workspace(RUNTIME / "calibration")
    if not wrist[0] or not depth[0] or abs(wrist[1] - depth[1]) > .045:
        scene.reason = "未取得同步 D405 RGB-D，仅提供二维定位"
        return scene
    try:
        rgb = np.asarray(Image.open(BytesIO(wrist[0])).convert("RGB"))
        result = await asyncio.to_thread(rectify, rgb, depth[0], before, after, wrist[1], RUNTIME / "calibration", tool)
        images["wrist"], scene.depth, scene.k, scene.pose = result[:4]
        if tool is not None:
            scene.tcp = result[4]
    except (KeyError, ValueError, TypeError, RuntimeError, OSError) as exc:
        scene.reason = "标定或位姿检查未通过，仅提供二维定位"
        if isinstance(exc, ValueError) and str(exc).startswith(("机械臂", "采集", "腕部", "当前控制器")):
            scene.reason = str(exc)
    return scene


def simulator_available():
    return (SIM_PY.is_file() and (SIM_ROOT / ".sim/libero/env.sh").is_file()
            and (SIM_ROOT / "upstream/Fast-RUA/harness/src/rua_harness").is_dir())


class Simulator:
    def __init__(self, task, seed):
        if not BENCH.fullmatch(task) or type(seed) is not int or not 0 <= seed <= 9999:
            raise SceneError("LIBERO 任务或种子无效")
        self.task = task
        self.seed = seed
        self.process = None

    async def __aenter__(self):
        if not simulator_available():
            raise SceneError("LIBERO 环境不可用")
        env = dict(os.environ, PYTHONPATH=str(SIM_ROOT / "upstream/Fast-RUA/harness/src"),
                   __EGL_VENDOR_LIBRARY_FILENAMES=str(SIM_ROOT / "deploy/nvidia-egl.json"),
                   MUJOCO_EGL_DEVICE_ID="0")
        self.process = await asyncio.create_subprocess_exec(
            "/bin/bash", "-c", 'source "$1" && shift && exec "$@"', "libero",
            str(SIM_ROOT / ".sim/libero/env.sh"), str(SIM_PY), str(ROOT / "scripts/lento_libero.py"),
            self.task, str(self.seed), env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, limit=4 << 20)
        return self

    async def __aexit__(self, *_):
        self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), 3)
        except asyncio.TimeoutError:
            if self.process.returncode is None:
                self.process.kill()
            await self.process.wait()

    async def step(self, action=None):
        if action is not None:
            self.process.stdin.write((json.dumps(action) + "\n").encode())
            await self.process.stdin.drain()
        line = await asyncio.wait_for(self.process.stdout.readline(), 90)
        if not line:
            raise SceneError("LIBERO 进程退出，请检查仿真环境和 EGL 日志")
        data = json.loads(line)
        images = {key: data.pop(key) for key in ("external", "wrist")}
        depth = np.frombuffer(base64.b64decode(data.pop("depth")), dtype="<u2").reshape(data.pop("shape"))
        scene = Scene(images, data["tcp"], "external", depth / 1000., data.pop("k"),
                      np.asarray(data.pop("pose")), width=data["width"])
        return scene, data
