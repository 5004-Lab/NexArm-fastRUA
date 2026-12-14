"""One isolated LIBERO episode. Only typed actions cross the pipe, never Python code."""
from __future__ import annotations

import base64
import contextlib
from io import BytesIO
import json
import sys

import numpy as np
from PIL import Image


def jpeg(rgb):
    out = BytesIO()
    Image.fromarray(rgb).save(out, format="JPEG", quality=88)
    return base64.b64encode(out.getvalue()).decode()


def number(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def snapshot(server, instruction, receipt):
    sim = server.sim
    view = sim.observe(cams=["agentview", "wrist"], robot_mask=False)
    camera = view["cameras"]["agentview"]
    # MuJoCo cameras look along -Z, with Y pointing up. Convert to OpenCV axes.
    pose = camera["pose"] @ np.diag([1., -1., -1., 1.])
    depth = view["depth"]["agentview"]
    h, w = depth.shape
    focal = camera["focal"]
    k = [focal, focal, (w - 1) / 2, (h - 1) / 2]
    if camera.get("k") is not None:
        m = np.asarray(camera["k"])
        k = [m[0, 0], m[1, 1], m[0, 2], m[1, 2]]
    return {
        "instruction": instruction, "tcp": sim.tcp()[:3, 3], "width": sim.finger_width(),
        "step": sim.steps, "over": sim.over, "success": sim.success, "receipt": receipt,
        "external": jpeg(view["images"]["agentview"]), "wrist": jpeg(view["images"]["wrist"]),
        "depth": base64.b64encode(np.round(np.clip(depth, 0, 60) * 1000).astype("<u2").tobytes()).decode(),
        "shape": [h, w], "pose": pose, "k": k,
    }


def operate(server, action):
    name, arg = action["name"], action["arg"]
    if name == "set_gripper" and arg in ("open", "close"):
        reply = server.op_gripper(1.0 if arg == "open" else 0.0)
    elif name in ("move_pose", "move_delta"):
        goal = server.sim.tcp().copy()
        vec = np.asarray(arg, dtype=float)
        if vec.shape != (3,) or not np.isfinite(vec).all():
            raise ValueError("Invalid XYZ")
        goal[:3, 3] = vec if name == "move_pose" else goal[:3, 3] + vec
        reply = server.op_goto(goal, check=True)
    else:
        raise ValueError("Unsupported simulator command")
    return {key: val for key, val in reply["result"].items()
            if key in ("steps", "blocked", "reached", "holding", "over", "stop", "width_m", "jammed")}


def main():
    pipe = sys.stdout
    # Library banners and diagnostics must not enter the JSON channel.
    with contextlib.redirect_stdout(sys.stderr):
        from rua_harness.benches.libero.server import Server
        server = Server()
        try:
            opened = server.open(sys.argv[1], seed=int(sys.argv[2]), size=384, profile="libero")
            receipt = {}
            while True:
                data = snapshot(server, opened["facts"]["instruction"], receipt)
                print(json.dumps(data, default=number, allow_nan=False), file=pipe, flush=True)
                line = sys.stdin.readline()
                if not line:
                    break
                try:
                    receipt = operate(server, json.loads(line))
                except Exception as exc:
                    receipt = {"refused": str(exc)[:240]}
        finally:
            server.op_close()


if __name__ == "__main__":
    main()
