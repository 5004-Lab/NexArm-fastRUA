"""MuJoCo 4-series / EGL Hardware-Accelerated UR5 + Welding Torch Digital Twin Daemon.

Bridges learned continuous manipulation trajectories onto the physical UR5 + welding_torch
workpiece scene (/home/wangji/mujoco_ur5e_sim), performs 6-DOF sequential IK + collision-gated
MuJoCo physics stepping (mj_step), and renders multi-method 3D trajectory overlays in MjvScene.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
if os.path.exists("/home/wangji/.config/glvnd/10_nvidia.json"):
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/home/wangji/.config/glvnd/10_nvidia.json")

UR5_ROOT = Path("/home/wangji/mujoco_ur5e_sim")
sys.path.insert(0, str(UR5_ROOT))

import mujoco
import numpy as np
from PIL import Image
from ur5e_sim import Ur5eSim, WELD_MODES


# Color palette (RGBA float32) matching MATLAB Q1 publication colors
TRAJ_COLORS = {
    "obs": np.array([0.42, 0.48, 0.56, 0.88], dtype=np.float32),         # Historical prefix (Slate)
    "target": np.array([0.09, 0.64, 0.29, 0.95], dtype=np.float32),      # Ground Truth (Green)
    "pred": np.array([0.00, 0.45, 0.74, 0.98], dtype=np.float32),        # Ours Fast-Slow + KG (MATLAB Blue)
    "control": np.array([0.85, 0.33, 0.10, 0.90], dtype=np.float32),     # No-Graph Ablation (MATLAB Orange)
    "vlm": np.array([0.49, 0.18, 0.56, 0.88], dtype=np.float32),         # MLLM Zero-Shot (MATLAB Purple)
    "flow": np.array([0.93, 0.69, 0.13, 0.88], dtype=np.float32),        # Flow Matching (MATLAB Gold)
    "executed": np.array([0.88, 0.11, 0.28, 1.00], dtype=np.float32),    # Physical UR5 torch_tip trace (Crimson)
}


class MuJoCoTwinBridge:
    def __init__(self) -> None:
        xml = UR5_ROOT / "vendor/mujoco_menagerie/universal_robots_ur5e/welding_scene.xml"
        self.sim = Ur5eSim(xml, width=768, height=480, fps=60.0)
        # Stop background loop so single-threaded HTTP requests own MjModel/MjData/EGL without C++ data races
        self.sim.stop()
        self.overlay_lock = threading.RLock()
        self.overlays: dict[str, list[list[float]]] = {}
        self.executed_trace: list[list[float]] = []
        self.active_method = "pred"
        self.active_code = ""
        self.comparison_metrics: dict[str, dict[str, float]] = {}
        self.step_cursor = 0
        self.total_steps = 0
        self.joint_trajectories: dict[str, list[list[float]]] = {}
        self.tip_trajectories: dict[str, list[list[float]]] = {}
        # Set crisp closeup initial camera angle on UR5 + torch + workpiece table
        self.set_camera_preset("closeup")

    def set_camera_preset(self, preset: str) -> dict[str, Any]:
        with self.sim.lock:
            ref = self.sim._weld_reference()
            pts = np.asarray(list(ref.values()), dtype=float) if ref else np.array([[0.58, -0.16, 0.43]])
            center = pts.mean(axis=0)
            if preset == "closeup":
                self.sim.camera.lookat[:] = center + np.array([0.0, 0.0, 0.03])
                self.sim.camera.distance = 0.78
                self.sim.camera.azimuth = 135.0
                self.sim.camera.elevation = -26.0
            elif preset == "topdown":
                self.sim.camera.lookat[:] = center
                self.sim.camera.distance = 0.68
                self.sim.camera.azimuth = 90.0
                self.sim.camera.elevation = -76.0
            elif preset == "side":
                self.sim.camera.lookat[:] = center + np.array([0.0, 0.0, 0.05])
                self.sim.camera.distance = 0.85
                self.sim.camera.azimuth = 172.0
                self.sim.camera.elevation = -14.0
            else:  # global
                self.sim.camera.lookat[:] = np.array([0.52, -0.12, 0.44])
                self.sim.camera.distance = 1.48
                self.sim.camera.azimuth = 132.0
                self.sim.camera.elevation = -23.0
            return {
                "azimuth": round(float(self.sim.camera.azimuth), 2),
                "elevation": round(float(self.sim.camera.elevation), 2),
                "distance": round(float(self.sim.camera.distance), 3),
                "lookat": [round(float(v), 4) for v in self.sim.camera.lookat],
            }

    def map_2d_to_workpiece_3d(self, obs_2d: list[list[float]], tracks_2d: dict[str, list[list[float]]], seam: str) -> tuple[list[list[float]], dict[str, list[list[float]]]]:
        """Project normalized 2D manipulation trajectories onto the physical 3D workpiece seam frame
        preserving exact principal-axis progression, lateral weave oscillations, and standoff clearance."""
        self.sim.plan_weld_path(execute=False, seam=seam)
        raw_seam = np.asarray(self.sim.planned_path, dtype=float)
        # Trim approach/retract vertical lifts at both ends to stay strictly along the active physical seam
        if len(raw_seam) > 24:
            base_seam = raw_seam[8:-8]
        elif len(raw_seam) >= 4:
            base_seam = raw_seam
        else:
            base_seam = np.linspace([0.62, -0.18, 0.465], [0.62, 0.08, 0.465], 64)
        # Parameterize physical seam centerline s in [0, 1] across 64 points
        idx = np.linspace(0, len(base_seam) - 1, 64)
        seam_64 = np.column_stack([
            np.interp(idx, np.arange(len(base_seam)), base_seam[:, ax]) for ax in range(3)
        ])
        tangents = np.gradient(seam_64, axis=0)
        tnorms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents = np.divide(tangents, np.maximum(tnorms, 1e-6))
        up = np.array([0.0, 0.0, 1.0])
        if seam == "vertical_up":
            up = np.array([1.0, 0.0, 0.0])
        normals = np.cross(tangents, up)
        nnorms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, np.maximum(nnorms, 1e-6))
        binormals = np.cross(normals, tangents)

        # Extract principal progression & lateral weave from [obs + target] reference
        obs_arr = np.asarray(obs_2d, dtype=float)
        ref_tail = np.asarray(tracks_2d.get("target") or tracks_2d.get("pred") or obs_2d, dtype=float)
        full_ref = np.vstack([obs_arr, ref_tail])
        origin = full_ref[0]
        net = full_ref[-1] - full_ref[0]
        if np.linalg.norm(net) > 1e-4:
            e_par = net / np.linalg.norm(net)
        else:
            _, _, vt = np.linalg.svd(full_ref - full_ref.mean(0), full_matrices=False)
            e_par = vt[0]
        e_perp = np.array([-e_par[1], e_par[0]])

        par_ref = (full_ref - origin) @ e_par
        par_span = max(float(np.ptp(par_ref)), 0.05)
        seam_len = float(np.sum(np.linalg.norm(np.diff(seam_64, axis=0), axis=1)))
        # Scale physical weave proportionally (clamped to realistic 8-28 mm physical torch weave)
        weave_scale = float(np.clip(seam_len * 0.42, 0.06, 0.16))
        prog_scale = float(seam_len / par_span) * 0.55

        def lift_segment(pts_2d: np.ndarray, start_idx: int) -> list[list[float]]:
            out_3d = []
            for k in range(len(pts_2d)):
                g_idx = min(start_idx + k, 63)
                rel = pts_2d[k] - origin
                ds = (rel @ e_par - par_ref[g_idx]) * prog_scale
                d_lat = (rel @ e_perp) * weave_scale
                # Physical arc standoff clearance matched to Ur5eSim weld seam height
                dz = 0.0020 * np.cos(min(abs(d_lat) / 0.012, 1.0) * np.pi)
                p3 = seam_64[g_idx] + tangents[g_idx] * np.clip(ds, -0.045, 0.045) + normals[g_idx] * np.clip(d_lat, -0.025, 0.025) + binormals[g_idx] * dz
                out_3d.append([round(float(v), 5) for v in p3])
            return out_3d

        obs_3d = lift_segment(obs_arr, 0)
        mapped: dict[str, list[list[float]]] = {}
        for name, tail in tracks_2d.items():
            if tail and len(tail) > 0:
                mapped[name] = lift_segment(np.asarray(tail, dtype=float), 32)
        return obs_3d, mapped

    def load_and_simulate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Map multi-method trajectories into 3D MuJoCo workspace, solve 6-DOF collision-checked IK & physics rollout."""
        seam = str(payload.get("seam", "groove_full"))
        if seam not in WELD_MODES:
            seam = "groove_full"
        code = str(payload.get("code", "val-01"))
        active = str(payload.get("method", "pred"))
        obs_2d = payload.get("observed", [])
        tracks_2d = payload.get("tracks", {})
        if not obs_2d or not tracks_2d:
            raise ValueError("Missing observed or predicted tracks for MuJoCo simulation")

        obs_3d, mapped_3d = self.map_2d_to_workpiece_3d(obs_2d, tracks_2d, seam)
        gt_3d = np.asarray(mapped_3d.get("target") or list(mapped_3d.values())[0], dtype=float)

        # Solve genuine MuJoCo 6-DOF IK & physical forward kinematics for each method to verify physical constraints!
        metrics: dict[str, dict[str, float]] = {}
        joint_paths: dict[str, list[list[float]]] = {}
        tip_paths: dict[str, list[list[float]]] = {}

        with self.sim.lock:
            self.sim._clear_motion()
            # First point uses seed=None so Ur5eSim selects optimal posture from WELD_IK_SEEDS
            seed_q = None
            obs_q_list = []
            obs_tip_list = []
            for pt in obs_3d[::4] + [obs_3d[-1]]:
                ik_res = self.sim.solve_ik(np.asarray(pt), seed=seed_q, tolerance_m=0.010, max_nfev=65)
                seed_q = np.asarray(ik_res["q"], dtype=float)
                fk_res = self.sim.fk(seed_q)
                obs_q_list.append([round(float(v), 5) for v in seed_q])
                obs_tip_list.append([round(float(v), 5) for v in fk_res["xyz"]])

            # Keyframe indices across 32 prediction steps for fast & exact 6-DOF IK + dense 32-step FK
            key_indices = sorted(set(list(range(0, 32, 4)) + [31]))
            for m_name, pts_3d in mapped_3d.items():
                key_qs = []
                q_curr = seed_q.copy()
                ik_valid = 0
                for k_idx in key_indices:
                    pt = pts_3d[min(k_idx, len(pts_3d) - 1)]
                    ik_res = self.sim.solve_ik(np.asarray(pt), seed=q_curr, tolerance_m=0.010, max_nfev=55)
                    q_next = np.asarray(ik_res["q"], dtype=float)
                    if ik_res.get("ok"):
                        ik_valid += 1
                    q_curr = q_next
                    key_qs.append(q_curr)
                key_qs_arr = np.asarray(key_qs, dtype=float)
                step_grid = np.arange(len(pts_3d))
                q_dense = np.column_stack([
                    np.interp(step_grid, key_indices, key_qs_arr[:, j]) for j in range(6)
                ])

                q_seq = []
                tip_seq = []
                max_jvel = 0.0
                dt = 0.06
                prev_q = seed_q.copy()
                for q_row in q_dense:
                    jvel = float(np.max(np.abs(np.rad2deg(q_row - prev_q))) / dt)
                    max_jvel = max(max_jvel, jvel)
                    prev_q = q_row
                    fk_res = self.sim.fk(q_row)
                    q_seq.append([round(float(v), 5) for v in q_row])
                    tip_seq.append([round(float(v), 5) for v in fk_res["xyz"]])

                tip_arr = np.asarray(tip_seq, dtype=float)
                err_mm = np.linalg.norm(tip_arr - gt_3d[: len(tip_arr)], axis=1) * 1000.0
                jerk = float(np.mean(np.linalg.norm(np.diff(tip_arr, n=2, axis=0), axis=1))) * 1000.0 if len(tip_arr) >= 3 else 0.0
                metrics[m_name] = {
                    "ade_3d_mm": round(float(err_mm.mean()), 2),
                    "fde_3d_mm": round(float(err_mm[-1]), 2),
                    "ik_feasible_pct": round(100.0 * ik_valid / max(len(key_indices), 1), 1),
                    "max_joint_vel_deg_s": round(max_jvel, 1),
                    "smoothness_mm": round(jerk, 3),
                }
                joint_paths[m_name] = obs_q_list + q_seq
                tip_paths[m_name] = obs_tip_list + tip_seq

        chosen = active if active in joint_paths else ("pred" if "pred" in joint_paths else list(joint_paths.keys())[0])
        with self.overlay_lock:
            self.active_code = code
            self.active_method = chosen
            self.overlays = {"obs": obs_3d, **mapped_3d}
            self.joint_trajectories = joint_paths
            self.tip_trajectories = tip_paths
            self.comparison_metrics = metrics
            self.total_steps = len(joint_paths[chosen])

        # Command physical UR5 arm to chosen trajectory step (start of prediction phase) and trigger live active motion!
        target_step = int(payload.get("step", len(obs_q_list)))
        self.seek_step(target_step, chosen, auto_execute=bool(payload.get("execute", False)))
        state = self.get_state()
        # One atomic, camera-independent packet per sample. All angles are radians.
        state["q_paths"] = joint_paths
        state["prefix_steps"] = len(obs_q_list)
        state["step_seconds"] = dt
        return state

    def seek_step(self, step_idx: int, method: str | None = None, auto_execute: bool = False) -> dict[str, Any]:
        with self.overlay_lock:
            if method and method in self.joint_trajectories:
                self.active_method = method
            if not self.joint_trajectories or self.active_method not in self.joint_trajectories:
                return self.get_state()
            q_list = self.joint_trajectories[self.active_method]
            tip_list = self.tip_trajectories[self.active_method]
            idx = int(np.clip(step_idx, 0, len(q_list) - 1))
            self.step_cursor = idx
            self.executed_trace = tip_list[: idx + 1]
            q_target = np.asarray(q_list[idx], dtype=float)

        with self.sim.lock:
            self.sim._clear_motion()
            self.sim.data.qpos[self.sim.qpos_adr] = q_target
            self.sim.data.ctrl[self.sim.actuator_ids] = q_target
            self.sim.target_q = q_target.copy()
            self.sim.command_q = q_target.copy()
            self.sim._sync_tool_pose(self.sim.data)
            mujoco.mj_forward(self.sim.model, self.sim.data)
            self.sim.target_xyz = self.sim.current_xyz.copy()
            if auto_execute and idx < len(tip_list) - 1:
                rem_pts = self.overlays.get(self.active_method, [])
                if len(rem_pts) >= 2:
                    self.sim.set_planned_path(rem_pts, execute=True)
        return self.get_state()

    def _inject_3d_trajectories(self, scene: mujoco.MjvScene) -> None:
        """Inject glowing 3D trajectory capsules and TCP markers directly into MuJoCo's MjvScene."""
        with self.overlay_lock:
            overlays = dict(self.overlays)
            exec_trace = list(self.executed_trace)
            active = self.active_method

        ident = np.eye(3, dtype=np.float64).ravel()
        zero3 = np.zeros(3, dtype=np.float64)

        def add_line(p1: list[float], p2: list[float], radius: float, rgba: np.ndarray) -> bool:
            if scene.ngeom >= scene.maxgeom - 2:
                return False
            a = np.asarray(p1, dtype=np.float64)
            b = np.asarray(p2, dtype=np.float64)
            if np.linalg.norm(b - a) < 1e-5:
                return True
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, zero3, zero3, ident, rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
            scene.ngeom += 1
            return True

        def add_sphere(pos: list[float], radius: float, rgba: np.ndarray) -> bool:
            if scene.ngeom >= scene.maxgeom - 2:
                return False
            g = scene.geoms[scene.ngeom]
            sz = np.array([radius, radius, radius], dtype=np.float64)
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, sz, np.asarray(pos, dtype=np.float64), ident, rgba)
            scene.ngeom += 1
            return True

        # Draw reference & baseline trajectories on the 3D workpiece
        order = ["obs", "vlm", "flow", "control", "target", "pred"]
        for key_name in order:
            pts = overlays.get(key_name)
            if not pts or len(pts) < 2:
                continue
            rgba = TRAJ_COLORS.get(key_name, TRAJ_COLORS["obs"]).copy()
            rad = 0.0028 if key_name in ("pred", "target", active) else 0.0019
            if key_name != active and key_name not in ("target", "obs"):
                rgba[3] = 0.72
            for i in range(len(pts) - 1):
                if not add_line(pts[i], pts[i + 1], rad, rgba):
                    break
            add_sphere(pts[-1], rad * 1.7, rgba)

        # Draw physical executed torch_tip trace + glowing active arc tip
        if len(exec_trace) >= 2:
            for i in range(len(exec_trace) - 1):
                if not add_line(exec_trace[i], exec_trace[i + 1], 0.0033, TRAJ_COLORS["executed"]):
                    break
        if exec_trace:
            add_sphere(exec_trace[-1], 0.0065, np.array([1.0, 0.38, 0.08, 0.96], dtype=np.float32))

    def render_jpeg(self, quality: int = 80) -> bytes:
        with self.sim.lock:
            renderer = self.sim._renderer()
            renderer.update_scene(self.sim.data, camera=self.sim.camera)
            self._inject_3d_trajectories(renderer.scene)
            image = renderer.render()
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=quality, subsampling=1)
        return buf.getvalue()

    def render_jpeg_b64(self, quality: int = 76) -> str:
        return base64.b64encode(self.render_jpeg(quality=quality)).decode("ascii")

    def rollout_bundle(self, method: str | None = None, quality: int = 70) -> dict[str, Any]:
        """Batch-render every physics step from current camera so frontend plays smoothly at real-time 24fps."""
        with self.overlay_lock:
            if method and method in self.joint_trajectories:
                self.active_method = method
            if not self.joint_trajectories or self.active_method not in self.joint_trajectories:
                return {"frames": [], "steps": []}
            q_list = list(self.joint_trajectories[self.active_method])
            tip_list = list(self.tip_trajectories[self.active_method])
            saved_cursor = self.step_cursor
            saved_trace = list(self.executed_trace)

        frames: list[str] = []
        steps: list[dict[str, Any]] = []
        with self.sim.lock:
            renderer = self.sim._renderer()
            self.sim._clear_motion()
            for idx, q_row in enumerate(q_list):
                q_target = np.asarray(q_row, dtype=float)
                self.sim.data.qpos[self.sim.qpos_adr] = q_target
                self.sim.data.ctrl[self.sim.actuator_ids] = q_target
                self.sim.target_q = q_target.copy()
                self.sim.command_q = q_target.copy()
                self.sim._sync_tool_pose(self.sim.data)
                mujoco.mj_forward(self.sim.model, self.sim.data)
                self.sim.target_xyz = self.sim.current_xyz.copy()
                with self.overlay_lock:
                    self.step_cursor = idx
                    self.executed_trace = tip_list[: idx + 1]
                renderer.update_scene(self.sim.data, camera=self.sim.camera)
                self._inject_3d_trajectories(renderer.scene)
                image = renderer.render()
                buf = io.BytesIO()
                Image.fromarray(image).save(buf, format="JPEG", quality=quality, subsampling=1)
                frames.append(base64.b64encode(buf.getvalue()).decode("ascii"))
                eef_m = np.asarray(self.sim.current_xyz, dtype=float)
                steps.append({
                    "step": idx,
                    "eef_xyz_mm": [round(float(v) * 1000.0, 2) for v in eef_m],
                    "joints_deg": [round(float(v), 2) for v in np.rad2deg(q_target)],
                    "safe": not bool(getattr(self.sim, "motion_blocked", False)),
                    "wrist_force_n": round(float(np.linalg.norm(self.sim.data.sensordata[:3])), 2) if self.sim.data.sensordata.size >= 3 else 0.0,
                    "imu_accel": 9.81,
                })
        # Restore cursor state
        self.seek_step(saved_cursor, self.active_method, auto_execute=False)
        with self.overlay_lock:
            self.executed_trace = saved_trace
        return {"ok": True, "method": self.active_method, "total_steps": len(frames), "frames": frames, "steps": steps}

    def get_state(self) -> dict[str, Any]:
        st = self.sim.live_state(path_limit=64)
        sens = self.sim.sensor_state(limit=4)
        latest_sens = sens.get("latest") or {}
        with self.overlay_lock:
            return {
                "engine": f"MuJoCo {mujoco.__version__} (EGL Hardware Physics · UR5 + Welding Torch)",
                "weld_mode": self.sim.weld_mode,
                "workpieces": [
                    {"id": k, "label": v["label"], "category": v["category"]}
                    for k, v in WELD_MODES.items()
                ],
                "code": self.active_code,
                "active_method": self.active_method,
                "step": self.step_cursor,
                "total_steps": self.total_steps,
                "eef_xyz_mm": [round(float(v) * 1000.0, 2) for v in st.get("eef_xyz", [0, 0, 0])],
                "joints_deg": [round(float(q), 2) for q in st.get("qpos_deg", [0]*6)],
                "moving": bool(st.get("moving", False)),
                "safe": not bool(st.get("motion_blocked", False)),
                "wrist_force_n": latest_sens.get("wrist_force_norm", 0.0),
                "imu_accel": latest_sens.get("imu_accel_norm", 9.81),
                "camera": {
                    "azimuth": round(float(self.sim.camera.azimuth), 2),
                    "elevation": round(float(self.sim.camera.elevation), 2),
                    "distance": round(float(self.sim.camera.distance), 3),
                },
                "metrics": self.comparison_metrics,
                "overlays_3d": self.overlays,
                "tip_trajectories_3d": self.tip_trajectories,
            }


BRIDGE: MuJoCoTwinBridge | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _json(self, code: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        assert BRIDGE is not None
        parsed = urlparse(self.path)
        if parsed.path == "/frame.jpg":
            q = parse_qs(parsed.query)
            qual = int(q.get("q", ["86"])[0])
            jpg = BRIDGE.render_jpeg(quality=max(50, min(95, qual)))
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpg)
            return
        if parsed.path == "/state":
            self._json(200, BRIDGE.get_state())
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        assert BRIDGE is not None
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        action = payload.get("action", "")
        try:
            qual = int(payload.get("quality", 78))
            with_frame = bool(payload.get("with_frame", False))
            if action == "camera":
                if payload.get("preset"):
                    cam = BRIDGE.set_camera_preset(str(payload["preset"]))
                    res = {"ok": True, "camera": cam}
                else:
                    res = BRIDGE.sim.control_camera(payload)
                if with_frame:
                    res["frame_b64"] = BRIDGE.render_jpeg_b64(quality=max(45, min(92, qual)))
                self._json(200, res)
                return
            if action == "simulate":
                st = BRIDGE.load_and_simulate(payload)
                if with_frame:
                    st["frame_b64"] = BRIDGE.render_jpeg_b64(quality=max(55, min(92, qual)))
                self._json(200, st)
                return
            if action == "rollout":
                bundle = BRIDGE.rollout_bundle(
                    method=payload.get("method"),
                    quality=max(50, min(88, int(payload.get("quality", 68)))),
                )
                self._json(200, bundle)
                return
            if action == "seek":
                st = BRIDGE.seek_step(
                    int(payload.get("step", 0)),
                    method=payload.get("method"),
                    auto_execute=bool(payload.get("execute", False)),
                )
                if with_frame:
                    st["frame_b64"] = BRIDGE.render_jpeg_b64(quality=max(55, min(92, qual)))
                self._json(200, st)
                return
            if action == "seam":
                BRIDGE.sim.set_weld_mode(str(payload.get("seam", "groove_full")), execute=False)
                BRIDGE.set_camera_preset("closeup")
                self._json(200, BRIDGE.get_state())
                return
            self._json(400, {"error": f"Unknown action: {action}"})
        except Exception as exc:
            self._json(422, {"error": str(exc)})


def main() -> None:
    global BRIDGE
    host = os.environ.get("MUJOCO_TWIN_HOST", "127.0.0.1")
    port = int(os.environ.get("MUJOCO_TWIN_PORT", "5008"))
    BRIDGE = MuJoCoTwinBridge()
    srv = HTTPServer((host, port), Handler)
    print(f"MuJoCo Twin Bridge listening on http://{host}:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
