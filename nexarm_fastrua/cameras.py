"""RGB-D packets, calibration provenance and explicit metric frame conversion."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import struct
import time

import numpy as np
from PIL import Image

ROUTES = {"head": "/api/camera/realsense", "wrist": "/api/camera", "external": "/api/camera/external"}


def name(cam):
    cam = {"front": "head", "third": "external", "wrist_left": "wrist"}.get(cam, cam)
    if cam not in ROUTES:
        raise ValueError(f"Unknown camera {cam!r}; use head, wrist, external")
    return cam


def decode_depth(payload):
    if len(payload) < 4:
        raise ValueError("Truncated depth header")
    n, = struct.unpack_from("<I", payload)
    if not 0 < n <= 65536 or len(payload) < 4 + n:
        raise ValueError("Invalid depth header size")
    meta = json.loads(payload[4:4+n])
    w, h = int(meta["width"]), int(meta["height"])
    version = meta.get("version")
    if version not in (1, 2) or w <= 0 or h <= 0 or w*h > 4096*4096:
        raise ValueError("Unsupported depth packet")
    expected = 4 + n + w * h * 2 * version
    if len(payload) != expected:
        raise ValueError("Depth plane size mismatch")
    scale = float(meta["depth_scale_m"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid depth scale")
    raw = np.frombuffer(payload, dtype="<u2", count=w*h, offset=4+n).reshape(h, w)
    # Never use the hole-filled preview plane as metric evidence.
    depth = raw.astype(np.float32) * scale
    depth[raw == 0] = np.nan
    return depth, meta


def load_calibration(path, *, serial=None, resolution=None, max_error_mm=5):
    if not path:
        raise ValueError("No measured camera-to-base calibration; metric robot coordinates unavailable")
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    if cal.get("verified") is not True or cal.get("frame") != "camera_optical_to_nexarm_base":
        raise ValueError("Unverified or incompatible calibration frame")
    t = np.asarray(cal.get("T_base_camera"), dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous transform")
    r = t[:3, :3]
    if not np.allclose(r.T@r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1, atol=1e-5):
        raise ValueError("Calibration must be a rigid right-handed transform")
    for key in ("fit_rms_mm", "validation_max_mm"):
        val = cal.get(key)
        if not isinstance(val, (int, float)) or not np.isfinite(val) or not 0 <= val <= max_error_mm:
            raise ValueError(f"Calibration {key} missing or above {max_error_mm} mm")
    if cal.get("units") != "m" or cal.get("mount") != "fixed":
        raise ValueError("This backend requires a fixed D405 and metric calibration")
    if serial is not None and cal.get("serial") != serial:
        raise ValueError("D405 serial changed; recalibrate")
    if resolution is not None and cal.get("resolution") != list(resolution):
        raise ValueError("Camera resolution changed; recalibrate")
    if cal.get("fit_points", 0) < 6 or cal.get("validation_points", 0) < 3:
        raise ValueError("Calibration needs >=6 fit and >=3 independent validation points")
    return cal, t


@dataclass
class Frame:
    rgb: np.ndarray
    stamp: float
    depth: np.ndarray | None = None
    metadata: dict | None = None


class Cameras:
    def __init__(self, console, config):
        self.console, self.config = console, config
        self.cache = {}
        self.sequence = 0

    def invalidate(self):
        self.cache.clear()

    def capture(self, cam="head", *, refresh=False):
        cam = name(cam)
        if cam in self.cache and not refresh:
            frame = self.cache[cam]
            if time.monotonic() - frame.stamp > self.config.get("max_snapshot_age_s", 60):
                raise RuntimeError("Cached observation expired; call robot.look before measuring")
            return frame
        for _ in range(4):
            depth, meta = None, None
            if cam == "head":
                d = self.console.get("/api/depth")
                if d.status_code != 200:
                    raise RuntimeError("D405 depth is unavailable")
                depth, meta = decode_depth(d.content)
                ds = float(d.headers["X-Camera-Time"])
            r = self.console.get(ROUTES[cam])
            if r.status_code != 200 or not r.content:
                raise RuntimeError(f"Camera {cam} is unavailable")
            stamp = float(r.headers["X-Camera-Time"])
            self._fresh(stamp)
            rgb = np.asarray(Image.open(BytesIO(r.content)).convert("RGB"))
            if cam == "head":
                self._fresh(ds)
                if abs(ds - stamp) > self.config.get("max_rgb_depth_skew_s", .045):
                    continue
                if depth.shape != rgb.shape[:2]:
                    raise RuntimeError("RGB and depth dimensions do not match")
            frame = Frame(rgb, stamp, depth, meta)
            self.cache[cam] = frame
            self.sequence += 1
            return frame
        raise RuntimeError("Could not acquire synchronized D405 RGB and raw depth")

    def _fresh(self, stamp):
        age = time.monotonic() - stamp
        if not 0 <= age <= self.config.get("max_frame_age_s", .5):
            raise RuntimeError(f"Stale camera frame ({age:.3f}s); run the agent on the robot host")

    def calibration(self):
        f = self.capture("head")
        return load_calibration(self.config.get("calibration"), serial=f.metadata.get("serial"),
                                resolution=(f.rgb.shape[1], f.rgb.shape[0]),
                                max_error_mm=self.config.get("max_calibration_error_mm", 5))

    def view(self):
        from rua_harness.vision.cameras import Camera
        from rua_harness.vision.rgbd import DepthView
        f = self.capture("head")
        _, t = self.calibration()
        k = f.metadata["intrinsics"]
        matrix = [[k["fx"], 0, k["ppx"]], [0, k["fy"], k["ppy"]], [0, 0, 1]]
        c = Camera.from_cv("head", matrix, t, f.rgb.shape[1], f.rgb.shape[0])
        return DepthView("head", f.rgb, f.depth, c, np.zeros(f.depth.shape, dtype=bool),
                         step=self.sequence, frame_id=str(f.stamp))

    def views(self, cams):
        cams = ["head"] if cams is None or cams == "auto" else [cams] if isinstance(cams, str) else cams
        if any(name(c) != "head" for c in cams):
            raise ValueError("Only the fixed D405 head view has calibrated depth; RGB views are observational")
        return {"head": self.view()}
