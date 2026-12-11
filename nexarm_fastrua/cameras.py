"""RGB-D packets, calibration provenance and explicit metric frame conversion."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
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


def observation_cameras(config):
    cams=config.get('observation_cameras',list(ROUTES))
    if not isinstance(cams,list) or not cams or len(cams)>3:
        raise ValueError('observation_cameras must contain one to three camera names')
    result=[name(c) for c in cams]
    if len(set(result))!=len(result) or 'head' not in result:
        raise ValueError('Choose distinct observation cameras including the D405 head view')
    return result


@lru_cache(maxsize=4)
def _preview_colors(scale):
    # Same 50–750 mm colour scale for the live wall and recorded depth.
    value=1-np.clip((np.arange(65536,dtype=np.float32)*scale-.05)/.70,0,1)
    rgb=np.stack([np.clip(1.5-np.abs(4*value-c),0,1) for c in (3,2,1)],axis=-1)
    rgb[0]=0
    return (rgb*255).astype(np.uint8)


def depth_preview(payload):
    length=int.from_bytes(payload[:4],'little')
    meta=json.loads(payload[4:4+length])
    w,h=meta['width'],meta['height']
    raw=np.frombuffer(payload,dtype='<u2',count=w*h,offset=4+length).reshape(h,w)
    return _preview_colors(float(meta['depth_scale_m']))[raw]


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


def load_calibration(path, *, serial=None, resolution=None, max_error_mm=5, mount=None):
    if not path:
        raise ValueError("No measured camera-to-base calibration; metric robot coordinates unavailable")
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    if cal.get("verified") is not True or cal.get("frame") not in ("camera_optical_to_nexarm_base", "camera_optical_to_nexarm_mount"):
        raise ValueError("Unverified or incompatible calibration frame")
    wrist = cal.get("mount") == "wrist"
    if wrist != (cal.get("frame") == "camera_optical_to_nexarm_mount") or (mount is not None and cal.get("mount") != mount):
        raise ValueError("Camera mounting type changed or is inconsistent")
    t = np.asarray(cal.get("T_mount_camera" if wrist else "T_base_camera"), dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous transform")
    r = t[:3, :3]
    if not np.allclose(r.T@r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1, atol=1e-5):
        raise ValueError("Calibration must be a rigid right-handed transform")
    for key in ("fit_rms_mm", "validation_max_mm"):
        val = cal.get(key)
        if not isinstance(val, (int, float)) or not np.isfinite(val) or not 0 <= val <= max_error_mm:
            raise ValueError(f"Calibration {key} missing or above {max_error_mm} mm")
    if cal.get("units") != "m" or cal.get("mount") not in ("fixed", "wrist"):
        raise ValueError("Calibration must declare metric units and fixed/wrist mounting")
    if serial is not None and cal.get("serial") != serial:
        raise ValueError("D405 serial changed; recalibrate")
    if resolution is not None and cal.get("resolution") != list(resolution):
        raise ValueError("Camera resolution changed; recalibrate")
    if wrist:
        if cal.get("fit_poses",0) < 8 or cal.get("validation_poses",0) < 3 or cal.get("mount_link") not in ("link4","gripper_link","firmware_tcp"):
            raise ValueError("Wrist calibration requires >=8 fit poses, >=3 validation poses and a verified mounting link")
        if not 0 <= cal.get("validation_rotation_max_deg", float("inf")) <= 2:
            raise ValueError("Hand-eye rotation validation failed")
    elif cal.get("fit_points", 0) < 6 or cal.get("validation_points", 0) < 3:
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
        self.geometry=None
        if config.get("realsense_geometry"):
            from .realsense_geometry import FactoryGeometry
            self.geometry=FactoryGeometry(config["realsense_geometry"])

    def invalidate(self):
        self.cache.clear()

    def capture(self, cam="head", *, refresh=False, not_before=None):
        cam = name(cam)
        if cam in self.cache and not refresh and not_before is None:
            frame = self.cache[cam]
            if time.monotonic() - frame.stamp > self.config.get("max_snapshot_age_s", 60):
                raise RuntimeError("Cached observation expired; call robot.look before measuring")
            return frame
        wrist_mounted = cam == "head" and self.config.get("camera_mount") == "wrist"
        if not_before is not None:
            deadline, attempts = time.monotonic() + 5, 24
            query = f"?after={not_before}"
        else:
            deadline, attempts = (time.monotonic() + 3, 12) if wrist_mounted else (None, 4)
            query = ""
        retry_reason = "RGB 与深度帧时间未对齐"
        for _ in range(attempts):
            if deadline is not None and time.monotonic() >= deadline:
                break
            depth, meta = None, None
            before = None
            if wrist_mounted:
                before = self.console.state()
                if not self._pose_ready(before):
                    retry_reason = "腕部仍在运动或停稳中"
                    time.sleep(.1)
                    continue
                time.sleep(.12)
            if cam == "head":
                # Both packets are produced by the same D405 stream. Fetch the
                # large depth plane and its RGB frame in parallel so the next
                # camera update cannot split a pair during transfer.
                with ThreadPoolExecutor(max_workers=2) as requests:
                    depth_request = requests.submit(self.console.get, "/api/depth" + query)
                    r = self.console.get(ROUTES[cam] + query)
                    d = depth_request.result()
                if not_before is not None and (r.status_code == 204 or d.status_code == 204):
                    retry_reason = "仍在等待采集操作之后的 RGB 与深度帧"
                    time.sleep(.08)
                    continue
                if d.status_code != 200:
                    raise RuntimeError("D405 depth is unavailable")
                ds = float(d.headers["X-Camera-Time"])
            else:
                r = self.console.get(ROUTES[cam] + query)
                if not_before is not None and r.status_code == 204:
                    retry_reason = "仍在等待采集操作之后的 RGB 帧"
                    time.sleep(.08)
                    continue
            if r.status_code != 200 or not r.content:
                raise RuntimeError(f"Camera {cam} is unavailable")
            stamp = float(r.headers["X-Camera-Time"])
            try:
                self._fresh(stamp, not_before=not_before)
                if cam == "head":
                    self._fresh(ds, not_before=not_before)
            except RuntimeError as exc:
                retry_reason = str(exc)
                continue
            rgb = np.asarray(Image.open(BytesIO(r.content)).convert("RGB"))
            if cam == "head":
                if abs(ds - stamp) > self.config.get("max_rgb_depth_skew_s", .045):
                    retry_reason = "RGB 与深度帧时间未对齐"
                    continue
                depth, meta = decode_depth(d.content)
                if depth.shape != rgb.shape[:2]:
                    raise RuntimeError("RGB and depth dimensions do not match")
                if self.geometry is not None:
                    rgb,depth,meta=self.geometry.apply(rgb,depth,meta)
                else:
                    meta=dict(meta,rgb_depth_registered=False)
                if before is not None:
                    after = self.console.state()
                    if (not self._pose_ready(after)
                            or np.max(np.abs(np.asarray(after["angles"][:5])-np.asarray(before["angles"][:5]))) > .25):
                        retry_reason = "采集期间腕部仍有位移"
                        continue
                    # The wrist is stable at both encoder reads. The image must lie in
                    # that time bracket (within one feedback interval), not coincide
                    # with the later read after RGB/depth HTTP transfer and decoding.
                    skew = max(0.0, float(before["revision"])-min(stamp, ds),
                               max(stamp, ds)-float(after["revision"]))
                    if skew > .15:
                        retry_reason = "关节反馈与 RGB-D 帧时间未对齐"
                        continue
                    from .kinematic_pose import model_poses
                    poses, signature = model_poses(after, self.config["console_source"],getattr(self.console,"native",None))
                    meta = dict(meta, T_base_mounts=poses, kinematics_sha256=signature,
                                robot_feedback=after["feedback"], robot_sample_skew_s=skew,
                                robot_pose_bracket_s=float(after["revision"])-float(before["revision"]))
            frame = Frame(rgb, stamp, depth, meta)
            self.cache[cam] = frame
            self.sequence += 1
            return frame
        source = "D405 RGB-D" if cam == "head" else cam
        raise RuntimeError(f"{source} 重采失败：{retry_reason}")

    def _fresh(self, stamp, *, not_before=None):
        now = time.monotonic()
        if not_before is not None:
            if not not_before <= stamp <= now:
                raise RuntimeError("相机返回了采集操作之前的图像")
            return
        age = now - stamp
        if not 0 <= age <= self.config.get("max_frame_age_s", .5):
            raise RuntimeError(f"Stale camera frame ({age:.3f}s); run the agent on the robot host")

    @staticmethod
    def _pose_ready(state):
        if not state.get("connected") or state.get("hz",0)<=0:
            raise RuntimeError("无法采集腕部 RGB-D：六轴编码器反馈中断")
        angles = state.get("angles")
        if not isinstance(angles,list) or len(angles)!=6 or not np.isfinite(angles).all():
            raise RuntimeError("Actual wrist joint angles are unavailable")
        return not (state.get("moving") or state.get("settling"))

    def calibration(self, *, frame=None):
        f = self.capture("head") if frame is None else frame
        if not f.metadata.get("rgb_depth_registered"):
            raise ValueError("RGB/native depth are not registered; export this D405's factory geometry first")
        cal,t = load_calibration(self.config.get("calibration"), serial=f.metadata.get("serial"),
                                 resolution=(f.rgb.shape[1], f.rgb.shape[0]),
                                 max_error_mm=self.config.get("max_calibration_error_mm", 5),
                                 mount=self.config.get("camera_mount"))
        if cal["mount"] == "wrist":
            if cal.get("kinematics_sha256") != f.metadata.get("kinematics_sha256"):
                raise ValueError("Robot kinematic model changed or synchronized wrist pose is unavailable")
            if cal.get("geometry_sha256") != f.metadata.get("geometry_sha256"):
                raise ValueError("Camera rectification/alignment changed; redo hand-eye calibration")
            t = np.asarray(f.metadata["T_base_mounts"][cal["mount_link"]]) @ t
        return cal,t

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
            raise ValueError("Only the calibrated D405 head view has depth; other RGB views are observational")
        return {"head": self.view()}
