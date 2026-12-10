"""Host tools behind upstream Fast-RUA's sandboxed robot proxy."""
from __future__ import annotations

import time
import numpy as np

from .cameras import name, observation_cameras
from .console import MotionRefused, vector
from . import enable_upstream

enable_upstream()
from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Mask, MaskList
from rua_harness.vision.rgbd import DepthScene, spot
from rua_harness.vision.sam3_client import Sam3Client
from rua_harness.vision import overlay

PUBLIC = {"state", "task", "look", "image", "camera", "find", "measure", "things", "to_world", "to_pixel",
          "goto", "gripper", "home", "wait"}


class NexArmHost:
    def __init__(self, console, cameras, config, instruction, *, attach=lambda *args: None):
        self.console, self.cameras, self.config = console, cameras, config
        self.instruction, self.attach = instruction, attach
        self.sam = Sam3Client(config["sam3_url"], timeout_s=120)
        self.scene = DepthScene(config["sam3_url"], cams=["head"], check_cam=name)
        self.scene.bind(cameras.views)
        self.mask_id = 0
        self.last_metric_stamp = None
        self.faulted = None

    def dispatch(self, tool, args, kwargs):
        if tool not in PUBLIC:
            raise CallFailed("RobotError", f"NexArm does not expose {tool}")
        if self.faulted and tool in ("goto", "gripper", "home"):
            raise CallFailed("NotExecuted", f"Episode locked after a tool failure: {self.faulted}")
        try:
            return getattr(self, tool)(*args, **kwargs)
        except MotionRefused as exc:
            self._trip(exc)
            raise CallFailed("NotExecuted", str(exc)) from exc
        except (ValueError, RuntimeError, TimeoutError) as exc:
            self._trip(exc)
            raise CallFailed("RobotError", str(exc)) from exc

    def _trip(self, exc):
        if self.console.allow_motion:
            self.faulted = str(exc)
            try:
                self.console.stop()
            except Exception:
                pass

    @staticmethod
    def arm_name(arm):
        if arm not in ("left", "nexarm"):
            raise ValueError("NexArm has one manipulator, exposed as arm='left'")

    def state(self):
        s = self.console.state()
        return {"robot": "NexArm", "arm": "left", "frame": "nexarm_base", "units": "m, degrees",
                "xyz": (vector(s["tcp"])/1000).tolist() if s.get("tcp") is not None else None,
                "joint_angles_deg": s.get("angles"), "power_ok": s.get("power_ok"),
                "voltage": s.get("voltage"), "motion_enabled": self.console.allow_motion,
                "moving": s.get("moving"), "motion_gates": self.console.gates(s)}

    def task(self):
        return {"instruction": self.instruction, "robot": "NexArm", "arm": "left", "units": "m",
                "calibration_file": self.config.get("calibration"), "workspace_m": self.config.get("workspace_m"),
                "read_only": not self.console.allow_motion,
                "observation_cameras": observation_cameras(self.config),
                "metric_camera": "head (D405 mounted on the wrist)",
                "limitations": ["5 arm joints plus gripper; arbitrary 6-DoF orientations unsupported",
                                "No force or grasp-contact sensor; success requires visual/physical verification",
                                "Only the calibrated D405 provides metric geometry; its pose follows the wrist",
                                "Controller geometry covers configured static obstacles, not all scene objects"]}

    def image(self, cam="head"):
        return self.cameras.capture(cam).rgb

    def look(self, cams="head", *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None):
        names = observation_cameras(self.config) if cams is None or cams == "all" else [cams] if isinstance(cams, str) else list(cams)
        if not names or len(names) > 3:
            raise ValueError("Choose one to three camera views")
        result = {}
        for cam in names:
            cam = name(cam)
            frame = self.cameras.capture(cam, refresh=True)
            outlines = []
            for mask in masks if isinstance(masks, (list, tuple)) else [masks] if masks is not None else []:
                if isinstance(mask, Mask) and mask.cam == cam:
                    outlines.append(mask)
            if outlines:
                # A mask belongs to its own frozen frame. Do not draw it on a later live image.
                raise ValueError("Mask overlay on refreshed frames is unsupported; use image and mask.pixels")
            if marks is not None or crop is not None or zoom is not None:
                raise ValueError("NexArm look currently supports grid and camera selection")
            rgb, _ = overlay.render(frame.rgb, cam=cam, grid=bool(grid))
            self.attach("look", rgb, f"NexArm {cam}: {note or ''}")
            result[cam] = {"stamp": frame.stamp, "metric_calibrated": cam == "head" and bool(self.config.get("calibration"))}
        return result

    def camera(self, cam="head"):
        cam = name(cam)
        f = self.cameras.capture(cam)
        result = {"camera": cam, "resolution": [f.rgb.shape[1], f.rgb.shape[0]], "stamp": f.stamp,
                  "optical_axes": "x right, y down, z forward", "metric_calibrated": False}
        if cam == "head":
            result.update(f.metadata)
            try:
                cal, _ = self.cameras.calibration()
                result.update(metric_calibrated=True, calibration=cal)
            except ValueError as exc:
                result["calibration_error"] = str(exc)
        return result

    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        cam = name(cam)
        if cam == "head" and self.config.get("calibration"):
            return self.scene.find(cam, text, at=at, points=points, labels=labels, box=box)
        f = self.cameras.capture(cam)
        found = self.sam.segment(f.rgb, text=text, points=[at] if at is not None else points,
                                 labels=labels, box=box, min_score=.25)
        result = MaskList()
        for item in found:
            self.mask_id += 1
            result.append(Mask(self.mask_id, cam, text or "point prompt", item.score, item.mask,
                               item.box, item.center, item.area, frame_id=str(f.stamp)))
        return result

    def measure(self, target, *, cams="auto"):
        self.cameras.calibration()
        if cams == "auto":
            cams = ["head"]
        result = self.scene.measure(target, cams=cams)
        self.last_metric_stamp = self.cameras.capture("head").stamp
        return result

    def things(self):
        return self.scene.things()

    def to_world(self, cam, xy, *, z=None, pair=None):
        if name(cam) != "head" or pair is not None:
            raise ValueError("Only calibrated D405 RGB-D backprojection is supported")
        result = spot(self.cameras.views(["head"]), "head", xy, z=z)
        self.last_metric_stamp = self.cameras.capture("head").stamp
        return result

    def to_pixel(self, xyz, cam="head"):
        if name(cam) != "head":
            raise ValueError("Only head has metric calibration")
        return self.cameras.view().camera.pixel(vector(xyz))

    def goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
             path="auto", dry_run=False, contact=False, gentle=False):
        self.arm_name(arm)
        if any(v is not None for v in (pitch, yaw, roll, grip)) or contact or path != "auto":
            raise MotionRefused("NexArm supports position-only goto preserving current orientation; no contact overrides")
        if xyz is not None and hasattr(xyz, "center"):
            xyz = xyz.center
        base = vector(self.console.state()["tcp"])/1000 if xyz is None else vector(xyz)
        target = base + (vector(by) if by is not None else 0)
        if dry_run or not self.console.allow_motion:
            return {"dry_run": True, "motion_executed": False, "plan": self.console.preview(target)}
        self.cameras.calibration()
        if self.last_metric_stamp is None or time.monotonic() - self.last_metric_stamp > self.config.get("max_observation_age_s", 5):
            raise MotionRefused("Re-observe and measure with D405 before live goto; metric evidence is stale")
        try:
            return self.console.move(target)
        finally:
            self.cameras.invalidate()
            self.last_metric_stamp = None

    def gripper(self, arm, opening):
        self.arm_name(arm)
        try:
            return self.console.gripper(opening)
        finally:
            self.cameras.invalidate()
            self.last_metric_stamp = None

    def home(self, arm="both"):
        raise MotionRefused("Autonomous return-home is disabled; use the inspected console park path")

    def wait(self, n):
        if type(n) is not int or not 1 <= n <= 200:
            raise ValueError("wait requires integer 1..200")
        time.sleep(n*.04)
        return {"waited_s": n*.04}

    def close(self):
        self.scene.close()
        self.sam.close()
