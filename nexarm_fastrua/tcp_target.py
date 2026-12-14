"""Identify one physical, flat ID 23 target in both views. Only D405 supplies metric data."""
import time

import cv2
import numpy as np

from .cameras import Cameras
from .console import MotionRefused
from .lento_jaws import jaw_centre, jaw_geometry


def marker(rgb, name):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    found = [] if ids is None else [p[0] for p, i in zip(corners, ids.ravel()) if i == 23]
    if len(found) != 1:
        raise MotionRefused(f"{name}需完整看见唯一一张 23 号标记，请检查遮挡、反光和取景")
    p = found[0]
    h, w = rgb.shape[:2]
    if (np.min(p) < 5 or np.max(p[:, 0]) >= w-5 or np.max(p[:, 1]) >= h-5
            or np.min(np.linalg.norm(np.roll(p, 1, axis=0)-p, axis=1)) < 18):
        raise MotionRefused(f"{name}标记过小或靠近画面边缘")
    return p


def deproject(frame, corners, transform):
    """Fit the observed paper plane from registered, unfilled depth and intersect rays."""
    k = frame.metadata["intrinsics"]
    centre = np.array([k["ppx"], k["ppy"]])
    focal = np.array([k["fx"], k["fy"]])
    depth = frame.depth
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
    v, u = np.nonzero((mask == 1) & (depth > .08) & (depth < .45))
    if len(u) < max(300, mask.sum() * .40):
        raise MotionRefused("23 号标记的有效配准深度不足")
    uv = np.column_stack((u, v))
    rays = np.column_stack(((uv-centre)/focal, np.ones(len(u))))
    xyz = rays * depth[v, u, None]
    keep = np.ones(len(xyz), bool)
    for _ in range(3):
        mid = xyz[keep].mean(axis=0)
        spread = xyz[keep] - mid
        normal = np.linalg.eigh(spread.T @ spread)[1][:, 0]
        error = np.abs((xyz-mid) @ normal)
        keep = error < .0025
        if keep.sum() < .80 * len(xyz):
            raise MotionRefused("标记深度不平整或被遮挡，请将纸张平贴在桌面")
    if abs((transform[:3, :3] @ normal)[2]) < .98:
        raise MotionRefused("标记面倾斜过大，请在水平工作台上固定")
    # Intersect each corner, then average in 3D (perspective does not preserve 2D midpoints).
    rays = np.column_stack(((corners-centre)/focal, np.ones(4)))
    den = rays @ normal
    if np.min(np.abs(den)) < .35:
        raise MotionRefused("腕部相机视角过斜")
    points = rays * ((mid @ normal)/den)[:, None]
    sides = np.linalg.norm(np.roll(points, 1, axis=0)-points, axis=1)
    diagonals = np.linalg.norm(points[:2]-points[2:], axis=1)
    if (not np.isfinite(points).all() or np.max(np.abs(sides-.060)) > .004
            or np.max(np.abs(diagonals-.060*np.sqrt(2))) > .005):
        raise MotionRefused("标记实测尺寸不符，请按 100% 比例打印，黑框外边长 60 mm")
    return points @ transform[:3, :3].T + transform[:3, 3]


class Target:
    def __init__(self, robot, click):
        self.robot = robot
        self.cameras = Cameras(robot, robot.config)
        self.geometry = jaw_geometry(robot)
        self.click = click
        self.external = None
        self.base = self.offset = None
        self.stamp = 0.

    def confirm_click(self):
        frame = self.cameras.capture("external", not_before=time.monotonic())
        p = marker(frame.rgb, "外部相机")
        h, w = frame.rgb.shape[:2]
        pixel = tuple(float(x) for x in self.click * [w, h])
        if cv2.pointPolygonTest(p, pixel, False) < 0:
            raise MotionRefused("点击位置不在 23 号标记内，请点击黑框内的中心区域")
        if self.external is not None and np.max(np.linalg.norm(self.external-p, axis=1)) > 4:
            raise MotionRefused("外部相机或标记发生移动，已终止自动标定")
        self.external = p

    def in_view(self, pose):
        camera = pose @ self.mount
        points = (self.corners-camera[:3, 3]) @ camera[:3, :3]
        if np.any(points[:, 2] < .08):
            return False
        k = self.k
        pixels = points[:, :2]/points[:, 2:] * [k["fx"], k["fy"]] + [k["ppx"], k["ppy"]]
        return bool(np.all(pixels > 12) and np.all(pixels < self.size-12))

    def measure(self):
        f = self.cameras.capture("head", not_before=time.monotonic())
        cal, transform = self.cameras.calibration(frame=f)
        if (cal.get("mount_link") != "firmware_tcp" or cal["mount"] != "wrist"
                or cal["kinematics_sha256"] != self.robot.native.signature or f.stamp <= self.stamp):
            raise MotionRefused("腕部相机标定、运动学或帧时间不匹配")
        self.stamp = f.stamp
        self.corners = deproject(f, marker(f.rgb, "腕部 D405"), transform)
        point = self.corners.mean(axis=0)
        self.size = np.array(f.rgb.shape[:2][::-1])
        self.k = f.metadata["intrinsics"]
        if not np.isfinite(point).all() or abs(point[2]-self.robot.config["table_z_m"]) > .012:
            raise MotionRefused("标记与实测桌面高度不符，请平贴在已标定桌面上")
        feedback = f.metadata["robot_feedback"]
        mount = np.asarray(cal["T_mount_camera"])
        self.mount = mount
        offset = jaw_centre(f.rgb, f.depth, f.metadata["intrinsics"], mount, self.geometry,
                            self.robot, feedback)/1000
        if not np.isfinite(offset).all() or np.linalg.norm(offset) > .04:
            raise MotionRefused("夹指实测偏移异常，无法规划标定")
        if self.base is not None and np.linalg.norm(point-self.base) > .005:
            raise MotionRefused("标记基座坐标变化超过 5 mm，已停止，请检查相机和标记固定情况")
        if self.offset is not None and np.linalg.norm(offset-self.offset) > .003:
            raise MotionRefused("夹指测量不一致，已停止，请检查开度和遮挡")
        pose = self.robot.native.pose({"feedback": feedback})
        return point, offset, pose, f
