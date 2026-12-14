"""D405 jaw measurement in the tool frame, using registered raw depth only."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .console import MotionRefused


def jaw_geometry(robot):
    """Get the two front pad surfaces relative to the configured tool point in mm."""
    root = Path(robot.config["console_source"]) / "public/model"
    tree = ET.parse(root / "nexarm.urdf")
    tool = np.asarray(robot.vendor_model.TOOL, float)
    offsets = []
    for side in ("left", "right"):
        joint = tree.find(f"./joint[@name='{side}_jaw_joint']")
        if (joint is None or joint.find("parent").get("link") != "gripper_link"
                or joint.find("axis").get("xyz").split() != ["0", "1", "0"]
                or np.any(np.fromstring(joint.find("origin").get("rpy"), sep=" "))):
            raise MotionRefused("当前夹指结构不支持自动核验")
        origin = np.fromstring(joint.find("origin").get("xyz"), sep=" ") * 1000
        data = (root / f"meshes/{side}_jaw_link.STL").read_bytes()
        triangles = np.frombuffer(data, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")],
                                  offset=84)
        vertices = triangles["v"].reshape(-1, 3).astype(float) * 1000 + origin - tool
        front = vertices[:, 0].max()
        pad = vertices[vertices[:, 0] >= front - 2.5]
        width = np.ptp(pad[:, 1])
        thickness = np.ptp(pad[:, 2])
        if not (4 <= width <= 10 and 24 <= thickness <= 30 and abs(front) < 3):
            raise MotionRefused("夹指模型尺寸与现场型号不匹配")
        offsets.append([front, (pad[:, 1].max()+pad[:, 1].min())/2, pad[:, 2].max()])
    if abs(sum(p[1] for p in offsets)) > 1:
        raise MotionRefused("左右夹指模型不对称")
    return np.mean(offsets, axis=0), offsets[0][1] - offsets[1][1]


def _face_frame(points):
    """Fit the visible pad plane, retaining its translation from the tool origin."""
    # Both open fingers can be coplanar while several mm apart in camera/tool Z.
    # Trim background and vertical pad walls before estimating the normal.
    subset = points[::max(1, len(points)//3000)]
    xy1 = np.column_stack((subset[:, :2], np.ones(len(subset))))
    z = subset[:, 2]
    mask = np.ones(len(z), dtype=bool)
    for _ in range(5):
        coeff, _, rank, _ = np.linalg.lstsq(xy1[mask], z[mask], rcond=None)
        if rank < 3:
            raise MotionRefused("夹指表面有效覆盖不足")
        residual = np.abs(z - xy1 @ coeff)
        mask = residual <= np.percentile(residual, 70)
    normal = np.array([-coeff[0], -coeff[1], 1.])
    normal /= np.linalg.norm(normal)
    if normal[2] < math.cos(math.radians(12)):
        raise MotionRefused("夹指表面倾角异常，无法确定前缘")
    forward = np.array([1., 0., 0.]) - normal[0] * normal
    forward /= np.linalg.norm(forward)
    basis = np.column_stack((forward, np.cross(normal, forward), normal))
    aligned = points @ basis
    plane = np.median(subset[mask] @ normal)
    return aligned[np.abs(aligned[:, 2] - plane) < 1.5], basis


def jaw_centre(rgb, depth, k, mount, geometry, robot, feedback):
    """Measure both distal lips. Neither target TCP nor a projected TCP pixel seeds the fit."""
    offset, span = geometry
    # Use the model only to reject one-sided occlusions, never to fill a missing lip.
    model = robot.vendor_model
    positions = np.asarray(feedback)[:, 0]
    links = model.transforms(positions)
    axis = links["gripper_link"][1][:, 1]
    rest = model.transforms(model.ZERO)
    for side, sign in (("left_jaw_link", 1), ("right_jaw_link", -1)):
        current_y = (links[side][0]-links["gripper_link"][0]) @ axis
        rest_y = (rest[side][0]-rest["gripper_link"][0]) @ rest["gripper_link"][1][:, 1]
        span += sign * (current_y-rest_y)
    if not math.isfinite(span):
        raise MotionRefused("夹指几何数据无效")
    if depth is None or depth.shape != rgb.shape[:2] or rgb.shape[2] != 3:
        raise MotionRefused("缺少腕部配准深度")
    mask = (depth > .04) & (depth < .12) & (rgb.max(axis=2) < 100)
    v, u = np.nonzero(mask)
    rays = np.column_stack(((u-k["ppx"])/k["fx"], (v-k["ppy"])/k["fy"], np.ones(len(u))))
    xyz = (rays * depth[v, u, None] @ mount[:3, :3].T + mount[:3, 3]) * 1000
    support = ((np.abs(xyz[:, 0]) < 40) & (np.abs(xyz[:, 1]) < 55)
               & (np.abs(xyz[:, 2]) < 35))
    points = xyz[support]
    if len(points) < 350:
        raise MotionRefused("两侧夹指的原始深度不足")
    face, basis = _face_frame(points)
    if len(face) < 320 or np.ptp(face[:, 0]) < 8:
        raise MotionRefused("未识别出稳定的夹指表面")
    front = np.percentile(face[:, 0], 99.6)
    pad = face[(face[:, 0] > front-2.6) & (face[:, 0] < front+1)]
    if len(pad) < 65:
        raise MotionRefused("两侧夹指前缘深度不完整")
    pad = pad[np.argsort(pad[:, 1])]
    groups = [g for g in np.split(pad, np.flatnonzero(np.diff(pad[:, 1]) > 1.6)+1) if len(g) >= 25]
    # Touching jaws form a single wide lip. Never interpret one visible open finger as a pair.
    if len(groups) == 1 and span <= 17:
        single = groups[0]
        lo, hi = np.percentile(single[:, 1], [2, 98])
        if not 10 <= hi-lo <= 17:
            raise MotionRefused("闭合夹指前缘不完整或被遮挡")
        groups = [single[single[:, 1] < (lo+hi)/2], single[single[:, 1] >= (lo+hi)/2]]
    if len(groups) != 2:
        raise MotionRefused("无法同时识别两侧夹指前缘")
    tips = []
    for g in groups:
        lo, hi = np.percentile(g[:, 1], [2, 98])
        centre = (lo+hi)/2
        strip = face[(np.abs(face[:, 1]-centre) <= 3.6) & (face[:, 0] < front-3)
                     & (face[:, 0] > front-13)]
        if (len(g) < 25 or not 3.0 <= hi-lo <= 10 or len(strip) < 60
                or np.ptp(strip[:, 0]) < 4 or np.std(g[:, 2]) > .85):
            raise MotionRefused("夹指轮廓、深度或表面连续性不足")
        tips.append([np.percentile(g[:, 0], 96), centre, np.median(g[:, 2])])
    delta = np.subtract(tips[1], tips[0])
    if (abs(delta[0]) > 2 or abs(delta[2]) > 1.5 or not 4 <= delta[1] <= 75
            or abs(delta[1] - max(6., span)) > 12):
        raise MotionRefused("左右夹指深度、前缘或开度不一致")
    # Both jaws translate oppositely in Y. Their midpoint cancels the opening.
    centre = basis @ (np.mean(tips, axis=0) - offset)
    if not math.isfinite(float(np.linalg.norm(centre))):
        raise MotionRefused("夹持中心坐标无效")
    return centre
