"""Short camera translations for a missed Lento grounding, in robot base metres."""
from __future__ import annotations

import re

import cv2
import numpy as np

from .lento_container import image_mask
from .lento_scene import SceneError
from .lento_workspace import outside


VIEW_COUNT = 5


def require_view(scene):
    if (scene.camera != "wrist" or scene.depth is None or scene.pose is None or not scene.k
            or "wrist" not in scene.images or scene.workspace is None or len(scene.tcp) != 3
            or not np.isfinite(scene.tcp).all() or not np.isfinite(scene.pose).all()
            or outside(scene.workspace, scene.tcp)):
        raise SceneError(scene.reason or "取景缺少已配准的腕部图像、实测位置或工作区，已停止")
    if (np.isfinite(scene.depth) & (scene.depth > 0)).mean() < .1:
        raise SceneError("取景时有效深度不足，已停止")


def direction(scene, query, box, receipt):
    """Use a crop only to centre the next view. It cannot supply a grasp or release point."""
    rgb, mask = image_mask(scene.images["wrist"])
    if mask is None or mask.shape != scene.depth.shape:
        return None
    if not box:
        if re.search(r"\bred\b|红", query, re.I):
            hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
            mask = (((hue <= 10) | (hue >= 170)) & (saturation > 85) & (value > 45)).astype(np.uint8)
        else:
            mask = None
    h, w = scene.depth.shape
    if mask is not None:
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        regions = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 300]
    else:
        regions = []
    if len(regions) == 1:
        u, v = centers[regions[0]]
    elif receipt.get("xy") and not box:
        u, v = np.asarray(receipt["xy"]) * [w-1, h-1] / 1000
    else:
        return None
    fx, fy, cx, cy = scene.k
    delta = scene.pose[:2, :2] @ [(u-cx)/fx, (v-cy)/fy]
    length = np.linalg.norm(delta)
    return delta/length if np.isfinite(length) and length > .075 else None


def lateral_clear(scene, goal, overhang):
    """Reject high scene points in the visible strip ahead of the gripper."""
    p = np.asarray(scene.tcp)
    delta = goal[:2]-p[:2]
    span = np.linalg.norm(delta)
    if span < .01:
        return False
    fx, fy, cx, cy = scene.k
    depth = scene.depth[::3, ::3]
    y, x = np.where(np.isfinite(depth) & (depth > .08) & (depth < 1.))
    rays = np.c_[(x*3-cx)/fx, (y*3-cy)/fy, np.ones(len(x))]
    points = scene.pose[:3,3] + (rays @ scene.pose[:3,:3].T)*depth[y,x,None]
    along = (points[:,:2]-p[:2]) @ (delta/span)
    cross = (points[:,:2]-p[:2]) @ np.array([-delta[1],delta[0]])/span
    ahead = (along > .018) & (along <= span+.045) & (np.abs(cross) < .045)
    if np.count_nonzero(ahead) < 25:
        return False
    return not np.any(points[ahead,2] >= p[2]-overhang-.025)


def view_goals(scene, index, query, box, receipt, visited, turns):
    """Replan from each actual stop, never from an unconfirmed nominal pose."""
    require_view(scene)
    start = np.asarray(scene.tcp, dtype=float)
    ceiling = min(.220, float(scene.workspace[1,2])-.010)
    jaw = next((t["receipt"] for t in reversed(turns)
                if t["receipt"].get("jaw") and t["receipt"].get("executed")), None)
    # Use the measured grasp height when transporting a part. A new task may
    # also begin with a load, so allow for overhang even without a prior close.
    overhang = .075
    if jaw and jaw["jaw"] == "close" and jaw.get("tcp_m"):
        overhang = max(overhang, jaw["tcp_m"][2]-scene.workspace[0,2]+.010)
    elif jaw and jaw["jaw"] == "open":
        overhang = .035
    minimum = max(.155, .100+overhang)
    candidates = []
    room = ceiling - start[2]
    if room >= .012:
        dz = min(.038, room)
        candidates.append(("抬高取景" if not index else "高位复看", start+[0,0,dz]))
        if dz >= .030:
            candidates.append(("小幅抬高", start+[0,0,dz/2]))
    if start[2] >= minimum:
        shifts = []
        aim = direction(scene, query, box, receipt)
        if aim is not None:
            shifts.append(("朝目标侧取景", aim*.036))
        inward = np.array([.180, 0.])-start[:2]
        distance = np.linalg.norm(inward)
        if distance >= .015:
            shifts.append(("回撤扩大视野", inward*min(1., .032/distance)))
        side = 1. if start[1] <= 0 else -1.
        shifts.extend([("侧移取景", [0., side*.030]), ("另一侧复看", [0., -side*.030])])
        side_goals = [(label, start+[*xy, 0.]) for label,xy in shifts]
        candidates = candidates+side_goals if index < 2 else side_goals+candidates
    for label, goal in candidates:
        if outside(scene.workspace, goal) or any(np.linalg.norm(goal-p) < .010 for p in visited):
            continue
        if goal[2] == start[2] and not lateral_clear(scene, goal, overhang):
            continue
        yield label, goal.round(5).tolist()
