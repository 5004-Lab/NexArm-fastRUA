"""Visual and contact evidence for the workbench's red block pick and place."""
import base64
import re

import cv2
import numpy as np

from .lento_scene import SceneError
from .lento_workspace import outside


def red_task(task):
    return bool(re.search(r"红色?(?:的)?[^，。]{0,6}(?:积木|木块|方块|圆柱)|\bred\b.{0,28}\b(?:block|cube|cylinder|puck)\b",
                          task, re.I) and re.search(r"抓|夹|放|拿|搬|移入|pick|place|put|grasp|lift", task, re.I))


def red_blob(scene, camera):
    if camera not in scene.images:
        return None
    image = cv2.imdecode(np.frombuffer(base64.b64decode(scene.images[camera]), np.uint8),
                         cv2.IMREAD_COLOR)
    if image is None:
        return None
    h,s,v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    mask = (((h <= 8) | (h >= 172)) & (s >= 85) & (v >= 45)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [i for i in range(1,count) if stats[i,4] >= 150 and min(stats[i,2:4]) >= 10]
    if len(candidates) != 1:
        return None
    return labels == candidates[0]


def red_top(scene):
    """Measure a horizontal top patch, excluding the tabletop, side wall and shadow."""
    if scene.depth is None or not scene.k or scene.pose is None or scene.workspace is None:
        return None
    mask = red_blob(scene, "wrist")
    if mask is None or mask.shape != scene.depth.shape:
        return None
    inside = cv2.erode(mask.astype(np.uint8), np.ones((5,5),np.uint8)) > 0
    y,x = np.where(inside & np.isfinite(scene.depth) & (scene.depth > .04) & (scene.depth < 1.))
    if len(x) < 75:
        return None
    fx,fy,cx,cy = scene.k
    rays = np.c_[(x-cx)/fx,(y-cy)/fy,np.ones(len(x))]
    points = scene.pose[:3,3] + (rays @ scene.pose[:3,:3].T)*scene.depth[y,x,None]
    high = np.percentile(points[:,2], 90)
    cap = np.abs(points[:,2]-high) <= .004
    if cap.sum() < max(60, .15*len(x)) or high < scene.workspace[0,2]+.018:
        return None
    patch = points[cap]
    lo,hi = np.percentile(patch[:,:2], (3,97), axis=0)
    span = hi-lo
    if min(span) < .012 or max(span) > .08 or max(span) > 1.85*min(span):
        return None
    center = np.r_[(lo+hi)/2, np.median(patch[:,2])]
    offsets = patch[:,:2] - center[:2]
    nearest = int(np.argmin(np.linalg.norm(offsets,axis=1)))
    if np.linalg.norm(offsets[nearest]) > .003:
        return None
    u,v = int(x[cap][nearest]), int(y[cap][nearest])
    h,w = mask.shape
    if min(u,v,w-1-u,h-1-v) < 5:
        return None
    return {"xyz_m":center.round(5).tolist(), "pixel":[u,v],
            "xy":[round(1000*u/(w-1)),round(1000*v/(h-1))],
            "depth_m":round(float(scene.depth[v,u]),5), "top_samples":int(cap.sum()),
            "span_m":span.round(5).tolist(), "selection":"红色积木顶面多点测量"}


def refine_red(scene, receipt):
    # Never retain a model pixel or XYZ as a fallback after the surface check fails.
    result = {key:receipt[key] for key in ("query","pointing","camera","engine") if key in receipt}
    surface = red_top(scene)
    if surface is None:
        return dict(result, error="红色积木顶面深度或轮廓不完整，需要重新取景", needs_view=True)
    return {**result, **surface}


def external_bottom(scene):
    mask = red_blob(scene,"external")
    if mask is None:
        raise SceneError("外部相机无法唯一确认红色积木，已停止")
    y,x = np.where(mask)
    return np.array([np.median(x),np.percentile(y,97)])


def target_in_jaws(scene, surface):
    mask = red_blob(scene, "wrist")
    if mask is None or scene.pose is None or not scene.k:
        return False
    p = scene.pose[:3,:3].T @ (surface-scene.pose[:3,3])
    if p[2] <= 0:
        return False
    fx,fy,cx,cy = scene.k
    u,v = np.rint([fx*p[0]/p[2]+cx,fy*p[1]/p[2]+cy]).astype(int)
    h,w = mask.shape
    return (5 <= u < w-5 and 5 <= v < h-5 and mask[v-5:v+6,u-5:u+6].mean() > .85)


class RedPick:
    """Each real task owns its target, approach, proof lift and release evidence."""
    def __init__(self):
        self.stage = "locate"
        self.top = self.grasp_tcp = self.bottom = self.jaw_angle = None
        self.aligned = False

    def grounded(self, result):
        if self.stage in ("locate","approach") and result.get("top_samples"):
            self.top = np.array(result["xyz_m"])
            self.stage = "approach"
            self.aligned = False

    def prompt(self):
        data = {"stage":self.stage}
        if self.stage == "approach":
            data.update(top_m=self.top.tolist(), hover_m=self.hover(),
                        grasp_m=(self.top-[0,0,.018]).round(5).tolist())
        return data

    def hover(self):
        return (self.top+[0,0,.050]).round(5).tolist()

    def before(self, scene, action, opening, container):
        name,arg = action["name"],action["arg"]
        tcp = np.asarray(scene.tcp)
        if len(tcp) != 3 or scene.depth is None:
            raise SceneError("抓取缺少实测位姿或配准深度")
        jaw = name == "set_gripper"
        goal = None if jaw else np.asarray(arg) + (tcp if name=="move_delta" else 0.)

        def replan(reason, pose=None):
            return {"executed":False, "replan":"pick_"+self.stage, "reason":reason,
                    "required_pose_m":pose, "tcp_m":scene.tcp}

        if self.stage == "locate":
            return replan("先重新定位红色积木顶面，不能使用旧抓取点")
        if self.stage == "approach":
            if jaw and arg == "open":
                raise SceneError("尚未确认夹持状态，不执行额外张爪")
            if jaw:
                if (not self.aligned or np.linalg.norm(tcp[:2]-self.top[:2]) > .005
                        or not .007 <= self.top[2]-tcp[2] <= .026 or not target_in_jaws(scene,self.top)):
                    raise SceneError("红色积木与实测夹持中心未对准，未合爪")
                self.bottom = external_bottom(scene)
                return None
            if goal[2] >= self.top[2]+.03:
                if tcp[2] < self.top[2]+.025 and np.linalg.norm(goal[:2]-tcp[:2]) > .005:
                    raise SceneError("夹爪位于积木附近，不允许低位横扫")
                self.aligned = False
                return None
            if tcp[2] < self.top[2]+.025:
                raise SceneError("已下探至积木附近，不继续向下压或横移")
            surface = red_top(scene)
            if surface is None:
                self.stage = "locate"
                return replan("悬停复测未找到完整顶面，重新定位后再下探")
            fresh = np.asarray(surface["xyz_m"])
            if (np.linalg.norm(fresh[:2]-self.top[:2]) > .030 or abs(fresh[2]-self.top[2]) > .010
                    or outside(scene.workspace,fresh)):
                raise SceneError("悬停复测与原目标不一致，已取消下探")
            self.top = fresh
            if (np.linalg.norm(tcp[:2]-fresh[:2]) > .005 or np.linalg.norm(goal[:2]-fresh[:2]) > .005
                    or tcp[2] > fresh[2]+.075):
                return replan("悬停复测后须先对准新中心，未下探", self.hover())
            if not .010 <= fresh[2]-goal[2] <= .022:
                return replan("按实测顶面选择夹持高度，未继续下压", self.prompt()["grasp_m"])
            self.aligned = True
        elif self.stage == "proof_lift":
            if jaw:
                raise SceneError("夹持待确认，不重复开合")
            if not (.018 <= goal[2]-tcp[2] <= .030 and np.linalg.norm(goal[:2]-tcp[:2]) < .002):
                return replan("先竖直小幅提起并观察积木是否随动", (tcp+[0,0,.025]).round(5).tolist())
        elif self.stage == "carrying":
            if jaw or goal[2] < tcp[2]-.002:
                if (jaw and arg != "open") or not opening or opening.get("error") or not container or not container.anchor:
                    raise SceneError("未确认绿色盒口或请求重复夹持，取消下降和松爪")
                polygon = np.asarray(container.anchor["opening_xy"], np.float32)
                for point in ([tcp] if jaw else [tcp,goal]):
                    clearance = cv2.pointPolygonTest(polygon, tuple(map(float,point[:2])), True)
                    if (clearance < .020 or point[2] < container.anchor["top_z"] + self.grasp_tcp[2]
                            - scene.workspace[0,2] + .020):
                        raise SceneError("未确认积木在盒口内侧上方，取消下降和松爪")
        elif self.stage == "released":
            raise SceneError("已经松爪，等待确认放置结果，不重复抓放")
        return None

    def precommit(self, scene, step, container):
        """Recheck the live target after planning and before issuing the ticket."""
        if self.stage == "approach" and (self.aligned or step.get("jaw")):
            if step.get("jaw"):
                if not target_in_jaws(scene,self.top) or np.linalg.norm(external_bottom(scene)-self.bottom) > 5:
                    raise SceneError("合爪前画面中的积木已移动，未合爪")
            else:
                patch = red_top(scene)
                if patch is None or np.linalg.norm(self.top-patch["xyz_m"]) > .005:
                    raise SceneError("下探前红色积木的顶面定位已变化，未发送动作")
        if self.stage in ("proof_lift","carrying"):
            if (scene.jaw_angle_deg is None or self.jaw_angle is None or
                    abs(scene.jaw_angle_deg-self.jaw_angle) > 1. or
                    not target_in_jaws(scene, self.top+np.subtract(scene.tcp,self.grasp_tcp))):
                raise SceneError("执行前丢失夹持证据，未发送动作")
            if step.get("jaw") == "open":
                from copy import copy
                current = copy(container)
                opening = current.locate(scene, -1)
                self.before(scene, {"name":"set_gripper","arg":"open"}, opening, current)

    def after(self, scene, action, result):
        tcp = np.asarray(scene.tcp)
        if len(tcp) != 3 or scene.depth is None:
            raise SceneError("动作后未取得新的实测位姿和深度")
        if action["name"] == "set_gripper":
            if not result.get("executed") or result.get("unchanged"):
                raise SceneError("夹爪没有执行新的动作，停止重复抓放")
            if action["arg"] == "open":
                self.stage = "released"
                return
            if not result.get("jaw_contact"):
                raise SceneError("合爪没有接触回执，疑似空抓。已停止，不自动开合或继续下探")
            if not target_in_jaws(scene,self.top):
                raise SceneError("接触停稳但未确认目标仍在夹爪中，已停止")
            self.grasp_tcp = tcp
            self.jaw_angle = scene.jaw_angle_deg
            self.stage = "proof_lift"
            result["grasp_note"] = "接触停稳，等待小幅提起确认"
        elif self.stage in ("proof_lift","carrying"):
            if (scene.jaw_angle_deg is None or self.jaw_angle is None or
                    abs(scene.jaw_angle_deg-self.jaw_angle) > 1. or
                    not target_in_jaws(scene, tcp+(self.top-self.grasp_tcp))):
                raise SceneError("夹持状态发生变化或目标已离开夹爪，已停止")
            if self.stage == "proof_lift":
                bottom = external_bottom(scene)
                if (tcp[2]-self.grasp_tcp[2] < .012 or self.bottom[1]-bottom[1] < 5
                        or abs(bottom[0]-self.bottom[0]) > 18):
                    raise SceneError("外部画面未确认红色积木随夹爪提起，已停止")
                self.stage = "carrying"
                result.update(holding=True, grasp_note="腕部和外部画面已确认积木随夹爪提起")
        result["pick_stage"] = self.stage
