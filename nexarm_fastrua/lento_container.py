"""Distinguish the workbench's open mint tin from solid green blocks."""
import base64
import re
from types import SimpleNamespace

import cv2
import numpy as np

from .aperture import mouth_pairs, rim_position
from .cameras import Frame
from .grasp_geometry import match_receptacle
from .run_evidence import same_region
from .lento_workspace import outside


_GREEN_BOX = re.compile(
    r"(?:绿|青色|薄荷色)[^，。；,]{0,8}?(?:盒|箱|容器|罐|筐)|"
    r"\b(?:green|mint|teal|turquoise)\b(?:[\s-]+\w+){0,4}[\s-]+(?:box|tin|container|bin|basket)\b", re.I)
_OPENING = re.compile(r"盒口|盒子|盒内|箱子|容器|开口内|\b(?:opening|box|tin|container|bin)\b", re.I)
_RELATION = re.compile(
    r"[,，。；;]|\b(?:in front of|behind|beside|near|next to|to the (?:left|right) of|"
    r"left of|right of|above|below|under|between|closest to|in the vicinity of|"
    r"in(?:side)? (?:the |a )?(?=(?:green|mint|teal|turquoise|box|tin|container|bin)\b))\b", re.I)
_PART = re.compile(r"积木|木块|方块|圆柱|螺丝刀|手柄|\b(?:block|cube|cylinder|screwdriver|handle|puck)\b", re.I)


def green_box(text):
    return bool(_GREEN_BOX.search(text))


def box_request(query, task):
    # English usually puts the landmark last, Chinese often puts it first.
    subject = _RELATION.split(query, maxsplit=1)[0]
    if re.search(r"[\u4e00-\u9fff]", subject):
        subject = re.split(r"(?:前面|后面|前方|后方|旁边|旁|附近|左侧|右侧|左边|右边|面前|正前|正后)的?", subject)[-1] or subject
    if _PART.search(subject):
        return False
    return green_box(subject) or (green_box(task) and bool(_OPENING.search(subject)))


def image_mask(data):
    rgb = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
    if rgb is None:
        return None, None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    # The painted metal body is blue-green. Colour alone cannot certify a hole.
    mask = cv2.inRange(hsv, (52, 38, 32), (102, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), mask


def external_reference(scene):
    if "external" not in scene.images:
        return None
    rgb, mask = image_mask(scene.images["external"])
    if mask is None:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    bodies = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 400
              and min(stats[i, 2:4]) >= 18]
    if len(bodies) != 1:
        return None
    return rgb, labels == bodies[0]


def measure_opening(scene):
    """Only a complete inner contour with a depressed interior yields a 3-D goal."""
    if scene.depth is None or scene.pose is None or not scene.k or "wrist" not in scene.images:
        return None
    rgb, mask = image_mask(scene.images["wrist"])
    if mask is None or mask.shape != scene.depth.shape:
        return None
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    fx, fy, cx, cy = scene.k
    frame = Frame(rgb, 0., scene.depth, {"intrinsics":dict(fx=fx, fy=fy, ppx=cx, ppy=cy)})
    candidates = []
    for i, (_, _, _, parent) in enumerate(hierarchy[0]):
        if parent < 0 or cv2.contourArea(contours[i]) < 400:
            continue
        interior = cv2.drawContours(np.zeros_like(mask), contours, i, 1, -1).astype(bool)
        body = cv2.drawContours(np.zeros_like(mask), contours, int(parent), 1, -1).astype(bool)
        body &= (mask > 0) & ~interior
        tin = SimpleNamespace(mask=body, score=1.)
        mouth = SimpleNamespace(mask=interior, score=1.)
        if not mouth_pairs([tin], [mouth]):
            continue
        result = rim_position(frame, scene.pose, tin, mouth)
        if result is None:
            continue
        geometry, support, _, _ = result
        if geometry["center_clearance_m"] < .02:
            continue
        xyz = np.asarray(geometry["center"])
        x, y, z = scene.pose[:3,:3].T @ (xyz-scene.pose[:3,3])
        if not np.isfinite([x,y,z]).all() or z <= 0:
            continue
        u, v = round(float(fx*x/z+cx)), round(float(fy*y/z+cy))
        h, w = mask.shape
        if not (0 <= u < w and 0 <= v < h and interior[v,u]):
            continue
        core = cv2.erode(interior.astype(np.uint8), np.ones((9,9),np.uint8))
        yy, xx = np.where((core > 0) & np.isfinite(scene.depth) & (scene.depth > .08) & (scene.depth < 1.))
        if len(xx) < 60:
            continue
        rays_z = scene.pose[2,0]*(xx-cx)/fx + scene.pose[2,1]*(yy-cy)/fy + scene.pose[2,2]
        height = scene.pose[2,3] + rays_z*scene.depth[yy,xx]
        if np.median(height) >= xyz[2]-.012:
            continue
        candidates.append((geometry, {"xy":[round(u*1000/(w-1)),round(v*1000/(h-1))],
                                      "pixel":[u,v], "rim_samples":support,
                                      "xyz_m":xyz.round(5).tolist()}))
    return candidates[0] if len(candidates) == 1 else None


class GreenBox:
    """Keep one in-memory reference per task. External pixels never determine robot XYZ."""
    def __init__(self):
        self.anchor = self.reference = self.point = None
        self.frame = None

    def locate(self, scene, frame):
        measured = measure_opening(scene)
        external = external_reference(scene)
        if measured:
            geometry, point = measured
            if self.anchor is not None and not same_region(self.anchor, geometry):
                return {"error":"当前盒口与本任务先前测量的位置不一致，未采用放置坐标"}
            offset = outside(scene.workspace, point["xyz_m"], axes=2)
            if offset:
                return {"error":"实测盒口中心超出工作区，未发送动作。基座坐标需调整 " + offset,
                        "outside_workspace":True}
            self.anchor, self.reference, self.frame = geometry, external, frame
            self.point = point
            return {**point, "selection":"RGB-D 已确认盒口中心和上沿高度"}
        if self.reference is not None and external is not None:
            # The fixed camera can corroborate an earlier wrist measurement only.
            # Require a current 3-D match to the observed part of that rim as well.
            match = match_receptacle(*self.reference, *external)
            if match and not match["partially_occluded"] and self.rim_still_visible(scene):
                return {**self.point, "source_frame":self.frame,
                        "selection":"外部轮廓与当前腕部盒沿深度均吻合，沿用本任务实测盒口"}
        return {"error":"腕部未确认完整绿色盒口和有效深度，无法确定放置点。",
                "needs_view":True}

    def rim_still_visible(self, scene):
        if scene.depth is None or scene.pose is None or not scene.k or "wrist" not in scene.images:
            return False
        _, mask = image_mask(scene.images["wrist"])
        if mask is None or mask.shape != scene.depth.shape:
            return False
        y, x = np.where((mask > 0) & np.isfinite(scene.depth) & (scene.depth > .08) & (scene.depth < 1))
        fx, fy, cx, cy = scene.k
        rays = np.c_[(x-cx)/fx, (y-cy)/fy, np.ones(len(x))]
        xyz = scene.pose[:3,3] + (rays @ scene.pose[:3,:3].T)*scene.depth[y,x,None]
        xy = xyz[np.abs(xyz[:,2]-self.anchor["top_z"]) < .005,:2]
        if len(xy) < 60:
            return False
        boundary = np.asarray(self.anchor["opening_xy"], np.float32)
        support = [p for p in xy if abs(cv2.pointPolygonTest(boundary, tuple(p), True)) <= .006]
        return len(support) >= 60 and np.linalg.norm(np.ptp(support, axis=0)) >= .04
