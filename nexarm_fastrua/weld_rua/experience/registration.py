"""Metric coordinates in a registered, oriented seam-local frame."""

import math

import numpy as np


class SeamFrame:
    def __init__(self, setup):
        vertices = setup.get("seam_camera_mm")
        if vertices is None:
            vertices = [setup["start_camera_mm"], setup["end_camera_mm"]]
        p = np.asarray(vertices, float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("需要相机坐标系中的有向接头折线")
        self.root = p[:-1]
        v = np.diff(p, axis=0)
        self.dist = np.linalg.norm(v, axis=1)
        if self.dist.min() < 1.0e-6:
            raise ValueError("存在重合的相邻标定点")
        self.arc = np.r_[0.0, self.dist.cumsum()]
        self.tangent = v / self.dist[:, None]
        normals = np.broadcast_to(setup["surface_normal_camera"], self.tangent.shape)
        b = np.cross(normals, self.tangent)
        if not np.isfinite(b).all() or np.linalg.norm(b, axis=1).min() < 1.0e-8:
            raise ValueError("标定表面法向无效或平行于接头")
        side = b / np.linalg.norm(b, axis=1, keepdims=True)
        self.frame = np.stack([self.tangent, side, np.cross(self.tangent, side)], axis=1)
        self.closed = len(p) > 2 and np.linalg.norm(p[-1] - p[0]) < 1.0e-5

    def project(self, tip, axis, previous=None):
        v = np.asarray(tip) - self.root
        s = np.sum(v * self.tangent, axis=1)
        nearest = np.clip(s, 0, self.dist)
        distance = np.linalg.norm(v - nearest[:, None] * self.tangent, axis=1)
        j = int(np.argmin(distance))
        offset, lat, height = self.frame[j] @ v[j]
        progress = self.arc[j] + nearest[j]
        if self.closed:
            anchor = 0.0 if previous is None else previous
            progress += self.arc[-1] * round((anchor - progress) / self.arc[-1])
        elif (j == 0 and offset < 0) or (j == len(self.root) - 1 and offset > self.dist[j]):
            progress = self.arc[j] + offset
        ax, ay, az = self.frame[j] @ axis
        if not az > 0.0:
            raise ValueError("请检查工具朝向及接头法向的正方向")
        return progress, lat, height, math.atan2(ay, az), math.atan2(ax, az)
