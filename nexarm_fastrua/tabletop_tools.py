"""Select repeated tabletop tools and measure handles from the current RGB-D view."""
import re

import cv2
import numpy as np


def screwdriver_group(task):
    """Only an explicit plural/count instruction can expand one label to several picks."""
    text = re.sub(r'\s+', '', task or '').rstrip('。.!！')
    match = re.fullmatch(
        r'(?:请)?(?:把|将)?(?:桌面上?|桌子上|桌上)?的?'
        r'(?P<all>所有的?|全部的?|剩余的?)?(?:(?P<n>[1-9]\d*|[一两二三四五六七八九十])[把个])?'
        r'(?P<yellow>黄色?)?螺丝刀(?P<each>依次|依此|逐个|逐把|一个个|一把把|全部|都)?'
        r'放(?:入|进|到)绿色?(?:容器|盒子?)(?:里面?|中|内)?', text)
    if not match:
        return None
    n = match['n']
    if n:
        n = int(n) if n.isdigit() else '零一二三四五六七八九十'.index(n.replace('两', '二'))
    if n == 1 or not (n or match['all'] or match['each']):
        return None
    return dict(targets=['yellow screwdriver' if match['yellow'] else 'screwdriver'],
                destination='green container', order='one_by_one', count=n)


def _plane(points, xy):
    """Robustly fit the tabletop around, never through, the segmented handle."""
    if len(points) < 80:
        raise ValueError('手柄周围的桌面深度不足')
    design = np.column_stack((points[:, :2] - xy, np.ones(len(points))))
    keep = np.ones(len(points), bool)
    for _ in range(4):
        plane, _, rank, _ = np.linalg.lstsq(design[keep], points[keep, 2], rcond=None)
        residual = np.abs(points[:, 2] - design @ plane)
        keep = residual <= max(.0025, 3 * np.median(residual))
    if (rank < 3 or keep.mean() < .6 or np.median(residual) > .003 or
            np.linalg.norm(plane[:2]) > .25):
        raise ValueError('手柄周围的桌面拟合不稳定')
    return plane


def measure_handle(mask, depth, intrinsics, transform, table_z, clearance, exclude=None):
    """Use the thick, connected handle interior. The thin reflective shaft is not a contact."""
    binary = mask.astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    radius = float(distance.max())
    if radius < 3:
        raise ValueError('未看到足够宽的手柄')
    core = distance >= max(2., .46 * radius)
    _, components = cv2.connectedComponents(core.astype(np.uint8))
    core = components == components.ravel()[distance.argmax()]
    if core[[0, -1], :].any() or core[:, [0, -1]].any():
        raise ValueError('手柄被画面边缘截断')
    valid = np.isfinite(depth) & (depth > .08) & (depth < 1.)
    k = intrinsics

    def points(region):
        v, u = np.where(region & valid)
        z = depth[v, u]
        camera = np.c_[(u-k['ppx'])*z/k['fx'], (v-k['ppy'])*z/k['fy'], z]
        return camera @ transform[:3, :3].T + transform[:3, 3]

    samples = points(core)
    if len(samples) < 30:
        raise ValueError(f'手柄原生深度不足（{len(samples)}/{int(core.sum())} 点）')
    # Estimate the table only from a narrow ring outside the tool. Adjust
    # the ring to the projected width when the wrist moves closer.
    outer = cv2.distanceTransform(1-binary, cv2.DIST_L2, 5)
    span = int(np.clip(round(2*radius), 12, 52))
    near = cv2.dilate(core.astype(np.uint8), np.ones((2*span+1,)*2, np.uint8))
    ring = (near > 0) & (outer >= .25*span) & (outer <= span)
    if exclude is not None:
        ring &= ~exclude
    xy = np.median(samples[:, :2], axis=0)
    try:
        plane = _plane(points(ring), xy)
    except ValueError:
        # At a frame edge broaden the surrounding table sample, not the handle.
        wider = cv2.dilate(core.astype(np.uint8), np.ones((4*span+1,)*2, np.uint8))
        ring = (wider > 0) & (outer >= .25*span) & (outer <= 2*span)
        if exclude is not None:
            ring &= ~exclude
        plane = _plane(points(ring), xy)
    local_z = float(plane[2])
    height = samples[:, 2] - (samples[:, :2] - xy) @ plane[:2] - local_z
    median = np.median(height)
    supported = np.abs(height-median) <= .006
    if supported.mean() < .65 or supported.sum() < 30 or not .002 < median < .080:
        raise ValueError('手柄与背景深度没有可靠分离')
    top = local_z + float(np.percentile(height[supported], 90))
    # Never lower the configured floor. A thin handle only has a narrow
    # contact window; require room for contact above both clearance limits.
    floor = max(local_z, table_z) + clearance
    ceiling = top - .002
    grasp = None
    if ceiling - floor >= .0005:
        z = float(np.clip(local_z + .55*(top-local_z), floor + .0005, ceiling))
        grasp = dict(grasp_xyz=[*xy.tolist(), z], top_z=top, grasp_samples=int(supported.sum()),
                     grasp_z_window_m=[floor, ceiling], tilt_deg=None)
    return dict(center=[*xy.tolist(), top], top_z=top, grasp=grasp,
                height_mm=round(1000*(top-local_z), 2), depth_points=int(supported.sum()))


def same_handle(objects, reference):
    """A refinement must still point to the same current-item handle in the base frame."""
    nearby = [obj for obj in objects
              if np.linalg.norm(np.array(obj['center'][:2]) - reference[:2]) <= .035]
    if len(nearby) != 1 or nearby[0]['grasp'] is None:
        raise ValueError('悬停复测无法唯一匹配原手柄，已停止下探')
    return nearby[0]['grasp']
