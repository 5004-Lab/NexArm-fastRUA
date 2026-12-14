"""Check measured positions before planning. Never clip a robot command to a box."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def read_workspace(directory):
    path = directory / "workspace.json"
    if not path.is_file():
        return None
    bounds = np.asarray(json.loads(path.read_text())["workspace_m"], dtype=float)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1])):
        raise ValueError("工作空间标定数据无效")
    return bounds


def outside(bounds, xyz, axes=3):
    if bounds is None:
        return ""
    p = np.asarray(xyz, float)
    details = []
    for i, name in enumerate("XYZ"[:axes]):
        low, high = bounds[:, i]
        if not low <= p[i] <= high:
            sign = "+" if p[i] < low else "−"
            delta = int(np.ceil(1000*max(low-p[i], p[i]-high)))
            details.append(f"{name} 向{sign}方向至少 {delta} mm")
    return "，".join(details)


def handle_point(scene, receipt):
    """Find interior pixels continuous with the original coloured grip in registered RGB-D."""
    depth = scene.depth
    if scene.camera != "wrist" or depth is None or not scene.k or scene.pose is None:
        return None
    u, v = receipt["pixel"]
    h, w = depth.shape
    with Image.open(BytesIO(base64.b64decode(scene.images["wrist"]))) as image:
        if image.size != (w,h):
            return None
        hsv = np.asarray(image.convert("HSV"), dtype=np.int16)
    hue, sat, val = hsv[v, u]
    # Uncoloured metal, dark collars and specular highlights do not identify a handle.
    if sat < 70 or val < 60:
        return None
    diff = np.abs(hsv[:,:,0]-hue)
    same = (np.minimum(diff, 256-diff) <= 12) & (hsv[:,:,1] >= max(60, sat*.5)) & (hsv[:,:,2] >= 50)
    fx, fy, cx, cy = scene.k
    yy, xx = np.indices((h, w), dtype=np.float32)
    with np.errstate(invalid="ignore"):
        camera = np.stack(((xx-cx)*depth/fx, (yy-cy)*depth/fy, depth), axis=-1)
        points = camera @ scene.pose[:3,:3].T + scene.pose[:3,3]
    seed = np.asarray(receipt["xyz_m"])
    same &= np.isfinite(depth) & (depth > 0)
    same &= (np.abs(points[:,:,2]-seed[2]) < .008) & (np.linalg.norm(points-seed, axis=-1) < .12)
    # Erode before labelling to prevent a thin bridge to an adjacent tool.
    interior = Image.fromarray(same.astype(np.uint8)*255).filter(ImageFilter.MinFilter(5))
    if not interior.getpixel((u, v)):
        return None
    ImageDraw.floodfill(interior, (u, v), 128)
    component = np.asarray(interior) == 128
    lo, hi = scene.workspace
    usable = component & np.all((points >= lo+.003) & (points <= hi-.003), axis=-1)
    if not usable.any():
        return None
    # Prefer a supported, thick interior patch away from either end.
    support = np.asarray(Image.fromarray(component.astype(np.uint8)*255).filter(ImageFilter.BoxBlur(9)))
    usable &= support >= 170
    if not usable.any():
        return None
    score = support.astype(float) - 250*np.linalg.norm(points-seed, axis=-1)
    for index in np.argsort(np.where(usable, score, -np.inf).ravel())[::-1][:32]:
        y, x = divmod(int(index), w)
        if not usable[y,x]:
            break
        xy = [round(x*1000/(w-1)), round(y*1000/(h-1))]
        measured = scene.locate(*xy)
        if "xyz_m" not in measured or outside(scene.workspace, measured["xyz_m"]):
            continue
        a, b = measured["pixel"]
        if usable[b,a] and abs(measured["xyz_m"][2]-seed[2]) < .008:
            return dict(measured, xy=xy)
    return None


def reachable_point(scene, receipt, task):
    xyz = receipt.get("xyz_m")
    if scene.workspace is None or xyz is None:
        return receipt
    offset = outside(scene.workspace, xyz, axes=2)
    if not offset:
        return receipt
    query = receipt["query"].lower()
    if "screwdriver" in query or "螺丝刀" in query or (
            "螺丝刀" in task and ("handle" in query or "手柄" in query)):
        alternate = handle_point(scene, receipt)
        if alternate:
            return {**receipt, **alternate, "original_xyz_m":xyz, "original_xy":receipt["xy"],
                    "selection":"已改用同一手柄内实测可达点"}
    return {**receipt, "outside_workspace":True, "executed":False,
            "error":"未找到同一目标的可达点。请在停机后将目标移入实测工作区，基座坐标需调整 " + offset}
