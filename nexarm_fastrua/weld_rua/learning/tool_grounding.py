"""Material-specific, independent keyframes for visible copper sleeve ends."""

import cv2
import numpy as np

KEYS = (*range(0, 64, 4), 63)


def locate(rgb):
    h, w = rgb.shape[:2]
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    middle = lum[int(0.20 * h) : int(0.76 * h), int(0.1 * w) : int(0.9 * w)]
    if (middle >= 48).mean() < 0.45:
        return {"status": "dark"}
    metal = (
        (hue >= 4) & (hue <= 22) & (sat >= 90) & (sat <= 238) & (val >= 70)
    ).astype("uint8") * 255
    metal = cv2.morphologyEx(
        metal, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    metal = cv2.morphologyEx(metal, cv2.MORPH_OPEN, np.ones((5, 5), "uint8"))
    contours, _ = cv2.findContours(metal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    options = []
    center = np.array([w, h]) * 0.5
    for c in contours:
        (x, y), (a, b), angle = cv2.minAreaRect(c)
        lo, hi = sorted((a, b))
        if lo < 12 or hi < 52 or hi / lo < 1.85 or hi / lo > 9 or hi > max(w, h) * 0.55:
            continue
        fill = cv2.contourArea(c) / (lo * hi)
        if fill < 0.56:
            continue
        rad = np.deg2rad(angle + (90 if b > a else 0))
        axis = np.array([np.cos(rad), np.sin(rad)])
        if axis @ (center - [x, y]) < 0:
            axis = -axis
        end = np.array([x, y]) + axis * hi * 0.5
        rear = np.array([x, y]) - axis * hi * 0.35
        if not (0.2 * h < end[1] < 0.70 * h and 0.12 * w < end[0] < 0.88 * w):
            continue
        if abs(axis[0]) < 0.32:
            continue
        if np.linalg.norm(center - rear) - np.linalg.norm(center - end) < hi * 0.12:
            continue
        # Require local texture ahead of the sleeve. Its motion is tested independently.
        patch = end + axis * max(20, lo)
        if not (10 < patch[0] < w - 10 and 0.18 * h < patch[1] < 0.78 * h):
            continue
        u, v = patch.round().astype(int)
        tex = lum[v - 9 : v + 10, u - 9 : u + 10]
        if tex.std() < 8:
            continue
        options.append((fill * hi * lo, end, rear, patch))
    if not options:
        return {"status": "no_body"}
    options.sort(key=lambda o: -o[0])
    if len(options) > 1 and options[1][0] > 0.65 * options[0][0]:
        return {"status": "ambiguous"}

    def px(p):
        return (p / [w, h] * 1000).tolist()

    _, tip, shaft, plate = options[0]
    return {
        "tip": px(tip),
        "shaft": px(shaft),
        "plate": px(plate),
        "status": "inferred",
    }


def keypoints(images):
    keys = [{"i": i, **locate(np.asarray(images[i]))} for i in KEYS]
    # A single frame cannot establish a tool identity. Seek two neighbouring
    # detections that agree in axis orientation and stay within one body length.
    good = []
    for d in keys:
        if not d.get("tip"):
            continue
        t = np.asarray(d["tip"])
        v = t - d["shaft"]
        for x in keys:
            if x is d or not x.get("tip") or abs(d["i"] - x["i"]) > 12:
                continue
            u = np.asarray(x["tip"]) - x["shaft"]
            if v @ u >= 0.88 * np.linalg.norm(v) * np.linalg.norm(u) and np.linalg.norm(
                t - x["tip"]
            ) < 0.85 * np.linalg.norm(v):
                good.append(d["i"])
    for d in keys:
        if d.get("tip") and good.count(d["i"]) < 2:
            d["status"] = "isolated"
    return keys
