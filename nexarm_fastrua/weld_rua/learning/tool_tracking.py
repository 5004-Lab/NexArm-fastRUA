"""Offline measurements. Distances are in decoded image pixels, never millimetres."""

import cv2
import numpy as np


def light(gray):
    """Dominant isolated luminous region on a dark field, independent of the RAFT seed."""
    h, w = gray.shape
    crop = gray[int(0.19 * h) : int(0.76 * h), int(0.06 * w) : int(0.94 * w)]
    if np.median(crop) > 45 or crop.max() < 175:
        return None
    threshold = max(155, int(crop.max() * 0.78))
    _, _labels, stats, centers = cv2.connectedComponentsWithStats(
        (crop >= threshold).astype("uint8")
    )
    choices = []
    for i, (x, y, a, b, n) in enumerate(stats[1:], 1):
        if (
            min(a, b) < 4
            or n < 24
            or n > crop.size * 0.12
            or max(a / b, b / a) > 4
            or n < 0.42 * a * b
        ):
            continue
        if x == 0 or y == 0 or x + a == crop.shape[1] or y + b == crop.shape[0]:
            continue
        choices.append((int(n), i))
    choices.sort(reverse=True)
    if not choices or len(choices) > 1 and choices[1][0] > 0.55 * choices[0][0]:
        return None
    return centers[choices[0][1]] + [int(0.06 * w), int(0.19 * h)]


def transform(a, p):
    return np.asarray(p) @ a[:, :2].T + a[:, 2]


def inside(gray, p, m=4):
    h, w = gray.shape
    return bool(np.all(np.isfinite(p)) and m <= p[0] < w - m and m <= p[1] < h - m)


def motion(gray, nxt, mask, center, plate=False):
    # Only matches that pass both directions can support a similarity fit.
    pts = cv2.goodFeaturesToTrack(gray, 220, 0.014, 4, mask=mask, blockSize=5)
    minimum = 10 if plate else 4
    if pts is None or len(pts) < minimum:
        return None
    opts = {"winSize": (17, 17), "maxLevel": 3}
    q, v, e = cv2.calcOpticalFlowPyrLK(gray, nxt, pts, None, **opts)
    b, u, _ = cv2.calcOpticalFlowPyrLK(nxt, gray, q, None, **opts)
    fb = np.linalg.norm((pts - b)[:, 0], axis=1)
    keep = (v[:, 0] > 0) & (u[:, 0] > 0) & (fb < 1.5) & (e[:, 0] < 29)
    origin = pts[keep, 0]
    if len(origin) < minimum:
        return None
    dest = q[keep, 0]
    mat, inliers = cv2.estimateAffinePartial2D(
        origin, dest, method=cv2.RANSAC, ransacReprojThreshold=1.8
    )
    if mat is None:
        return None
    ok = inliers[:, 0].astype(bool)
    if ok.sum() < minimum or ok.mean() < (0.58 if plate else 0.5):
        return None
    rad = np.linalg.norm(origin[ok] - center, axis=1)
    if rad.min() > (48 if plate else 25):
        return None
    if np.linalg.norm(np.ptp(origin[ok], axis=0)) < (38 if plate else 10):
        return None
    scale = np.linalg.norm(mat[:, 0])
    if not (0.88 < scale < 1.14) or abs(mat[1, 0]) > 0.24:
        return None
    return mat, float(np.median(fb[keep][ok])), int(ok.sum())


def region(gray, t, s, p=None):
    mask = np.zeros_like(gray)
    if p is not None:
        cv2.circle(mask, tuple(np.rint(p).astype(int)), 78, 255, -1)
        mask[: int(len(gray) * 0.18)] = 0
        mask[int(len(gray) * 0.78) :] = 0
    cv2.line(
        mask,
        tuple(np.rint(s).astype(int)),
        tuple(np.rint(t).astype(int)),
        255 if p is None else 0,
        20 if p is None else 58,
    )
    return mask


def trace(gray, j, stop, t, s):
    step = 1 if j < stop else -1
    out = {j: (t, s, 0.0, 0)}
    for i in range(j, stop, step):
        a, b = gray[i], gray[i + step]
        pair = motion(a, b, region(a, t, s), t)
        if pair is None:
            break
        mat, fb, n = pair
        t, s = transform(mat, [t, s])
        if not inside(b, t, 7) or not inside(b, s):
            break
        out[i + step] = (t, s, fb, n)
    return out


def register(gray, data):
    # Estimate both registrations independently. Re-initialize on every gap.
    ref = -1
    chain = np.eye(3)
    for i, d in enumerate(data):
        if i == 0 or "tip" not in d or "tip" not in data[i - 1]:
            ref = -1
            continue
        a, b = gray[i - 1 : i + 1]
        prev = data[i - 1]

        def fit(g, h, x):
            t, s, p = x["tip"], x["shaft"], x["patch"]
            return motion(g, h, region(g, t, s, p), p, True)

        left = fit(a, b, prev)
        right = fit(b, a, d)
        if left is None or right is None:
            ref = -1
            continue
        mat, _, n = left
        back, _, m = right
        p = prev["patch"]
        err = float(np.linalg.norm(transform(back, transform(mat, p)) - p))
        d.update(regError=err, referenceCount=min(n, m))
        if err > 1.5 or np.linalg.norm(transform(mat, p) - d["patch"]) > 64:
            ref = -1
            continue
        if ref < 0:
            ref = i - 1
            chain = np.eye(3)
            # Preserve the last point of an earlier run across a rejected edge.
            if "local" not in prev:
                prev.update(
                    local=prev["tip"], ref=ref, state="registered", reg=chain[:2]
                )
        chain = np.vstack((mat, [0, 0, 1])) @ chain
        inv = np.linalg.inv(chain)[:2]
        d.update(
            local=transform(inv, d["tip"]), ref=ref, state="registered", reg=chain[:2]
        )


def point_check(g, t, s):
    if t is None or s is None:
        return "unseen"
    if not inside(g, t, 7) or not inside(g, s):
        return "edge"
    if not 20 <= np.linalg.norm(t - s) <= 0.56 * max(g.shape):
        return "axis"
    x, y = np.rint(t).astype(int)
    roi = g[y - 7 : y + 8, x - 7 : x + 8]
    if (roi >= 244).mean() > 0.16 or (roi < 22).mean() > 0.85 or roi.std() < 7:
        return "glare"
    return "anchor"


def anchor(g, key):
    t, s, p = [
        None if key.get(k) is None else np.array(key[k]) * g.shape[::-1] / 1000
        for k in ("tip", "shaft", "plate")
    ]
    status = key["status"] if key["status"] != "inferred" else point_check(g, t, s)
    if p is not None and not inside(g, p, 10):
        p = None
    return (t, s, p, status)


def track(gray, keys, times):
    anchors = {d["i"]: anchor(gray[d["i"]], d) for d in keys}
    data = [{"light": light(g), "state": "no_anchor"} for g in gray]
    for i, (t, s, p, reason) in anchors.items():
        data[i].update(seed=t, body=s, surface=p, check=reason)
    for j, k in zip(list(anchors)[:-1], list(anchors)[1:], strict=True):
        t, s, p, c = anchors[j]
        t2, s2, p2, c2 = anchors[k]
        if c != "anchor" or c2 != "anchor" or p is None or p2 is None:
            continue
        fw = trace(gray, j, k, t, s)
        bw = trace(gray, k, j, t2, s2)
        for i in range(j, k + 1):
            if "tip" in data[i]:
                continue
            data[i]["state"] = "lost"
            if i not in fw or i not in bw:
                continue
            a, u, f, n = fw[i]
            b, v, f2, n2 = bw[i]
            gap = float(np.linalg.norm(a - b))
            data[i].update(
                gap=gap, fb=max(f, f2), tracks=min(n, n2) if n and n2 else max(n, n2)
            )
            axis = (
                (u - a)
                @ (v - b)
                / max(1e-6, np.linalg.norm(u - a) * np.linalg.norm(v - b))
            )
            if gap > 10 or axis < 0.86:
                data[i]["state"] = "diverged"
                continue
            alpha = (times[i] - times[j]) / (times[k] - times[j])
            point = a * (1 - alpha) + b * alpha
            shaft = u * (1 - alpha) + v * alpha
            if point_check(gray[i], point, shaft) != "anchor":
                data[i]["state"] = "glare"
                continue
            data[i].update(tip=point, shaft=shaft, state="image")
            data[i]["patch"] = p * (1 - alpha) + p2 * alpha
    register(gray, data)
    return data
