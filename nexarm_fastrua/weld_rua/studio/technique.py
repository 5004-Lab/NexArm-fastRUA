"""Pilot recognition of visible welding motions in uncalibrated teaching footage."""

from __future__ import annotations

import itertools
import re

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .motion_cycles import estimate, fundamental
from .motion_shapes import local_advance, triangle

BASE_VERSION = "torch-motion-2"
VERSION = "torch-motion-3"
LABELS = {
    "straight": "直线形",
    "zigzag": "锯齿形",
    "crescent": "月牙形",
    "triangle": "三角运条",
    "other": "其他手法",
    "inactive": "弧光不足",
    "unknown": "未判定",
}


def arc_center(frame):
    """Estimate luminous core centroid, requiring a bright, coloured halo.
    No filenames, captions or source-specific regions enter the measurement.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Isolated highlights and text strokes have little energy after spatial averaging.
    core = cv2.GaussianBlur(gray, (0, 0), max(1.5, min(w, h) * 0.009))
    _, peak, _, (x, y) = cv2.minMaxLoc(core)
    if peak < 184:
        return
    r = max(10, round(0.085 * min(h, w)))
    if min(x, y, w - x, h - y) < r // 2:
        return
    x0, y0 = max(0, x - r), max(0, y - r)
    roi = frame[y0 : y + r + 1, x0 : x + r + 1]
    b, g, red = cv2.split(roi.astype(np.float32))
    light = gray[y0 : y + r + 1, x0 : x + r + 1]
    halo = (np.maximum(g, b) > 114) & (np.maximum(g, b) - red > 32)
    if halo.mean() < 0.043 or np.percentile(light, 15) > 184:
        return
    energy = np.clip(light.astype(float) - peak * 0.76, 0, 255)
    _n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (energy > 0).astype(np.uint8)
    )
    k = labels[y - y0, x - x0]
    if not k or stats[k, cv2.CC_STAT_AREA] < 7:
        return
    m = cv2.moments(energy * (labels == k))
    return x0 + m["m10"] / m["m00"], y0 + m["m01"] / m["m00"]


def scan(path, progress=lambda t: None):
    from .tracking import _drift, frames

    last = pt = None
    shift = np.zeros(2)
    points = []
    size = None
    second = -1
    for t, img in frames(path):
        if int(t) != second:
            second = int(t)
            progress(t)
        h, w = img.shape[:2]
        if size and size != (w, h):
            raise ValueError("画面分辨率发生变化，请分段处理")
        size = w, h
        xy = arc_center(img)
        if xy is None:
            last = None
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        delta = None
        # In dark arc close-ups, lettering is often the only static texture.
        if last is not None and np.mean(gray[::8, ::8] > 50) > 0.24:
            delta = _drift(last, gray, pt)
        if delta is not None:
            shift += delta
        pt = np.asarray(xy)
        last = gray
        points.append((t, *xy, *(pt - shift), float(delta is not None)))
    if not size:
        raise ValueError("视频解码失败")
    return size, np.array(points).reshape(-1, 6)


def text_cues(scene):
    """Record what is explicitly named in nearby instruction, independent of the motion."""
    keys = {
        "straight": r"直线(?!往复|往返|度)",
        "zigzag": r"锯齿|锯尺|之字形",
        "crescent": r"月牙|弯月",
        "triangle": r"三角(?:[形型]?[运摆]|[形型](?:手法|走法|走枪)|走法|法|走枪|手法)",
        "other": r"圆圈形|直线往[复返]",
    }
    cues = []
    for channel in ("captions", "transcript"):
        for note in scene.get(channel) or []:
            text = note["text"]
            if channel == "captions" and note.get("score", 1) < 0.8:
                continue
            neutral = re.sub(
                r"(?:不需要|不用|无需|不做|不要|不)(?:左右|横向|来回)?摆动",
                "直线",
                text,
            )
            labels = [k for k, expr in keys.items() if re.search(expr, neutral)]
            if len(labels) != 1 or re.search(
                "不用|不建议|不要|不需要|不适合|放弃|还是用|或者|也可以|不能|不采用|不选|如果|区别|更换|改为",
                neutral,
            ):
                continue
            cues.append(
                {
                    "source": channel,
                    "label": labels[0],
                    "text": text,
                    "start": note["start"],
                    "end": note["end"],
                }
            )
    return cues


def context(cues, a, b):
    ranked = []
    for c in cues:
        gap = max(0, a - c["end"], c["start"] - b)
        if gap > 25 or c["start"] > b + 1:
            continue
        # ASR spans can contain long introductions. Prefer a short local caption.
        rank = (
            gap
            + (4 if c["source"] == "transcript" else 0)
            + 0.18 * (c["end"] - c["start"])
        )
        ranked.append((rank, c))
    ranked.sort(key=lambda z: z[0])
    if not ranked:
        return None
    cue = ranked[0][1]
    if any(c["label"] != cue["label"] and r <= ranked[0][0] + 2 for r, c in ranked[1:]):
        return {**cue, "label": "ambiguous"}
    return cue


def geometry(t, xy, noise, adjacent=None):
    loop = triangle(t, xy, noise)
    if loop:
        axis, periods, evidence = loop
        return (
            axis,
            [],
            periods,
            {
                "shape": "triangle",
                "periodic": True,
                "triangle": evidence,
                "bow": None,
                "period_cv": None,
                "consistency": None,
            },
        )
    u = t - t.mean()
    slope = u @ xy / (u @ u)
    longitudinal = slope / max(1e-8, np.linalg.norm(slope))
    residual = xy - xy.mean(axis=0) - u[:, None] * slope
    local = estimate(t, xy, noise)
    candidate = local
    if adjacent is not None:
        sequence, spectrum = adjacent
        if sequence:
            axis, events, meta = sequence
            turns = sorted(
                {int(np.argmin(abs(t - p))) for p in events if t[0] <= p <= t[-1]}
            )
            if len(turns) >= 4 and (
                not local or meta["repeat_score"] > local[2]["repeat_score"]
            ):
                candidate = (axis, turns, {**meta, "context_used": True})
        if spectrum and candidate:
            axis, events, meta = spectrum
            idx = np.array(
                sorted(
                    {int(np.argmin(abs(t - p))) for p in events if t[0] <= p <= t[-1]}
                )
            )
            if len(idx) >= 4:
                period = meta["spectral_period"]
                p = t[idx[2:]] - t[idx[:-2]]
                swing = np.abs(np.diff(xy[idx] @ np.array([-axis[1], axis[0]])))
                if (
                    np.max(abs(p - period)) < 0.35 * period
                    and np.median(swing) > max(3, 4 * noise)
                    and np.min(swing) > 0.20 * np.median(swing)
                ):
                    candidate = (
                        axis,
                        idx.tolist(),
                        {
                            "context_used": True,
                            "repeat_score": candidate[2]["repeat_score"],
                            **meta,
                        },
                    )
    axial = longitudinal
    turns = []
    extra = {}
    if candidate and candidate[2]["repeat_score"] >= 0.80:
        axial, turns, extra = candidate
        if axial @ slope < 0:
            axial = -axial
    y = xy @ np.array([-axial[1], axial[0]])
    s = xy @ axial
    boundaries = []
    bows = []
    for a, b in itertools.pairwise(turns):
        span = y[b] - y[a]
        if abs(span) < 1e-6:
            continue
        p = (y[a : b + 1] - y[a]) / span
        central = (p >= 0.25) & (p <= 0.75)
        if not central.any():
            continue
        bow = s[a : b + 1] - (s[a] + p * (s[b] - s[a]))
        bows.append(float(np.median(bow[central]) / abs(span)))
    for a, b, c in zip(turns, turns[1:], turns[2:]):
        boundaries.append(
            [a, c, 0.25 * (abs(y[b] - y[a]) + abs(y[c] - y[b])), 1 / (t[c] - t[a])]
        )
    periods = np.array([1 / r[3] for r in boundaries])
    spread = np.std(periods) / np.mean(periods) if len(periods) else None
    bend = abs(float(np.median(bows))) if bows else None
    agreement = (
        max(np.mean(np.array(bows) > 0), np.mean(np.array(bows) < 0)) if bows else None
    )
    travel = np.linalg.norm(slope) * np.ptp(t)
    off = np.percentile(
        abs(residual @ np.array([-longitudinal[1], longitudinal[0]])), 90
    )
    ratio = float(off / max(0.001, travel))
    periodic = len(turns) >= 4 and spread <= 0.30 and np.median(periods) >= 0.44
    independent = periodic and len(turns) >= 5 and extra["repeat_score"] >= 1.2
    kind = "unknown"
    if (
        periodic
        and len(bows) >= 3
        and extra.get("spectral_fraction", 0) > 0.35
        and agreement == 1
        and bend > 0.16
    ):
        kind = "crescent"
    elif independent and len(bows) >= 4:
        if bend > 0.115 and agreement >= 0.75:
            kind = "crescent"
        elif bend < 0.065 and np.median(np.abs(bows)) < 0.16:
            kind = "zigzag"
    # Slow travel should not be rejected merely because of high-frequency arc flicker.
    coarse = gaussian_filter1d(xy, 0.45 / np.median(np.diff(t)), axis=0)
    distance = np.linalg.norm(coarse[-1] - coarse[0])
    directness = distance / max(
        0.001, np.linalg.norm(np.diff(coarse, axis=0), axis=1).sum()
    )
    energy = np.linalg.svd(coarse - coarse.mean(axis=0), compute_uv=False) ** 2
    linearity = energy[0] / max(1e-8, energy.sum())
    progression = (coarse - coarse.mean(axis=0)) @ (coarse[-1] - coarse[0])
    trend = float(
        u @ progression / max(1e-8, np.linalg.norm(u) * np.linalg.norm(progression))
    )
    straight = (
        travel >= max(14, 10 * noise)
        and ratio < 0.16
        and directness > 0.71
        and linearity > 0.90
    )
    if straight and not periodic:
        kind = "straight"
    if not periodic:
        axial = (
            longitudinal
            if travel > 2
            else np.linalg.svd(residual, full_matrices=False)[2][0]
        )
        turns, boundaries = [], []
    return (
        axial,
        turns,
        boundaries,
        {
            **extra,
            "shape": kind,
            "linearity": linearity,
            "advance_trend": trend,
            "periodic": bool(periodic),
            "deviation": ratio,
            "directness": directness,
            "period_cv": spread if periodic else None,
            "bow": bend if periodic else None,
            "consistency": agreement if periodic else None,
            "travel": travel,
        },
    )


def decide(metrics, cue):
    kind = metrics["shape"]
    name = (cue or {}).get("label")
    if name in ("ambiguous", "other"):
        return "unknown", "讲解存在歧义或涉及其他手法"
    if kind != "unknown":
        if kind == "triangle" and (name is None or name == kind):
            return kind, "三角闭环与讲解一致" if name else "重复三角闭环，轨迹独立判别"
        if not name:
            return kind, "轨迹形态推断"
        if kind == name:
            return kind, "轨迹形态和讲解一致"
        return "unknown", "轨迹形态与讲解不一致"
    if metrics["periodic"] and name in ("zigzag", "crescent"):
        return name, "检测到周期摆动，依据讲解区分手法"
    if (
        name == "straight"
        and not metrics["periodic"]
        and (metrics["directness"] > 0.50 or metrics["advance_trend"] > 0.90)
        and metrics["travel"] > 16
        and metrics["deviation"] < 0.30
        and metrics["linearity"] > 0.82
    ):
        return name, "检测到单向推进，讲解明确为直线"
    return "unknown", "缺少稳定推进或重复摆动证据"


def resample(samples):
    t = samples[:, 0]
    raw = samples[:, 1:3]
    support = samples[:, 5].mean() if samples.shape[1] > 5 else 0.0
    xy = samples[:, 3:5] if support >= 0.70 else raw
    # Resample only inside a continuous observed run.
    step = np.median(np.diff(t))
    n = round(np.ptp(t) / step) + 1
    grid = np.linspace(t[0], t[-1], n)
    pos = np.stack([np.interp(grid, t, z) for z in xy.T], axis=1)
    med = median_filter(pos, (3, 1), mode="nearest")
    noise = np.median(np.linalg.norm(np.diff(pos, n=2, axis=0), axis=1)) / np.sqrt(6)
    smooth = gaussian_filter1d(med, max(0.8, 0.085 / step), axis=0, mode="nearest")
    return grid, smooth, noise, support, xy


def describe(samples, cues, adjacent=None, inherited=None):
    t = samples[:, 0]
    raw = samples[:, 1:3]
    grid, smooth, noise, support, xy = resample(samples)
    n = len(grid)
    if np.linalg.norm(np.ptp(smooth, axis=0)) < max(11, noise * 8):
        return
    axis, turns, periods, metrics = geometry(grid, smooth, noise, adjacent)
    cue = context(cues, t[0], t[-1])
    if cue and cue["label"] == "ambiguous" and metrics["shape"] != "unknown" and turns:
        # Compare a reference to an alternative with an affirmative instruction
        # at the actual stroke. Do not resolve genuinely conflicting cues.
        local = [
            c
            for c in cues
            if c["start"] <= grid[turns[-1]] + 1
            and c["end"] >= grid[turns[0]] - 2
            and not re.search("其次|备选|第二种", c["text"])
        ]
        if {c["label"] for c in local} == {metrics["shape"]}:
            cue = {**local[-1], "stroke_aligned": True}
    if not cue and inherited:
        cue = {**inherited, "continuous_shot": True}
    label, reason = decide(metrics, cue)
    if (
        label == "unknown"
        and metrics["shape"] == "unknown"
        and (cue or {}).get("label") == "straight"
        and metrics.get("repeat_score", 0) < 1.2
    ):
        advance = local_advance(grid, smooth, noise)
        if advance:
            axis, segment = advance
            metrics.update(
                advance_segment=segment,
                periodic=False,
                bow=None,
                period_cv=None,
                consistency=None,
            )
            turns, periods = [], []
            label, reason = "straight", "局部稳定推进，讲解明确为直线"
    s, l = ((smooth - smooth[0]) @ np.array([axis, [-axis[1], axis[0]]]).T).T
    v = np.gradient(s, grid)
    speed = np.hypot(v, np.gradient(l, grid))
    # A transverse reversal alone is not a dwell. Require sustained low planar speed.
    threshold = 0.20 * np.percentile(speed, 75)
    near = np.flatnonzero(np.diff(np.r_[0, (speed <= threshold).astype(int), 0]))
    hold = np.zeros(n)
    stops = []
    for left, right in near.reshape(-1, 2):
        duration = grid[right - 1] - grid[left]
        if duration >= 0.20:
            hold[left:right] = grid[left:right] - grid[left]
            stops.append([grid[left], grid[right - 1]])
    cycles = [[grid[a], grid[b], amp, hz] for a, b, amp, hz in periods]
    features = {
        "advance": metrics.get("triangle", {}).get(
            "phase_advance_px_s", (s[-1] - s[0]) / np.ptp(grid)
        ),
        "amplitude": np.median([p[2] for p in cycles]) if cycles else None,
        "frequency": np.median([p[3] for p in cycles]) if cycles else None,
        "dwell": sum(b - a for a, b in stops),
    }
    return {
        "start": t[0],
        "end": t[-1],
        "label": label,
        "reason": reason,
        "cue": cue,
        "evidence": {
            **metrics,
            "threshold": threshold,
            "observations": len(t),
            "noise": noise,
            "support": support,
            "corrected": bool(support >= 0.70),
        },
        "features": features,
        "turns": grid[turns].round(4).tolist(),
        "cycles": np.round(cycles, 4).tolist(),
        "stops": np.round(stops, 4).tolist(),
        "trace": np.column_stack([grid, s, l, v, hold]).round(4).tolist(),
        "observed": np.column_stack([samples[:, :3], xy - xy[0] + raw[0]])
        .round(4)
        .tolist(),
    }


def analyze(size, points, scene):
    cues = text_cues(scene)
    segments = []
    d = np.diff(points, axis=0)
    gaps = (d[:, 0] > 0.24) | (np.linalg.norm(d[:, 1:3], axis=1) > 0.095 * min(size))
    for run in np.split(points, np.flatnonzero(gaps) + 1):
        if len(run) < 28:
            continue
        # Restrict estimates to local windows so different techniques can coexist.
        count = int(np.ceil(np.ptp(run[:, 0]) / 12))
        for q in np.array_split(run, count):
            if len(q) < 28 or np.ptp(q[:, 0]) < 2.6:
                continue
            part = describe(q, cues)
            if part:
                views = [
                    w
                    for w in scene.get("windows", [])
                    if w.get("text")
                    and w["start"] < part["end"]
                    and w["end"] > part["start"]
                ]
                if views:
                    w = max(
                        views,
                        key=lambda w: (
                            min(w["end"], part["end"]) - max(part["start"], w["start"])
                        ),
                    )
                    part["view"] = {
                        field: w.get(field)
                        for field in (
                            "start",
                            "end",
                            "scene",
                            "activity",
                            "text",
                            "action",
                        )
                    }
                    if w.get("activity") in ("展示", "讲解", "无关") and not any(
                        v.get("activity") == "操作" for v in views
                    ):
                        part.update(label="unknown", reason="画面解读未发现实际操作")
                segments.append(part)
    return segments


def _quality(a):
    if len(a) < 20 or np.ptp(a[:, 0]) < 1.8 or np.max(np.diff(a[:, 0])) > 0.24:
        return {}, "弧光跟踪中断，未跨缺口补点"
    support = float(np.mean(a[:, 6]))
    area = float(np.mean(a[:, 7]))
    flicker = float(np.median(abs(np.diff(a[:, 8]))) / max(0.001, np.mean(a[:, 8])))
    metrics = {"halo_support": support, "area_variation": flicker, "halo_area": area}
    # Overexposed cores occlude part of the halo. Accept a partial halo only
    # if its area and temporal flicker both support an active arc.
    glowing = support >= 0.50 or (support > 0.20 and area > 0.045 and flicker > 0.08)
    if not glowing or (a[:, 5].mean() > 0.70 and flicker < 0.04):
        return metrics, "亮区缺少环绕色晕或动态变化，疑似反光或展示画面"
    return metrics, ""


def _joins(a, b, short_edge):
    return (
        0 < b[0, 0] - a[-1, 0] <= 0.24
        and np.linalg.norm(b[0, 1:3] - a[-1, 1:3]) <= 0.095 * short_edge
    )


def _adjacent(data, i, valid, size):
    left = right = i
    if i and valid[i - 1] and _joins(data[i - 1], data[i], min(size)):
        left -= 1
    if i + 1 < len(data) and valid[i + 1] and _joins(data[i], data[i + 1], min(size)):
        right += 1
    if left == right:
        return
    # Each shot has its own camera reference. Use common image coordinates
    # for contextual phase estimation only in dark, unstabilized closeups.
    if any(a[:, 5].mean() >= 0.7 for a in data[left : right + 1]):
        return
    t, smooth, noise, _, _ = resample(np.concatenate(data[left : right + 1]))
    found = estimate(t, smooth, noise)
    sequence = (found[0], t[found[1]], found[2]) if found else None
    return sequence, fundamental(t, smooth, noise)


def refine(size, windows, data, scene, compare=True):
    """Reprocess fixed windows without using past predictions as model inputs."""
    cues = text_cues(scene)
    out = []
    quality = [_quality(a) for a in data]
    valid = [not reason for _, reason in quality]
    for i, (w, a) in enumerate(zip(windows, data, strict=True)):
        stats, reason = quality[i]
        item = None
        if valid[i]:
            hint = None
            if i and valid[i - 1] and _joins(data[i - 1], a, min(size)):
                prev = out[-1]
                prior = prev["cue"]
                if (
                    prior
                    and prior["label"]
                    in ("zigzag", "crescent", "straight", "triangle", "other")
                    and a[0, 0] - prior["end"] <= 60
                    and prev["label"] == prior["label"]
                ):
                    hint = prior
            item = describe(a, cues, _adjacent(data, i, valid, size), hint)
        if item is None:
            item = {
                "label": "inactive" if not valid[i] else "unknown",
                "reason": reason or "有效位移不足以区分运枪和弧光漂移",
                "cue": context(cues, w["start"], w["end"]),
                "observed": [],
                "trace": [],
                "cycles": [],
                "turns": [],
                "stops": [],
                "features": dict.fromkeys(
                    ("advance", "amplitude", "frequency", "dwell")
                ),
                "evidence": {
                    "shape": "unknown",
                    "observations": len(a),
                    "periodic": False,
                },
            }
        elif (item["cue"] or {}).get("label") == "other":
            item.update(label="other", reason="讲解指向四类以外的手法")
        if (
            item["label"] == "unknown"
            and (item["cue"] or {}).get("label") == "straight"
        ):
            item["reason"] = (
                "局部换向与直线讲解冲突"
                if item["evidence"]["periodic"]
                else "校正后推进方向不稳定，不能仅凭讲解判定直线"
            )
        item["evidence"].update(stats)
        item.update(
            start=w["start"],
            end=w["end"],
            timing=w.get("timing", {"samples": 0, "marks": []}),
        )
        if compare:
            item["baseline"] = {k: w[k] for k in ("label", "reason")}
            item["baseline"]["observations"] = len(w["observed"])
            item["baseline"]["shape"] = w["evidence"]["shape"]
            item["baseline_xy"] = [p[:3] for p in w["observed"]]
        if item["evidence"].get("advance_segment"):
            item["support_interval"] = [
                item["evidence"]["advance_segment"][k] for k in ("start", "end")
            ]
        if w.get("view"):
            item["view"] = w["view"]
            if w["view"].get("activity") in ("展示", "讲解", "无关") and item["trace"]:
                item["evidence"]["scene_disagreement"] = True
                continuation = bool(
                    i
                    and valid[i - 1]
                    and _joins(data[i - 1], a, min(size))
                    and item["evidence"].get("advance_segment")
                    and out[-1]["label"] == "straight"
                    and out[-1]["evidence"]["shape"] == "straight"
                    and stats.get("halo_support", 0) > 0.65
                    and stats.get("area_variation", 0) > 0.08
                )
                if continuation:
                    item["evidence"]["continuous_advance"] = True
                    item["reason"] = "同镜头内局部直线推进，讲解支持"
                elif (
                    not item["cue"] or item["evidence"]["shape"] != item["cue"]["label"]
                ):
                    item.update(label="unknown", reason="画面解读与运动证据不一致")
        out.append(item)
    return out


def outputs(rec):
    return rec.work / "motion" / VERSION


def report(rec, uid=""):
    from ..files import key, read

    rows = rec.clips()
    folder = outputs(rec)
    if uid:
        row = rows[key(uid)]
        path = folder / (uid + ".json")
        if not path.is_file():
            return None
        result = read(path)
        return result if result["sha256"] == row["sha256"] else None
    # Load only the light summaries when browsing the sample list.
    index = []
    for path in sorted((folder / "index").glob("*.json")):
        r = read(path)
        if r["id"] in rows and r["sha256"] == rows[r["id"]]["sha256"]:
            index.append(r)
    return {"labels": LABELS, "version": VERSION, "clips": index}


def speed_notices(rec, video, parts):
    """Run the optional OCR dependency in isolation. Never infer unedited time."""
    import json
    import os
    import subprocess
    import sys

    if not parts:
        return
    for item in parts:
        item["timing"] = {"samples": 0, "marks": []}
    dependencies = rec.study / "00_protocol" / "models" / "ocr-deps"
    if not dependencies.is_dir():
        return
    try:
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "nexarm_fastrua.weld_rua.studio.motion_speed",
                str(video),
            ],
            input=json.dumps([[s["start"], s["end"]] for s in parts]),
            env=dict(
                os.environ,
                PYTHONPATH=str(dependencies)
                + os.pathsep
                + os.environ.get("PYTHONPATH", ""),
            ),
            text=True,
            capture_output=True,
            check=True,
            timeout=60 + len(parts) * 8,
        )
        results = json.loads(process.stdout.strip().splitlines()[-1])
        for part, timing in zip(parts, results, strict=True):
            part["timing"] = timing
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        import logging

        logging.getLogger(__name__).warning("倍速提示 OCR 不可用", exc_info=True)


def run(rec, uid, update=lambda **kw: None):
    from ..files import key, read, save
    from . import scenes
    from .motion_track import remeasure

    row = rec.clips()[key(uid)]
    video = rec.video(uid, row)
    total = float(row["end"] - row["start"])

    def tick(t):
        update(stage="track", step=int(t), total=round(total), second=t)

    previous_path = rec.work / "motion" / BASE_VERSION / (uid + ".json")
    previous = read(previous_path) if previous_path.is_file() else None
    fixed = bool(
        previous
        and previous.get("sha256") == row["sha256"]
        and previous.get("id") == uid
    )
    text = scenes.report(rec, uid)
    if fixed:
        size = previous["size"]
        windows = previous["segments"]
        count = previous["detected"]
    else:
        size, points = scan(video, tick)
        count = len(points)
        windows = analyze(size, points, text)
    if windows:
        update(stage="refine", step=0, total=round(total))
        # Use the original seed positions where available, even if the
        # previous analysis rejected an entire window as a reflection.
        guides = [
            {
                "start": w["start"],
                "end": w["end"],
                "observed": w.get("baseline_xy") or w["observed"],
            }
            for w in windows
        ]
        data = remeasure(
            video,
            guides,
            lambda t: update(stage="refine", step=int(t), total=round(total), second=t),
        )
        if not any(len(a) for a in data):
            raise ValueError("原片时间轴无可匹配观测，保留已有分析记录")
    else:
        data = []
    update(stage="classify", step=round(total), total=round(total))
    parts = refine(size, windows, data, text, compare=fixed)
    if not fixed:
        update(stage="timing")
        speed_notices(rec, video, parts)
    brief = {
        "id": uid,
        "title": row.get("title") or uid,
        "sha256": row["sha256"],
        "size": size,
        "version": VERSION,
        "seconds": total,
        "timebase": "video_pts_seconds",
        "detected": count,
        "baseline_version": BASE_VERSION if fixed else None,
        "segments": [
            {
                k: s[k]
                for k in (
                    "start",
                    "end",
                    "label",
                    "reason",
                    "features",
                    "timing",
                    "baseline",
                    "support_interval",
                )
                if k in s
            }
            for s in parts
        ],
    }
    directory = outputs(rec)
    save(
        directory / (uid + ".json"),
        {
            **brief,
            "segments": parts,
            "scene_version": text.get("version"),
            "observed_columns": [
                "t_s",
                "x_px",
                "y_px",
                "corrected_x_px",
                "corrected_y_px",
            ],
            "trace_columns": ["t_s", "s_px", "d_px", "advance_px_s", "dwell_elapsed_s"],
            "cycles_columns": ["start_s", "end_s", "amplitude_px", "frequency_hz"],
        },
    )
    save(directory / "index" / (uid + ".json"), brief)
    return uid


if __name__ == "__main__":
    import argparse

    from .records import Records

    parser = argparse.ArgumentParser(
        description="Recognize motion in registered recordings"
    )
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args()
    rec = Records()
    for uid in args.ids:
        run(rec, uid)
        print(
            uid,
            [(round(p["start"], 1), p["label"]) for p in report(rec, uid)["segments"]],
            flush=True,
        )
