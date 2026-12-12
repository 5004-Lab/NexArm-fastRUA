"""Collection schedule and synthetic pairs. Only the simulator knows the analytic law."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from ..files import digest, encode, save
from .graph import GEOMETRIES
from .motion import PHASES, N, describe

NAMES = {"straight": "直线", "diagonal": "斜线", "arc": "圆弧", "s_curve": "S 形", "ring": "环形"}
EXTRA = ["source", "track", "seam_mm", "description", "reason", "reviewer", "reviewed"]


def schedule():
    for k in range(5):
        for shape in GEOMETRIES[:3]:
            for rep in range(1, 5):
                code = f"H{k + 1:02}-{shape}-{rep:02}"
                # Counterbalance A/B order. Pairing does not imply chronological order.
                for side in "AB" if (k + rep) % 2 else "BA":
                    yield {
                        "id": code + "-" + side,
                        "pair": code,
                        "operator": code[:3],
                        "process": "GMAW",
                        "geometry": shape,
                        "side": side,
                        "split": ("train", "train", "train", "val", "test")[k],
                        "condition": "uniform" if side == "A" else "width_step",
                        "left": 0.30,
                        "right": 0.70,
                    }


def plan(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    rows = list(schedule())
    # Never overwrite a filled experimental record. These are blank templates.
    with (folder / "collection-template.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + EXTRA)
        w.writeheader()
        w.writerows(rows)
    (folder / "track-template.csv").write_text(
        "time_s,s_mm,lateral_mm,height_mm,work_rad,travel_rad\n", encoding="utf-8"
    )
    summary = {
        "operators": 5,
        "geometries": 3,
        "repetitions": 4,
        "conditions": 2,
        "planned": len(rows),
        "pairs": len(rows) // 2,
        "proposal": "GMAW",
        "splits": {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")},
    }
    save(folder / "plan.json", summary)
    return summary


def events(q, region, duration):
    # A spatial event keeps its observed duration instead of warping every phase to 1/3.
    s = np.asarray(q)[:, 0]
    crossings = [np.flatnonzero(s >= p) for p in region]
    if any(len(i) == 0 for i in crossings):
        raise ValueError("示范未经过目标事件区间")
    cuts = [0, *(int(i[0]) for i in crossings), len(s) - 1]
    if min(np.diff(cuts)) < 3:
        raise ValueError("事件区间采样过少")
    return [
        {
            "phase": phase,
            "start": round(duration * i / (len(s) - 1), 5),
            "end": round(duration * j / (len(s) - 1), 5),
        }
        for phase, i, j in zip(PHASES, cuts, cuts[1:])
    ]


def observation(geometry, condition, bounds, seed):
    """Render the empty workpiece only. Never draw the target action into the input."""
    rng = np.random.default_rng(seed)
    canvas = np.clip(rng.normal(174, 4, (192, 288, 3)), 0, 255).astype(np.uint8)
    s = np.linspace(0, 1, 220)
    y = {"straight": s * 0, "diagonal": 82 * (0.5 - s), "arc": 42 * np.sin(np.pi * s) - 20}[geometry]
    w = np.full(len(s), 3)
    if condition == "width_step":
        w[(s >= bounds[0]) & (s < bounds[1])] += 4
    border = np.column_stack([24 + 240 * s, 96 + y - w])
    contour = np.concatenate([border, np.column_stack([24 + 240 * s, 96 + y + w])[::-1]])
    cv2.fillPoly(canvas, [contour.astype(np.int32)], (53, 48, 38))
    cv2.circle(canvas, tuple(border[0].astype(int)), 6, (42, 122, 192), -1)
    return canvas


def synthetic(folder: Path, seed=42):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in schedule():
        op = int(task["operator"][-2:])
        profile = (0.0, -0.08, 0.08, -0.04, 0.04)[op - 1]
        pair_seed = int(hashlib.sha256((str(seed) + task["pair"]).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(pair_seed)
        geometry = task["geometry"]
        action = task["side"] == "B"
        region = np.array([0.28, 0.70]) + rng.uniform(-0.044, 0.044, 2)
        region = np.round(region, 4).tolist()
        t = np.linspace(0.0, 1.0, N)
        # Fictional signal generator: not a welding procedure.
        gate = lambda z, region=region: (
            0.5 * (np.tanh(32 * (z - region[0])) - np.tanh(32 * (z - region[1])))
        )
        rate = 1.0 - 0.24 * action * gate(t) + 0.022 * np.cos(2 * np.pi * t)
        s = np.r_[0.0, (0.5 * (rate[1:] + rate[:-1])).cumsum()]
        s /= s[-1]
        k = GEOMETRIES.index(geometry)
        w = gate(s) * action
        lateral = (0.011 + 0.002 * k) * (1 + profile + 0.38 * w) * np.sin(2 * np.pi * (4 + k) * t)
        height = 0.045 + 0.003 * k + 0.004 * w + 0.0008 * np.sin(2 * np.pi * t)
        work = 0.04 * np.sin(2 * np.pi * (4 + k) * t) * (1 + 0.35 * w)
        travel = 0.12 - 0.035 * w + 0.004 * k + profile * 0.08
        q = np.column_stack([s, lateral, height, work, travel]).round(7)
        item = {k: v for k, v in task.items() if k not in ("left", "right")}
        for name in ("id", "operator", "pair"):
            item[name] = "SIM-" + task[name]
        item.update(
            kind="simulation",
            group=item["operator"],
            process="simulation",
            region=region,
            mask=[True] * 5,
            seam_mm=140.0,
            duration=8.0,
            q=q.tolist(),
            source_hash=hashlib.sha256(encode([item["id"], seed]).encode()).hexdigest(),
            description="仿真条件变化段" if action else "仿真基准段",
            instruction="在仿真中沿接头生成一次连续运枪轨迹。",
            events=events(q, region, 8.0),
        )
        item["features"] = describe(q, region, item["mask"])
        item["image"] = "images/" + item["id"] + ".png"
        path = folder / item["image"]
        path.parent.mkdir(exist_ok=True)
        img = observation(geometry, task["condition"], region, pair_seed)
        path.write_bytes(cv2.imencode(".png", img)[1].tobytes())
        item["image_hash"] = digest(path)
        rows.append(item)
    return rows
