"""Run a trained residual policy on the local process model and stream its actual states.

All coordinates are in the fixture frame, not in an arm controller's base frame.
This code has no communication path to a physical robot.
"""

from __future__ import annotations

import time

import numpy as np

from ..files import key, read, save
from .records import checksum

GEOMETRY = {
    "straight": "平板对接",
    "diagonal": "板面对角",
    "arc": "圆弧标线",
    "s_curve": "S 形标线",
    "ring": "管板环缝",
    "fillet": "T 形角接",
    "vertical": "内角立缝",
    "incline": "倾斜角接",
    "lap": "搭接",
}


def prepare(records, request):
    from ..transfer.space import frame, retarget

    name = request.get("geometry")
    if name not in GEOMETRY:
        raise ValueError("未知几何类型")
    length = float(request["length"])
    if not 60 <= length <= 360:
        raise ValueError("仿真工件长度范围为 60–360 mm")
    model = records.model(request["model"])
    row = records.prediction(model, request["id"])
    if not all(row["mask"]):
        raise ValueError("此轨迹缺少空间或工具轴观测，不支持三维执行")
    mapped = retarget(row["reference"], name, length, row["mask"])
    fixture = frame([0.0], name, length)[4].scene()
    fixture.update(
        root=mapped["root_mm"],
        tip=mapped["xyz_mm"],
        axis=mapped["axis"],
        steps=len(row["reference"]) - 1,
        dt=row["duration"] / (len(row["reference"]) - 1),
    )
    return (
        model,
        row,
        {
            "scene": fixture,
            "geometry": name,
            "length": length,
            "source": row["id"],
            "model": model.name,
            "duration": row["duration"],
            "reference": row["reference"],
            "region": row["region"],
            "probe_hits": mapped["probe_hits"],
            "kind": "simulation",
        },
    )


def targets(records, row):
    """Per-phase local prior for reward reporting. Never look up a test target."""
    import torch

    from ..experience.motion import features

    operator = records.samples()[row["id"]]["operator"] if row["id"] in records.samples() else None
    candidates = [
        r
        for r in records.samples().values()
        if r["split"] == "train"
        and r["operator"] != operator
        and r["condition"] == row["condition"]
        and all(r["mask"])
    ]
    group = [r for r in candidates if r["geometry"] == row["geometry"]]
    if not group:
        raise ValueError("此源几何没有可用的训练先验，请改用无经验目标的策略")
    ft = features(
        torch.tensor([r["q"] for r in group], dtype=torch.float32),
        torch.tensor([r["region"] for r in group], dtype=torch.float32),
    )
    row["target_features"] = ft.median(dim=0).values.tolist()
    row["prior_ids"] = [r["id"] for r in group]


def run(records, request, send):
    import torch

    from ..experience.motion import describe
    from ..transfer.ppo import Residual, rollout
    from ..transfer.space import retarget, screening

    model, row, initial = prepare(records, request)
    policy = records.policy(model, request["policy"])
    info = read(policy / "result.json")
    seed = int(request.get("seed", 71236))
    response = float(request.get("response", 0.65))
    if not 0 <= seed < 2**31 or not 0.4 <= response <= 0.95:
        raise ValueError("无效仿真参数")
    if info.get("prior_sha256"):
        if info["prior_sha256"] != checksum(records.dataset / "demonstrations.jsonl"):
            raise ValueError("经验示范版本不符")
        targets(records, row)
    net = Residual()
    net.load_state_dict(torch.load(policy / "residual.pt", weights_only=True, map_location="cpu"))
    net.eval()
    runid = "SIM-" + str(time.time_ns())
    initial.update(
        run=runid,
        policy=policy.name,
        weights=checksum(policy / "residual.pt"),
        prior_ids=row.get("prior_ids", []),
        prior=row.get("target_features"),
        response=response,
        seed=seed,
    )
    send("scene", initial)
    events = []
    scene = initial["scene"]

    def observe(i, pos, correction, alpha):
        local = pos[0].tolist()
        mapped = retarget([local, local], initial["geometry"], initial["length"], row["mask"])
        xyz = mapped["xyz_mm"][0]
        err = np.asarray(xyz) - scene["tip"][i]
        state = {
            "step": i,
            "t": i * scene["dt"],
            "actual": local,
            "xyz": xyz,
            "axis": mapped["axis"][0],
            "compensation": correction[0].tolist(),
            "error_mm": err.tolist(),
            "norm_mm": float(np.linalg.norm(err)),
            "probe": bool(mapped["probe_hits"]),
            "response": float(alpha[0, 0]),
        }
        events.append(state)
        send("state", state)

    started = time.perf_counter()
    scores, actual = rollout(
        net,
        [row],
        seed,
        skill_weight=info["skill_weight"],
        feedback=info.get("feedback", "terminal"),
        observe=observe,
        response=response,
    )
    result = {
        "run": runid,
        "scores": scores,
        "states": len(events),
        "spatial": screening([r["xyz"] for r in events]),
        "ade_mm": float(np.mean([r["norm_mm"] for r in events])),
        "features": describe(actual[0].numpy(), row["region"], row["mask"]),
        "time_s": time.perf_counter() - started,
    }
    save(
        records.work / "simulations" / (runid + ".json"),
        {"initial": initial, "events": events, "result": result},
    )
    send("complete", result)


def simulation_path(records, uid):
    if not key(uid).startswith("SIM-"):
        raise ValueError("无效仿真记录")
    return records.work / "simulations" / (uid + ".json")
