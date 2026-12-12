"""Build a self-contained, immutable scientific record. Never execute a learned action."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from .experience.graph import ONTOLOGY, graph, measure, prior, validate_pairs
from .experience.motion import (
    FEATURE_NAMES,
    FEATURES,
    SCALE,
    N,
    feature_mask,
    features,
    paired_difference,
)
from .files import ARTIFACTS, DEFAULT, VERSION, digest, key, load_rows, read, save
from .transfer.space import retarget, screening

SERIES = ("demo", "reference", "baseline", "corrected")


def study_metrics(inputs, outputs):
    """Common coordinates for all comparisons. Pair effects are differences of differences."""
    mask = torch.tensor([p["mask"] for p in inputs], dtype=torch.bool)
    if not mask[:, :3].all() or len(inputs) % 2:
        raise ValueError("三维评估缺少观测或示范未配对")
    region = torch.tensor([p["region"] for p in inputs], dtype=torch.float32)
    length = torch.tensor([p["seam_mm"] for p in inputs])
    truth = torch.tensor([p["q"] for p in inputs], dtype=torch.float32)
    ft = features(truth, region)
    valid = feature_mask(mask)
    scale = truth.new_tensor(SCALE)
    result = {}
    per_row = {}
    for name, trajectories in outputs.items():
        q = torch.tensor(trajectories, dtype=torch.float32)
        if q.shape != truth.shape or not torch.isfinite(q).all():
            raise ValueError("预测形状或数值无效")
        fp = features(q, region)
        e = ((q - truth)[:, :, :3]).norm(dim=-1) * length[:, None]
        f = (fp - ft).abs().mean(dim=1) / scale
        delta = (paired_difference(fp) - paired_difference(ft)).abs() / scale
        avail = valid[::2] & valid[1::2]
        result[name] = {
            "local_ade_mm": float(e.mean()),
            "local_p95_mm": float(torch.quantile(e, 0.95)),
            "feature_mae": float(f[valid].mean()),
            "pair_mae": float(delta[avail].mean()),
            "by_feature": [
                float(delta[:, j][k].mean()) if k.any() else None for j, k in enumerate(avail.T)
            ],
        }
        per_row[name] = e.numpy()
    return result, per_row


def clips(archive, out):
    if not archive:
        return None
    summary = read(archive / "summary.json")
    key(summary["version"])
    ledger = load_rows(archive / "ledger.jsonl")
    if len(ledger) != summary["segments"]:
        raise ValueError("视频片段数不一致")
    captions = {r["id"]: r["split"] for r in load_rows(archive / "text.jsonl")}
    for row in ledger:
        row["text_split"] = captions.get(row["id"])
        if row["quality"] in ("whole", "partial", "image"):
            row["points"] = read(archive / "evidence" / (key(row["id"]) + ".json"))
        if row["text_split"] and row["split"] != row["text_split"]:
            raise ValueError("图文分组不符")
    save(out / ARTIFACTS["index"], ledger, lines=True)
    return dict(**summary, text=dict(Counter(captions.values())), items=ledger)


def examine(data, trained, transfer, baseline=None):
    rows = load_rows(data / "demonstrations.jsonl")
    pairs = validate_pairs(rows)
    holdout = [r for pair in pairs for r in pair if r["split"] == "test"]
    if not holdout:
        raise ValueError("缺少独立留出数据")
    report, rl = read(trained / "result.json"), read(transfer / "result.json")
    demos_sha = digest(data / "demonstrations.jsonl")
    if report["data_sha256"] != demos_sha:
        raise ValueError("训练记录指向其他数据")
    preds = {r["id"]: r for r in load_rows(trained / "predictions.jsonl")}
    replay = {r["id"]: r for r in load_rows(transfer / "rollouts.jsonl")}
    expected = {r["id"] for r in holdout}
    if expected != set(replay) or expected != set(preds):
        raise ValueError("策略评估记录与留出集不同")
    for row in holdout:
        p = replay[row["id"]]
        if any(row[k] != p[k] for k in ("pair", "kind", "region", "geometry", "mask", "side", "split")):
            raise ValueError("回放与示范来源不符")
        if not np.allclose(p["reference"], preds[row["id"]]["reference"], atol=1e-5, rtol=0):
            raise ValueError("参考轨迹与所选模型不符")
    if (trained / "all.jsonl").exists() and digest(trained / "all.jsonl") != rl["predictions_sha256"]:
        raise ValueError("迁移输入摘要不符")
    trajectories = {name: [replay[r["id"]][name] for r in holdout] for name in SERIES[1:]}
    model_comparison = None
    if baseline:
        model_comparison = read(baseline / "result.json")
        if model_comparison["data_sha256"] != demos_sha:
            raise ValueError("轨迹对照模型使用了其他示范")
        other = {r["id"]: r["reference"] for r in load_rows(baseline / "predictions.jsonl")}
        trajectories["standalone"] = [other[r["id"]] for r in holdout]
    metrics, errors = study_metrics(holdout, trajectories)
    return pairs, holdout, report, rl, model_comparison, replay, metrics, errors


def scenes(out, holdout, replay, bank, errors):
    catalog = []
    (out / "scenes").mkdir()
    with (out / ARTIFACTS["curves"]).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "kind",
                "series",
                "i",
                "time_s",
                "progress",
                "lateral_over_L",
                "height_over_L",
                "work_rad",
                "travel_rad",
                "x_mm",
                "y_mm",
                "z_mm",
                "tool_x",
                "tool_y",
                "tool_z",
                "probe_hit",
            ]
        )
        for i, r in enumerate(holdout):
            uid = key(r["id"])
            p = replay[uid]
            measured = next(e for e in bank if e["pair"] == r["pair"])
            datum = {
                "id": uid,
                "pair": r["pair"],
                "geometry": r["geometry"],
                "side": r["side"],
                "kind": r["kind"],
                "condition": r["condition"],
                "seam_mm": r["seam_mm"],
            }
            catalog.append(datum)
            scene = dict(
                **datum,
                region=r["region"],
                events=r["events"],
                features=r["features"],
                description=r["description"],
                reason=r.get("reason"),
                observed=r["mask"],
                relation=measured,
                graph=graph(r, prior(bank, r)),
                series={},
            )
            for name in SERIES:
                q = r["q"] if name == "demo" else p[name]
                duration = r["duration"] if name == "demo" else p["duration"]
                path = retarget(q, r["geometry"], r["seam_mm"], r["mask"])
                scene["series"][name] = dict(
                    q=[[v if ok else None for v, ok in zip(point, r["mask"])] for point in q],
                    duration=duration,
                    **path,
                )
                for j, (point, xyz) in enumerate(zip(q, path["xyz_mm"])):
                    angles = path["axis"][j] if path["axis"] else [None] * 3
                    flag = None if path["probe_hits"] is None else int(j in path["probe_hits"])
                    writer.writerow(
                        [
                            uid,
                            r["kind"],
                            name,
                            j,
                            round(duration * j / (N - 1), 6),
                            *scene["series"][name]["q"][j],
                            *xyz,
                            *angles,
                            flag,
                        ]
                    )
            scene["errors_mm"] = {k: arr[i].round(6).tolist() for k, arr in errors.items()}
            scene["kinematics"] = screening(scene["series"]["corrected"]["xyz_mm"])
            save(out / "scenes" / (uid + ".json"), scene)
    return catalog


def publish(
    data: Path,
    trained: Path,
    transfer: Path,
    out: Path,
    *,
    archive=None,
    collection=None,
    baseline=None,
    compare=(),
    activate=False,
):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    key(out.name)
    pairs, held, model, rl, other, replay, metrics, errors = examine(data, trained, transfer, baseline)
    comparisons = []
    for run in compare:
        report = read(run / "result.json")
        if report["predictions_sha256"] != rl["predictions_sha256"]:
            raise ValueError("残差对照组的模型预测来源不同")
        comparisons.append(dict(id=run.name, **report))
    if model.get("caption_sha256") and (
        not archive or digest(archive / "text.jsonl") != model["caption_sha256"]
    ):
        raise ValueError("图文来源摘要不一致")
    history = {
        "trajectory": load_rows(trained / "epochs.jsonl"),
        "transfer": load_rows(transfer / "epochs.jsonl"),
        "baseline": load_rows(baseline / "epochs.jsonl") if baseline else [],
    }
    bank = measure(pairs)
    save(out / ARTIFACTS["evidence"], bank, lines=True)
    save(out / ARTIFACTS["history"], history)
    catalog = scenes(out, held, replay, bank, errors)
    collection_plan = None
    if collection:
        collection_plan = read(collection / "plan.json")
        for k in ("plan", "track"):
            name = ARTIFACTS[k]
            copyfile(collection / name, out / name)
    summary = {
        "schema": VERSION,
        "id": out.name,
        "source": data.name,
        "kind": held[0]["kind"],
        "pairs": len(pairs),
        "operators": len({a["operator"] for a, b in pairs}),
        "heldout": len(held),
        "model_id": trained.name,
        "transfer_id": transfer.name,
        "baseline_id": baseline.name if baseline else None,
        "model": model,
        "transfer": rl,
        "baseline": other,
        "metrics": metrics,
        "comparisons": comparisons,
    }
    save(out / ARTIFACTS["results"], summary)
    archive_data = clips(archive, out)
    artifacts = [k for k, p in ARTIFACTS.items() if (out / p).is_file() or k in ("manifest", "bundle")]
    save(
        out / "dashboard.json",
        dict(
            **summary,
            collection=collection_plan,
            history=history,
            archive=archive_data,
            items=catalog,
            ontology=ONTOLOGY,
            feature_names=FEATURE_NAMES,
            features=FEATURES,
            artifacts=artifacts,
        ),
    )
    hashes = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    save(out / ARTIFACTS["manifest"], {"schema": VERSION, "id": out.name, "files": hashes})
    with ZipFile(out / ARTIFACTS["bundle"], "x", ZIP_DEFLATED) as z:
        for file in [*hashes, ARTIFACTS["manifest"]]:
            z.write(out / file, file)
    if activate:
        if out.resolve().parent != (DEFAULT / "releases").resolve():
            raise ValueError("快照目录不在当前项目下")
        save(DEFAULT / "current.json", {"release": out.name, "hash": hashes["dashboard.json"]})
    return {
        "release": out.name,
        "heldout": len(held),
        "files": len(hashes),
        "metrics": metrics,
        "active": activate,
    }
