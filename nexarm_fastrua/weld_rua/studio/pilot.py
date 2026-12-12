"""A small, isolated pass through the same dataset, SFT, prediction and PPO code."""

from __future__ import annotations

import shutil
import time
from collections import Counter

from ..files import digest, inside, load_rows, read, save
from .records import catalog, checksum, index, log_rows, pick

BUDGET = {"prepare": 4, "warmup": 48, "tune": 3, "predict": 10, "residual": 80}


def cohort(rec):
    # Fixed rule, independent of any measured model error. Use one whole and
    # one partial sequence from each pre-existing image/text split.
    captions = {r["id"]: r for r in load_rows(rec.archive / "text.jsonl")}
    videos = []
    for split in ("train", "val"):
        for quality in ("whole", "partial"):
            matches = sorted(
                uid
                for uid, r in rec.clips().items()
                if r["quality"] == quality
                and r["split"] == split
                and uid in captions
                and captions[uid]["split"] == split
                and r.get("profile")
                and r.get("span")
            )
            if not matches:
                raise ValueError("当前清单缺少可分组的二维片段")
            uid = matches[0]
            src = rec.clips()[uid]
            if src["sha256"] != captions[uid]["sha256"]:
                raise ValueError("视频和图文版本不一致")
            videos.append(pick(src, "id source_id split quality span sha256"))
    if {v["source_id"] for v in videos if v["split"] == "train"} & {
        v["source_id"] for v in videos if v["split"] == "val"
    }:
        raise ValueError("训练和验证使用了同一部原片")
    # Each simulated operator supplies one A/B pair on the same curved workpiece.
    selected = []
    for operator in sorted({r["operator"] for r in rec.samples().values()}):
        rows = [
            r
            for r in rec.samples().values()
            if r["kind"] == "simulation" and r["operator"] == operator and r["geometry"] == "arc"
        ]
        if rows:
            first = min(r["pair"] for r in rows)
            selected.extend(r for r in rows if r["pair"] == first)
    from ..experience.graph import validate_pairs

    pairs = validate_pairs(selected)
    if Counter(a["split"] for a, b in pairs) != {"train": 3, "val": 1, "test": 1}:
        raise ValueError("小样本流程需三组训练、一组验证和一组留出配对")
    return videos, selected


def prepare(rec, directory, update):
    from ..experience.graph import export
    from ..learning.train import text_records
    from .jobs import training_text

    videos, rows = cohort(rec)
    data = directory / "samples"
    for i, v in enumerate(videos, 1):
        path = rec.video(v["id"])
        if not path.is_file():
            raise ValueError("缺少原始视频")
        update(done=i)
    captions = training_text(rec, directory / "captions", {v["id"] for v in videos})
    text = text_records(captions)
    if len(text) != len(videos):
        raise ValueError("视频和图文数量不一致")
    for row in rows:
        path = inside(data, row["image"])
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rec.image(row["id"]), path)
    pairs, _ = export(rows, data)
    meta = {
        "budget": BUDGET,
        "videos": videos,
        "pairs": [pick(a, "pair operator geometry split") for a, b in pairs],
        "data_sha256": digest(data / "demonstrations.jsonl"),
        "text_sha256": digest(captions / "text.jsonl"),
    }
    save(directory / "pilot.json", meta)
    return data, captions


def run(worker, directory):
    from ..publish import examine
    from ..transfer.space import retarget

    rec = worker.rec

    def stage(name):
        worker.update(phase=name, phase_start=time.time(), done=0, total=BUDGET[name])

    stage("prepare")
    data, captions = prepare(rec, directory, worker.update)
    warm = directory / "warmup"
    tune = directory / "tune"
    residual = directory / "residual"
    command = worker.command
    stage("warmup")
    command(directory, "train", "--data", data, "--epochs", BUDGET["warmup"], "--out", warm)
    shared = ["--data", data, "--base", rec.base, "--device", "cuda", "--fraction", ".305"]
    stage("tune")
    command(
        directory,
        "train",
        *shared,
        "--nf4",
        "--init",
        warm,
        "--captions",
        captions,
        "--epochs",
        BUDGET["tune"],
        "--exp-weight",
        ".5",
        "--action-lr",
        ".00004",
        "--vlm-scale",
        ".25",
        "--out",
        tune,
    )
    stage("predict")
    command(directory, "predict", *shared, "--trained", tune, "--out", tune / "all.jsonl")
    stage("residual")
    command(
        directory,
        "transfer",
        "--predictions",
        tune / "all.jsonl",
        "--knowledge",
        data,
        "--iterations",
        BUDGET["residual"],
        "--seed",
        81,
        "--out",
        residual,
    )
    _, held, model, policy, _, replay, metrics, _ = examine(data, tune, residual, warm)
    result = []
    for row in held:
        pred = replay[row["id"]]
        points = {
            name: retarget(q, row["geometry"], row["seam_mm"], row["mask"])["xyz_mm"]
            for name, q in {
                "target": row["q"],
                **{k: pred[k] for k in ("reference", "baseline", "corrected")},
            }.items()
        }
        result.append({"id": row["id"], "side": row["side"], "paths": points})
    save(
        directory / "evaluation.json",
        {
            "trials": result,
            "metrics": metrics,
            "selected": model["selected"]["epoch"],
            "policy_step": policy["selected"],
            "predictions": len(load_rows(tune / "all.jsonl")),
        },
    )
    worker.update(done=BUDGET["residual"])
    return directory.name


def _runs(rec):
    return [
        d
        for d in catalog(rec.work / "jobs", "JOB-", "status.json")
        if read(d / "status.json").get("job") == "pilot"
    ]


def _verified(directory, name, expected):
    path = inside(directory, name)
    if checksum(path) != expected:
        raise ValueError("训练记录和输入版本不一致")
    return path


def frame(rec, run, uid):
    directory = next((d for d in _runs(rec) if d.name == run), None)
    if directory is None:
        raise FileNotFoundError
    meta = read(directory / "pilot.json")
    source = _verified(directory, "captions/text.jsonl", meta["text_sha256"])
    return rec.verified_frame(source.parent, uid)


def _predictions(directory, meta):
    """Match each prediction with the exact demonstration used by this run."""
    file = directory / "tune/all.jsonl"
    if not file.is_file():
        return []
    data = _verified(directory, "samples/demonstrations.jsonl", meta["data_sha256"])
    demos = index(data)
    result = []
    for row in log_rows(file):
        original = demos[row["id"]]
        result.append(
            {
                **pick(row, "id pair side split duration reference"),
                "target": original["q"],
                "seam_mm": original["seam_mm"],
            }
        )
    return result


def report(rec, uid, active):
    recent = _runs(rec)
    ids = [d.name for d in recent]
    if uid and uid not in ids:
        raise FileNotFoundError
    if not ids:
        return {"runs": [], "current": None}
    directory = recent[ids.index(uid)] if uid else recent[0]
    status = read(directory / "status.json")
    if status["status"] == "running" and (active or {}).get("id") != directory.name:
        status["status"] = "interrupted"

    def optional(name):
        path = directory / name
        return read(path) if path.is_file() else None

    meta = optional("pilot.json")
    captions = []
    if meta:
        source = _verified(directory, "captions/text.jsonl", meta["text_sha256"])
        captions = [pick(r, "id split caption scope revisions") for r in index(source).values()]
    logs = {
        stage: log_rows(directory / stage / "epochs.jsonl") for stage in ("warmup", "tune", "residual")
    }
    predictions = _predictions(directory, meta) if meta else []
    trained = optional("tune/result.json")
    if trained and (
        trained["data_sha256"] != meta["data_sha256"]
        or trained["caption_sha256"] != meta["text_sha256"]
    ):
        raise ValueError("模型训练版本和小样本清单不一致")
    phase = status.get("phase")
    if phase in logs:
        status["done"] = len(logs[phase])
    elif phase == "predict":
        status["done"] = len(predictions)
    return {
        "runs": ids,
        "current": directory.name,
        "status": status,
        "budget": BUDGET,
        "meta": meta,
        "captions": captions,
        "predictions": predictions,
        "model": pick(trained, "backend lora_rank nf4 trainable action_lr initial_caption_nll")
        if trained
        else None,
        "logs": logs,
        "steps": log_rows(directory / "tune/steps.jsonl"),
        "result": optional("evaluation.json"),
        "now": time.time(),
    }
