"""Bounded research jobs. Only named project operations may be run from the page."""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import sys
import threading
import time

from ... import ROOT
from ..files import digest, inside, key, load_rows, read, save


def training_text(rec, directory, include=None):
    """Use reviewed train split captions. Never promote a visual proxy to a motion label."""
    rows = load_rows(rec.archive / "text.jsonl")
    if include is not None:
        rows = [row for row in rows if row["id"] in include]
    used = []
    for row in rows:
        if row["split"] != "train":
            continue
        notes = rec.annotation(row["id"])["latest"]
        notes = [
            notes[k]
            for k in ("before", "during", "after")
            if k in notes
            and notes[k]["trainable"]
            and notes[k]["clip_sha256"] == row["sha256"]
        ]
        if notes:
            used += notes
            row["caption"] = " ".join(
                f"{n['start']:.2f}–{n['end']:.2f} s · {n['condition']}。{n['text']} 依据为{n['reason']}"
                for n in notes
            )
            row["revisions"] = [n["revision"] for n in notes]
    if not used and include is None:
        return rec.archive
    directory.mkdir()
    for row in rows:
        image = inside(directory, row["image"])
        image.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(inside(rec.archive, row["image"]), image)
    save(directory / "text.jsonl", rows, lines=True)
    save(directory / "notes.json", used)
    return directory


def image_from_request(rec, body, directory):
    from PIL import Image

    image = body.get("image")
    if not image:
        return rec.image(body["id"])
    data = base64.b64decode(image, validate=True)
    with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as photo:
        if photo.width * photo.height > 8_000_000 or min(photo.size) < 16:
            raise ValueError("工件图像尺寸不在 16 px 至 800 万像素范围内")
        photo.thumbnail((1024, 1024))
        photo.convert("RGB").save(directory / "input.png")
    return directory / "input.png"


def quantity(body, name, minimum, maximum):
    n = int(body[name])
    if not minimum <= n <= maximum:
        raise ValueError(f"数值范围为 {minimum}–{maximum}")
    return n


class Jobs:
    def __init__(self, rec):
        self.rec = rec
        self.lock = threading.Lock()
        self.active = None
        self.recent = []
        self.thread = None

    def start(self, body):
        job = body.get("job")
        if job not in (
            "extract",
            "discover",
            "recognize",
            "video_train",
            "agent_train",
            "generate",
            "train",
            "pilot",
            "ppo",
        ):
            raise ValueError("未知研究操作")
        with self.lock:
            if self.active is not None:
                raise ValueError("已有研究任务正在执行，请查看进度")
            now = time.time_ns()
            self.active = {
                "id": "JOB-" + str(now),
                "job": job,
                "status": "running",
                "start": now / 1e9,
                "source": key(body.get("id", "library")),
                "total": body.get("iterations") or body.get("epochs"),
            }
            self.thread = threading.Thread(
                target=self.run, args=(body, str(now)), daemon=True
            )
            self.thread.start()
            return dict(self.active)

    def update(self, **item):
        with self.lock:
            self.active.update(item)
            save(
                self.rec.work / "jobs" / self.active["id"] / "status.json", self.active
            )

    def state(self):
        with self.lock:
            active = dict(self.active) if self.active else None
            recent = list(self.recent)
        if active and active.get("stage") == "agent_extract":
            path = self.rec.work / "agent-runs" / key(active["corpus"]) / "status.json"
            if path.is_file():
                active["agent_progress"] = read(path)
        if active and active.get("stage") == "interpret":
            path = self.rec.work / "jobs" / active["id"] / "decoding.json"
            if path.exists():
                active.update(read(path))
        return {
            "active": active,
            "recent": recent,
            "running": self.rec.progress(active),
            "now": time.time(),
        }

    def command(self, output, *args):
        self.update(stage=args[0])
        with (output / "process.log").open("a", encoding="utf8") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "nexarm_fastrua.weld_rua",
                    *map(str, args),
                ],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                check=True,
                env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3"),
            )

    def execute(self, body, stamp, directory):
        if body["job"] == "agent_train":
            from .agent_runs import get as policy_record

            previous = policy_record(self.rec)
            if previous and (
                previous["status"] == "running"
                or (previous.get("control") or {}).get("status") == "running"
            ):
                raise ValueError("策略正在训练")
            corpus = key(body["corpus"])
            uid = "WLD-VLA-" + stamp
            self.update(stage="agent_train", output=uid)
            with (directory / "process.log").open("a", encoding="utf8") as stream:
                source_dir = self.rec.work / "agent-runs" / corpus
                current = (
                    read(source_dir / "graph.json").get("schema")
                    if (source_dir / "graph.json").is_file()
                    else None
                )
                if body.get("rebuild") or current != "skill-topology-v2":
                    source = corpus
                    corpus = "WLD-AGENT-" + stamp
                    self.update(stage="agent_extract", corpus=corpus)
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "nexarm_fastrua.weld_rua.experience.agent"
                            if body.get("rebuild")
                            else "nexarm_fastrua.weld_rua.experience.consolidate",
                            source,
                            corpus,
                        ],
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                        env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3"),
                    )
                for args in ([], ["--control"]):
                    self.update(stage="agent_control" if args else "agent_train")
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "nexarm_fastrua.weld_rua.learning.graph_vla",
                            corpus,
                            uid,
                            "--epochs",
                            str(quantity(body, "epochs", 1, 50)),
                            *args,
                        ],
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                        env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3"),
                    )
            return uid
        if body["job"] == "video_train":
            from .video_runs import get

            last = get(self.rec)
            if last and last["status"] == "running":
                raise ValueError("视频训练仍在运行")
            uid = "WLD-VIDEO-" + stamp
            self.update(stage="video_train", output=uid)
            with (directory / "process.log").open("a", encoding="utf8") as stream:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "nexarm_fastrua.weld_rua.learning.video_fit",
                        uid,
                        key(body["version"]),
                        "--epochs",
                        str(quantity(body, "epochs", 1, 50)),
                    ],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                    env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3"),
                )
            return uid
        if body["job"] == "recognize":
            from .technique import run

            return run(self.rec, body["id"], self.update)

        from ..experience.graph import CONDITIONS, GEOMETRIES

        rec = self.rec
        if body["job"] in ("extract", "discover"):
            from .discovery import run

            return run(self, directory, body if body["job"] == "extract" else None)
        if body["job"] == "ppo":
            model = rec.model(body["model"])
            seed = quantity(body, "seed", 0, 2147483647)
            iterations = quantity(body, "iterations", 1, 1200)
            mode = body["feedback"]
            if mode not in ("prior", "phase", "plain", "end"):
                raise ValueError("无效策略目标")
            out = rec.root / f"WLD-PPO-{mode}-{seed}-{stamp}"
            self.update(output=out.name)
            self.command(
                directory,
                "transfer",
                "--predictions",
                model / "all.jsonl",
                "--out",
                out,
                "--seed",
                seed,
                "--iterations",
                iterations,
                "--skill-weight",
                0 if mode == "plain" else 1,
                "--feedback",
                "end" if mode == "end" else "phase",
                *(["--knowledge", rec.dataset] if mode == "prior" else []),
            )
            return out.name
        if not (rec.base / "model.safetensors").is_file():
            raise ValueError("此服务器未挂载 Fast-RUA 基础模型")
        if body["job"] == "pilot":
            from .pilot import run

            return run(self, directory)
        common = [
            "--data",
            rec.dataset,
            "--base",
            rec.base,
            "--device",
            "cuda",
            "--fraction",
            ".305",
        ]
        if body["job"] == "train":
            epochs = quantity(body, "epochs", 1, 30)
            out = rec.root / ("WLD-RUA-" + stamp)
            self.update(output=out.name)
            captions = training_text(rec, directory / "captions")
            self.command(
                directory,
                "train",
                *common,
                "--init",
                rec.root / key(rec.config["baseline"]),
                "--nf4",
                "--captions",
                captions,
                "--epochs",
                epochs,
                "--exp-weight",
                ".5",
                "--action-lr",
                ".00004",
                "--vlm-scale",
                ".25",
                "--out",
                out,
            )
            self.command(
                directory,
                "predict",
                *common,
                "--trained",
                out,
                "--out",
                out / "all.jsonl",
            )
            return out.name
        model = rec.model(body["model"])
        source = rec.samples()[key(body["id"])]
        left, right = float(body["left"]), float(body["right"])
        length = float(body["length"])
        task = body["instruction"]
        if (
            not 0.05 < left < right < 0.95
            or not 60 <= length <= 360
            or not isinstance(task, str)
            or not 1 <= len(task.strip()) <= 320
            or body["geometry"] not in GEOMETRIES
            or body["condition"] not in CONDITIONS
        ):
            raise ValueError("请核对指令、几何、工件长度和变化区间")
        uid = "GEN-" + stamp
        self.update(output=uid)
        out = rec.work / "generations" / uid
        out.mkdir(parents=True)
        im = image_from_request(rec, body, out)
        save(
            out / "input.json",
            {
                "image_id": source["id"],
                "custom_image": bool(body.get("image")),
                "sha256": digest(im),
            },
        )
        save(
            out / "query.json",
            {
                "id": uid,
                "geometry": body["geometry"],
                "condition": body["condition"],
                "seam_mm": length,
                "region": [left, right],
                "instruction": task.strip(),
            },
        )
        self.command(
            directory,
            "infer",
            *common,
            "--trained",
            model,
            "--image",
            im,
            "--query",
            out / "query.json",
            "--out",
            out / "result.json",
        )
        return uid

    def run(self, body, stamp):
        d = self.rec.work / "jobs" / ("JOB-" + stamp)
        try:
            self.update(stage="prepare")
            result = self.execute(body, stamp, d)
            self.update(status="complete", end=time.time(), output=result)
        except Exception as exc:  # noqa: BLE001 - persist worker failures before releasing the queue
            if isinstance(exc, ValueError) and not isinstance(exc, KeyError):
                message = str(exc)[:250]
            else:
                message = "处理未完成，请检查本次任务的服务器日志"
            self.update(status="error", error=message, end=time.time())
            import traceback

            with (d / "process.log").open("a", encoding="utf8") as f:
                traceback.print_exc(file=f)
        finally:
            with self.lock:
                self.recent = [self.active, *self.recent[:19]]
                self.active = None
