"""Isolated WELD-001 reader. Never exposes arbitrary paths, a shell or the robot."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from ipaddress import IPv4Address
from pathlib import Path
from threading import Lock
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua import ROOT
from nexarm_fastrua.lab_data import line, read, write
from nexarm_fastrua.weld_figures import FIG
from nexarm_fastrua.weld_research import (
    ACTION,
    EVAL,
    JOINT,
    NOTES,
    PILOT,
    RAW,
    STUDY,
    TRACKS,
    TRAIN,
    WORK,
)
from nexarm_fastrua.weld_rua import viewer

DOWNLOAD = {
    "dataset": ACTION / "WLD-ACTION-v001.zip",
    "pilot": PILOT / "dataset.zip",
    "lora": TRAIN / "adapter.zip",
    "evaluation": EVAL / "WLD-EVAL-v001.csv",
    "figures": FIG / "WLD-FIGURES-v001.zip",
    "history": TRAIN / "metrics.jsonl",
    "sources": RAW / "index.json",
    "report": STUDY,
    "reader": ACTION / "reader-audit.json",
    "upstream": WORK / "08_logs/upstream-check.log",
}
for i in range(1, 4):
    for ext in ["svg", "png", "pdf"]:
        name = f"WLD-F0{i}.{ext}"
        DOWNLOAD[name] = FIG / name


def prepare():
    tmp = DOWNLOAD["dataset"].with_suffix(".partial")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as out:
        for path in sorted(ACTION.rglob("*")):
            if path.is_file() and path.suffix in {".jpg", ".json", ".jsonl"}:
                out.write(path, path.relative_to(ACTION))
        out.write(WORK / "00_protocol/source_manifest.json", "source_manifest.json")
    tmp.replace(DOWNLOAD["dataset"])
    return read(STUDY)


BUILD = Lock()


def annotations(key):
    records = {}
    for file in sorted((NOTES / key).glob("WLD-K-*.json"), reverse=True):
        row = read(file)
        records.setdefault(row["phase"], row)
    return records


def note_revision(key, payload, track):
    text = {}
    for field in ["phase", "condition", "action", "reason", "exception", "reviewer"]:
        value = payload.get(field, "")
        if not isinstance(value, str) or len(value) > 500:
            raise ValueError("请使用不超过 500 字的文本")
        text[field] = value.strip()
    if text["phase"] not in ["起始段", "跟踪段", "结束段"] or not all(
        text[k] for k in ["condition", "action", "reason"]
    ):
        raise ValueError("请填写阶段、观察条件、动作和依据")
    if payload.get("include") and (
        track["split"] != "train"
        or not any(
            r["passed"] and r["split"] == "train" and r["clip"] == track["id"]
            for r in read(STUDY)["actions"]["ledger"]
        )
    ):
        raise ValueError("留出来源的知识不能写入训练语料")
    if payload.get("include") and not text["reviewer"]:
        raise ValueError("审核后写入需要填写审核人")
    folder = NOTES / key
    folder.mkdir(exist_ok=True)
    revision = "WLD-K-" + str(time.time_ns())
    record = dict(
        **text,
        track=key,
        version=revision,
        video=track["video"],
        time=track["range"],
        included=payload.get("include") is True,
        created=time.time(),
    )
    write(folder / (revision + ".json"), record)
    return record


def supplement():
    # A separate snapshot protects both the training inputs and the held-out split.
    src = [
        json.loads(v)
        for v in (ACTION / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    used = []
    for row in src:
        notes = annotations(row["id"].rsplit("-", 1)[0])
        approved = [
            notes[k]
            for k in ("起始段", "跟踪段", "结束段")
            if k in notes and notes[k]["included"]
        ]
        if approved:
            guidance = [
                {
                    v: k[v]
                    for v in ["phase", "condition", "action", "reason", "exception"]
                }
                for k in approved
            ]
            row["messages"][1]["content"][-1]["text"] += (
                "\n焊工审核的经验提示（仅仿真）" + line(guidance)
            )
            row["meta"]["knowledge"] = [k["version"] for k in approved]
            used.extend(approved)
    if not used:
        raise ValueError("尚无经审核且对应训练动作的经验")
    code = "WLD-KSFT-" + str(time.time_ns())
    folder = WORK / "04_dataset" / code
    folder.mkdir()
    (folder / "train.jsonl").write_text(
        "".join(line(x) + "\n" for x in src), encoding="utf-8"
    )
    write(folder / "knowledge.json", used)
    (folder / "val.jsonl").write_bytes((ACTION / "val.jsonl").read_bytes())
    (folder / "images").mkdir()
    for f in (ACTION / "images").glob("*.jpg"):
        (folder / "images" / f.name).write_bytes(f.read_bytes())
    with (WORK / "08_logs" / (code + ".log")).open("w") as log:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "nexarm_fastrua.weld_protocol",
                "--repo",
                str(WORK / "00_protocol/Fast-RUA"),
                "--processor",
                str(WORK / "00_protocol/Qwen3.8-27B-processor"),
                "--folder",
                str(folder),
            ],
            cwd=ROOT,
            check=False,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise ValueError("已保留标注，官方数据读取检查未通过。请查阅 " + code + ".log")
    tmp = folder / "snapshot.tmp"
    with ZipFile(tmp, "w", ZIP_DEFLATED) as out:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".jpg", ".json", ".jsonl"}:
                out.write(path, path.relative_to(folder))
        out.write(WORK / "00_protocol/source_manifest.json", "source_manifest.json")
    tmp.replace(folder / (code + ".zip"))
    return {"id": code, "count": len(used)}


class Archive:
    """Keep all source material, manual notes and original publication figures addressable."""

    def __init__(self, server):
        self.server = server
        self.media = server.media
        self.reply = server.reply

    def get(self, page, query):
        key = query.get("id", "")
        data = self.server.data
        if page in viewer.PAGES:
            return viewer.respond(self, page, key, query.get("release"))
        if data is None:
            return self.reply({"error": "当前为离线研究快照"}, 404)
        if page == "overview":
            sources = read(RAW / "index.json")
            extra = (
                read(RAW / "supplement.json")
                if (RAW / "supplement.json").exists()
                else {}
            )
            for s in sources:
                if s["asset"] == extra.get("asset"):
                    s["supplement"] = extra
                s["available"] = (RAW / "preview" / (s["asset"] + ".mp4")).is_file()
                if s["available"]:
                    s["preview"] = "ready"
            audit = ACTION / "reader-audit.json"
            return self.reply(
                dict(
                    **data,
                    sources=sources,
                    key=self.server.token,
                    reader=read(audit) if audit.exists() else None,
                    checked=DOWNLOAD["upstream"].is_file()
                    and "Train length index:"
                    in DOWNLOAD["upstream"].read_text(encoding="utf8"),
                    snapshots=[
                        p.name
                        for p in sorted(
                            (WORK / "04_dataset").glob("WLD-KSFT-*"), reverse=True
                        )
                        if (p / (p.name + ".zip")).is_file()
                    ],
                )
            )
        if page == "download":
            if re.fullmatch("WLD-KSFT-[0-9]{16,22}", key):
                return self.media(WORK / "04_dataset" / key / (key + ".zip"), True)
            return self.media(DOWNLOAD[key], True)
        if page == "figure" and key.endswith(".svg"):
            return self.media(DOWNLOAD[key])
        if page in ("video", "original"):
            s = next(x for x in read(RAW / "index.json") if x["asset"] == key)
            if page == "original":
                return self.media(RAW / "video" / s["filename"], True)
            preview = RAW / "preview" / (key + ".mp4")
            return self.media(
                preview if preview.is_file() else RAW / "video" / s["filename"]
            )
        if page == "examples":
            return self.reply(
                [
                    {
                        "id": row["id"],
                        "part": part,
                        "clip": row["meta"]["clip"],
                        "aug": row["meta"]["aug"],
                        "original": row["meta"]["original"],
                        "label": row["messages"][-1]["content"],
                        "prompt": row["messages"][0]["content"][-1]["text"],
                    }
                    for part in ["train", "val"]
                    for row in map(
                        json.loads,
                        (PILOT / (part + ".jsonl"))
                        .read_text(encoding="utf-8")
                        .splitlines(),
                    )
                ]
            )
        if page == "example" and re.fullmatch("[a-z][0-9]+-[0-9]+-[0-9]+-[0-9]+", key):
            return self.media(PILOT / "images" / (key + ".jpg"))
        if page == "actions":
            rows = [
                dict(part=part, **json.loads(v))
                for part in ["train", "val"]
                for v in (ACTION / (part + ".jsonl"))
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            return self.reply(rows)
        tr = next(c for c in data["clips"] if c["asset"] == key)
        if page == "track":
            return self.reply(
                dict(**read(TRACKS / (key + ".json")), notes=annotations(key))
            )
        if page == "csv":
            return self.media(TRACKS / (key + ".csv"), True)
        if page == "frame":
            return self.media(PILOT / tr["sample"])
        if page == "simulation" and query.get("joint") in JOINT:
            return self.reply(
                read(PILOT / "replay" / (tr["id"] + "-" + query["joint"] + ".json"))
            )

        return self.reply({"error": "无对应记录"}, 404)

    def post(self, page, body):
        if page == "knowledge":
            track = next(
                c for c in self.server.data["clips"] if c["asset"] == body["id"]
            )
            return self.reply(note_revision(track["asset"], body, track))
        if page == "snapshot":
            if not BUILD.acquire(blocking=False):
                return self.reply({"error": "已有标注正在整理"}, 409)
            try:
                return self.reply(supplement())
            finally:
                BUILD.release()
        return self.reply({"error": "无法保存"}, 422)


def main():
    import uvicorn

    from nexarm_fastrua.weld_rua.studio.api import create_app

    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", type=IPv4Address, default=IPv4Address("127.0.0.1"))
    parser.add_argument("--allow-client", type=IPv4Address, action="append", default=[])
    parser.add_argument("--port", type=int, default=13006)
    parser.add_argument(
        "--methods-root", type=Path, help="只读加载指定的三阶段研究存档"
    )
    parser.add_argument(
        "--live-root", type=Path, help="加载当前研究目录，允许独立于前期实验部署"
    )
    args = parser.parse_args()
    if args.bind.is_unspecified or (
        not args.bind.is_loopback
        and (not args.bind.is_private or not args.allow_client)
    ):
        parser.error("Private interface and --allow-client IP required on LAN")
    if args.methods_root and args.live_root:
        parser.error("离线存档和研究目录只能选择一种")
    if args.methods_root:
        viewer.lookup(args.methods_root)
    from nexarm_fastrua.weld_rua.files import DEFAULT

    if not args.methods_root and not args.live_root:
        args.live_root = DEFAULT
    data = None
    if (
        args.live_root
        and args.live_root.resolve() == DEFAULT.resolve()
        and STUDY.is_file()
    ):
        data = read(STUDY)
    app = create_app(
        str(args.bind),
        args.port,
        list(map(str, args.allow_client)),
        live_root=args.live_root,
        methods_root=args.methods_root,
        legacy=Archive,
        data=data,
    )
    uvicorn.run(
        app,
        host=str(args.bind),
        port=args.port,
        proxy_headers=False,
        access_log=False,
        timeout_graceful_shutdown=4,
    )


if __name__ == "__main__":
    main()
