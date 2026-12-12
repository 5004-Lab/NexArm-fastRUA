"""Batch entry point for an independent library, without a running HTTP service."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .files import encode, read, save
from .studio.discovery import run
from .studio.media import ingest
from .studio.records import Records


def main():
    cli = argparse.ArgumentParser(description="操作经验发现智能体")
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--base", type=Path)
    cli.add_argument("videos", type=Path, nargs="*")
    args = cli.parse_args()
    rec = Records(root=args.root, study=args.root.resolve().parent, base=args.base)
    folder = rec.work / "jobs" / ("JOB-" + str(time.time_ns()))
    folder.mkdir(parents=True)
    items = []
    for path in args.videos:
        files = (
            sorted(
                p
                for p in path.rglob("*")
                if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"}
            )
            if path.is_dir()
            else [path]
        )
        for file in files:
            try:
                items.append(ingest(rec, file, file.name))
            except (ValueError, OSError) as e:
                items.append({"file": file.name, "error": str(e)})
            print(encode(items[-1]), flush=True)
    save(folder / "intake.json", items)
    if args.videos and not any("id" in item for item in items):
        raise SystemExit("全部视频导入失败，详见 " + str(folder / "intake.json"))

    class Agent:
        def update(self, **step):
            print(encode(step), flush=True)

    agent = Agent()
    agent.rec = rec
    run(agent, folder)
    result = read(folder / "discovery.json")
    print(encode(result["counts"]), folder / "discovery.json")
    if result["warning"]:
        print(result["warning"])


if __name__ == "__main__":
    main()
