"""Bounded research jobs. Only named project operations may be run from the page."""

from __future__ import annotations

import shutil
import threading
import time

from ..files import inside, key, load_rows, read, save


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


class Jobs:
    def __init__(self, rec):
        self.rec = rec
        self.lock = threading.Lock()
        self.active = None
        self.recent = []
        self.thread = None

    def start(self, body):
        job = body.get("job")
        if job not in ("extract", "discover"):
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
        if active and active.get("stage") == "interpret":
            path = self.rec.work / "jobs" / active["id"] / "decoding.json"
            if path.exists():
                active.update(read(path))
        return {"active": active, "recent": recent, "running": [], "now": time.time()}

    def execute(self, body, stamp, directory):
        from .discovery import run

        return run(self, directory, body if body["job"] == "extract" else None)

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
