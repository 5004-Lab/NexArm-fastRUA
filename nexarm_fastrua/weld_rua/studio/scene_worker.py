"""Two independent, resumable CPU/GPU consumers of the studio's verified media."""

from __future__ import annotations

import argparse
import gc
import time
import traceback
from pathlib import Path

from ..files import DEFAULT, read, save
from . import scenes
from .perception import Speech, interpret_shot, shots
from .records import Records


class Worker:
    def __init__(self, rec, models, role):
        self.rec = rec
        self.models = models
        self.role = role
        self.home = scenes.folder(rec.work)
        self.engine = None
        self.completed = set()
        self.failed = {}
        self.items = {}
        self.last_refresh = 0.0
        self.precision = "nf4"
        self.last_active = time.time()

    def update(self, status, row=None, second=0.0):
        save(
            self.home / (self.role + ".json"),
            {
                "model": {
                    "video": scenes.VISION,
                    "audio": scenes.SPEECH,
                    "subtitles": scenes.OCR,
                }[self.role],
                "status": status,
                "updated": time.time(),
                "current": row["id"] if row else None,
                "second": round(second, 3),
                "total": len(self.items),
                "done": sorted(self.completed),
                "failed": sorted(self.failed),
                "version": scenes.VERSION,
            },
        )

    def refresh(self):
        if time.time() - self.last_refresh < 25:
            return
        rows = {k: r for k, r in self.rec.clips().items() if r["kind"] == "archive_rgb"}
        self.completed.intersection_update(rows)
        for uid, row in rows.items():
            if self.items.get(uid, {}).get("sha256") == row["sha256"]:
                continue
            self.completed.discard(uid)
            data = scenes.lookup(self.rec.work, self.role, row["sha256"])
            if data and data["complete"]:
                self.completed.add(uid)
        self.items = rows
        self.last_refresh = time.time()

    def focus(self):
        f = self.home / "priority.json"
        if not f.is_file():
            return None
        info = read(f)
        uid = info["id"]
        if (
            uid not in self.completed
            and self.failed.get(uid, 0) < time.time()
            and self.items.get(uid, {}).get("sha256") == info["sha256"]
            and time.time() - info["time"] < 1800
        ):
            return uid
        return None

    def choose(self):
        self.refresh()
        uid = self.focus()
        if uid:
            return self.items[uid]
        todo = (
            v
            for k, v in self.items.items()
            if k not in self.completed and self.failed.get(k, 0) < time.time()
        )
        # Finish small clips first, while alternating teaching originals and archived examples.
        return min(
            todo,
            key=lambda r: (
                bool(r.get("dataset") == "teaching") != (len(self.completed) % 3 != 2),
                r["end"] - r["start"],
                r["id"],
            ),
            default=None,
        )

    def gpu_busy(self):
        jobs = self.rec.work / "jobs"
        latest = max(jobs.glob("JOB-*/status.json"), default=None)
        if latest and time.time() - latest.stat().st_mtime < 300:
            job = read(latest)
            if job.get("status") == "running" and job.get("job") in (
                "discover",
                "extract",
                "train",
                "generate",
                "pilot",
                "ppo",
            ):
                return True
        import torch

        if not torch.cuda.is_available():
            return True
        free, total = torch.cuda.mem_get_info()
        if self.engine is not None:
            return free < 700 * 1024**2
        if free < 5100 * 1024**2:
            return True
        self.precision = "bf16" if free >= 13 * 1024**3 else "nf4"
        torch.cuda.set_per_process_memory_fraction(
            min(0.54, (free - 850 * 1024**2) / total)
        )
        return False

    def release(self):
        if self.engine is not None and self.role == "video":
            import torch

            self.engine = None
            gc.collect()
            torch.cuda.empty_cache()

    def process(self, row):
        uid = row["id"]
        sha = row["sha256"]
        self.update("reading", row)
        path = self.rec.video(uid, row)
        output = scenes.result_path(self.rec.work, self.role, sha)
        record = {"version": scenes.VERSION, "sha256": sha, "complete": False}
        if self.role == "subtitles":
            from .subtitles import Captions

            self.update("recognizing", row)
            if self.engine is None:
                self.engine = Captions()
            record.update(captions=self.engine.read(path), model=scenes.OCR)
        elif self.role == "audio":
            self.update("transcribing", row)
            if self.engine is None:
                self.engine = Speech(self.models)
            record.update(transcript=self.engine.transcribe(path), model=scenes.SPEECH)
        else:
            from .interpret import Interpreter

            if self.engine is None:
                self.update("loading", row)
                self.engine = Interpreter(self.models / scenes.VISION, self.precision)
            record.update(model=scenes.VISION, precision=self.precision, windows=[])
            previous = scenes.lookup(self.rec.work, self.role, sha)
            if previous and previous.get("precision") == self.precision:
                record["windows"] = previous["windows"]
            windows = record["windows"]
            for i, (a, b, frames) in enumerate(shots(path)):
                if i < len(windows) and windows[i]["start"] == round(a, 4):
                    continue
                if self.gpu_busy():
                    self.release()
                    return
                self.update("analyzing", row, a)
                window = interpret_shot(self.engine, a, b, frames, None)
                windows[i:] = [window]
                save(output, record)
                self.update("analyzing", row, b)
                if self.focus() not in (None, uid):
                    return
            if not any(w.get("text") for w in windows):
                record["windows"] = []
                save(output, record)
                raise ValueError("没有可解析的连续画面")
            record["missing_windows"] = sum("error" in w for w in windows)
        record.update(complete=True, finished=time.time())
        save(output, record)
        self.completed.add(uid)
        self.failed.pop(uid, None)
        self.update("ready", row, row["end"] - row["start"])
        print(self.role, uid, "complete", flush=True)

    def run(self):
        while True:
            row = self.choose()
            if row is None:
                self.update("idle")
                if time.time() - self.last_active > 60:
                    self.release()
                time.sleep(8)
                continue
            if self.role == "video" and self.gpu_busy():
                self.update("waiting", row)
                self.release()
                time.sleep(12)
                continue
            self.last_active = time.time()
            try:
                self.process(row)
            except Exception as exc:  # noqa: BLE001 - isolate a failed clip and allow a later retry
                traceback.print_exc()
                self.release()
                self.failed[row["id"]] = time.time() + 300
                self.update("retry", row)
                time.sleep(15 if "memory" in str(exc).lower() else 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["video", "audio", "subtitles"])
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    worker = Worker(
        Records(root=args.root, study=args.root.parent),
        args.models or args.root.parent / "00_protocol" / "models",
        args.role,
    )
    worker.run()
