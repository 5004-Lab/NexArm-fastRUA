"""Single-GPU LIBERO rollouts and simulator rewards for the RL workbench."""
from functools import lru_cache
import importlib.util
import json
import subprocess
import threading
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


class BatchRequest(BaseModel):
    task: str = "libero_spatial_t0"
    seed: int = Field(default=0, ge=0, le=9999)
    turns: int = Field(default=20, ge=1, le=40)
    samples: int = Field(default=1, ge=1, le=8)


@lru_cache(maxsize=3)
def resources(interval):
    modules = {name: importlib.util.find_spec(name) is not None for name in ("ray", "verl")}
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"], check=True, text=True,
                                capture_output=True, timeout=2)
        gpus = [{"name": name.strip(), "used_mib": int(used), "total_mib": int(total)}
                for name, used, total in (line.split(",") for line in result.stdout.splitlines())]
    except (OSError, subprocess.SubprocessError, ValueError):
        gpus = []
    return {"gpus": gpus, "modules": modules, "training_state": "未部署 27B GRPO 多节点训练",
            "model": "Fast-RUA-4B-SFT", "perception": "SAM3"}


class RolloutRuns:
    def __init__(self, directory, lock, tasks, start_trial, read_trial, stop_trial):
        self.directory = directory
        self.lock = lock
        self.tasks = tasks
        self.start_trial = start_trial
        self.read_trial = read_trial
        self.stop_trial = stop_trial
        self.current = None
        self.cancel = threading.Event()
        self.router = APIRouter(prefix="/api/rl")
        self.router.add_api_route("/status", self.status, methods=["GET"])
        self.router.add_api_route("/start", self.start, methods=["POST"])
        self.router.add_api_route("/stop", self.stop, methods=["POST"])

    def active(self):
        return self.current is not None and self.current["state"] == "running"

    def save(self, batch):
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / (batch["id"] + ".json")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")
        temporary.replace(target)

    def status(self, id: str | None = None):
        if id is not None and (not id.isascii() or not id.isdecimal() or len(id) > 24):
            raise HTTPException(404, "采样记录不存在")
        with self.lock:
            # Read at most the most recent 30 completed job summaries.
            paths = sorted(self.directory.glob("*.json"), reverse=True)[:30]
            history = []
            for path in paths:
                item = json.loads(path.read_text(encoding="utf-8"))
                if item["state"] == "running" and (not self.current or item["id"] != self.current["id"]):
                    item["state"] = "interrupted"
                history.append(item)
            if id and (self.directory / (id + ".json")).is_file():
                batch = next((item for item in history if item["id"] == id), None)
                if batch is None:
                    batch = json.loads((self.directory / (id + ".json")).read_text(encoding="utf-8"))
                    if batch["state"] == "running":
                        batch["state"] = "interrupted"
            else:
                if id:
                    raise HTTPException(404, "采样记录不存在")
                batch = history[0] if history else None
            active = self.active()
        return {"active": active, "batch": batch, "resources": resources(int(time.monotonic()) // 5),
                "history": [{key: item[key] for key in ("id", "task", "seed", "state")} for item in history]}

    def start(self, request: BatchRequest):
        if request.task not in self.tasks() or request.seed + request.samples > 10000:
            raise HTTPException(400, "请选择有效的 LIBERO 任务和种子范围")
        with self.lock:
            if self.active():
                raise HTTPException(409, "已经有一组采样正在运行")
            batch = {**request.model_dump(), "id": str(time.time_ns()), "state": "running",
                     "started_at": time.time(), "trials": []}
            trial = self.start_trial(request, batch["id"], 0)
            batch["trials"].append(trial)
            self.current = batch
            self.cancel.clear()
            self.save(batch)
            threading.Thread(target=self.run, args=(batch, request), name="libero-rollouts", daemon=True).start()
            return {"id": batch["id"]}

    def run(self, batch, request):
        try:
            while True:
                time.sleep(.5)
                with self.lock:
                    trial = batch["trials"][-1]
                    result = self.read_trial(trial["id"])
                    if result is None:
                        continue
                    trial.update(result)
                    if self.cancel.is_set():
                        batch["state"] = "stopped"
                        break
                    if trial["reward"] is None:
                        batch["state"] = "failed"
                        break
                    if len(batch["trials"]) == request.samples:
                        batch["state"] = "completed"
                        break
                    batch["trials"].append(self.start_trial(request, batch["id"], len(batch["trials"])))
                    self.save(batch)
        except (HTTPException, OSError, ValueError) as error:
            with self.lock:
                batch.update(state="failed", error=getattr(error, "detail", str(error)))
        finally:
            with self.lock:
                batch["finished_at"] = time.time()
                self.save(batch)

    def stop(self):
        with self.lock:
            if self.active():
                self.stop_trial(self.current["id"])
                self.cancel.set()
        return {"stopped": True}
