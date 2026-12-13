"""Video discovery, action training and streaming simulation in one research workspace."""

from __future__ import annotations

import http.client
import secrets
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Literal

_MUJOCO_LOCK = threading.Lock()
_MUJOCO_CONN: http.client.HTTPConnection | None = None


def _mujoco_request(method: str, path: str, body: bytes | None = None, timeout: int = 25) -> bytes:
    """Thread-safe persistent loopback HTTP proxy to the single-threaded MuJoCo EGL daemon."""
    global _MUJOCO_CONN
    headers = {"Content-Type": "application/json"} if body is not None else {}
    with _MUJOCO_LOCK:
        for attempt in range(2):
            try:
                if _MUJOCO_CONN is None or _MUJOCO_CONN.sock is None:
                    _MUJOCO_CONN = http.client.HTTPConnection("127.0.0.1", 5008, timeout=timeout)
                _MUJOCO_CONN.timeout = timeout
                _MUJOCO_CONN.request(method, path, body=body, headers=headers)
                resp = _MUJOCO_CONN.getresponse()
                data = resp.read()
                if resp.status >= 400:
                    raise ValueError(data.decode("utf-8", errors="ignore")[:200])
                return data
            except Exception:
                if _MUJOCO_CONN is not None:
                    try:
                        _MUJOCO_CONN.close()
                    except Exception:
                        pass
                    _MUJOCO_CONN = None
                if attempt == 1:
                    raise
    return b""

from fastapi import FastAPI, Request, Response
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from ... import ROOT
from ..files import DEFAULT, encode, key, load_rows, read
from ..viewer import PAGES
from . import scenes, teaching
from .jobs import Jobs
from .records import Records, checksum, log_rows
from .simulation import GEOMETRY, prepare, run, simulation_path


def experiment(rec, model, policy, profiles=False):
    import numpy as np

    from ..experience.motion import FEATURE_NAMES
    from ..publish import examine

    base = rec.root / key(rec.config["baseline"])
    _, rows, report, rl, standalone, replay, metrics, errors = examine(
        rec.dataset, model, policy, base
    )
    if profiles:
        from .records import index

        predicted = index(base / "predictions.jsonl")
    sample_metrics = []
    for i, r in enumerate(rows):
        sample_metrics.append(
            {
                "id": r["id"],
                "pair": r["pair"],
                "geometry": r["geometry"],
                "operator": r["operator"],
                "side": r["side"],
                "length": r["seam_mm"],
                "ade": {name: float(e[i].mean()) for name, e in errors.items()},
            }
        )
        if profiles:
            # Use exactly the trajectories that passed examine(), in their original time order.
            trial = replay[r["id"]]
            series = {
                name: trial[name] for name in ("reference", "baseline", "corrected")
            }
            series.update(target=r["q"], standalone=predicted[r["id"]]["reference"])
            sample_metrics[-1]["xy"] = {
                name: [point[:2] for point in path] for name, path in series.items()
            }
    # Recompute aggregate scores from compatible, completed runs, including failed comparisons
    # only if their full test set has the same sample identifiers and same model digest.
    group_results = []
    for cfg in rec.policies(model):
        compared = rec.root / cfg["name"]
        played = {r["id"]: r for r in load_rows(compared / "rollouts.jsonl")}
        if set(played) != set(replay):
            continue
        target = np.asarray([r["q"] for r in rows])
        run = np.asarray([played[r["id"]]["corrected"] for r in rows])
        ref = np.asarray([played[r["id"]]["reference"] for r in rows])
        lengths = np.asarray([r["seam_mm"] for r in rows])[:, None]
        group_results.append(
            {
                "name": compared.name,
                "seed": cfg["seed"],
                "iterations": cfg["iterations"],
                "selected": cfg["selected"],
                "skill": cfg["skill_weight"],
                "prior": bool(cfg.get("prior_sha256")),
                "feedback": cfg.get("feedback", "terminal"),
                "ade_mm": float(
                    np.mean(np.linalg.norm((run - target)[:, :, :3], axis=2) * lengths)
                ),
                "reference_mm": float(
                    np.mean(np.linalg.norm((run - ref)[:, :, :3], axis=2) * lengths)
                ),
                "feature": cfg["after"]["feature_mae"],
                "reward": cfg["after"]["reward"],
            }
        )
    return {
        "model": report,
        "policy": rl,
        "baseline": standalone,
        "metrics": metrics,
        "samples": sample_metrics,
        "operators": sorted({r["operator"] for r in rows}),
        "features": FEATURE_NAMES,
        "runs": group_results,
    }


class Studio:
    def __init__(self, records):
        self.rec = records
        self.jobs = Jobs(records)
        self.research = (records.dataset / "demonstrations.jsonl").is_file() and (
            records.root / key(records.config["model"]) / "all.jsonl"
        ).is_file()
        if self.research:
            import torch

            torch.set_num_threads(2)

    def get(self, h, page, q):
        rec = self.rec
        uid = q.get("id", "")
        if page == "overview":
            if self.research and q.get("scope") != "video":
                data = rec.overview()
            else:
                data = {"clips": rec.clip_list()}
            return h.reply(
                dict(
                    **data,
                    key=h.server.token,
                    geometry=GEOMETRY,
                    legacy=h.server.data is not None,
                    research=self.research,
                )
            )
        if page == "jobs":
            count = len(teaching.catalog(rec.work)["clips"])
            return h.reply(
                {
                    **self.jobs.state(),
                    "teaching_count": count,
                    "scenes": scenes.state(rec.work),
                }
            )
        if page == "scene":
            from .dataset import document

            result = scenes.report(rec, uid)
            return h.reply(dict(result, document=document(result)))
        if page == "agent-study":
            from .agent_runs import get as agent_study

            return h.reply(
                agent_study(rec, uid, q.get("part", "state"), q.get("epoch", ""))
            )
        if page == "mujoco-state":
            import json as _json
            try:
                raw = _mujoco_request("GET", "/state", timeout=6)
                return h.reply(_json.loads(raw.decode("utf-8")))
            except Exception as exc:
                return h.reply({"offline": True, "error": str(exc)})
        if page == "mujoco-frame":
            qual = q.get("q", "80")
            raw = _mujoco_request("GET", f"/frame.jpg?q={qual}", timeout=20)
            return Response(content=raw, media_type="image/jpeg")
        if page == "video-loop":
            from .video_runs import get, frame

            if q.get("part") == "frame":
                return h.media(frame(rec, uid, q.get("sample", "")))
            return h.reply(get(rec, uid, q.get("part", "state")))
        if page == "dataset":
            from .dataset import build

            return h.reply(build(rec))
        if page == "dataset-file":
            from .dataset import archive

            return h.media(archive(rec, uid), True)
        if page == "motion":
            from .technique import report as motion_report

            return h.reply(motion_report(rec, uid))
        if page == "teaching":
            return h.reply(rec.clip_list(teaching.catalog(rec.work)["clips"].values()))
        if page == "discovery":
            from .discovery import latest

            return h.reply(latest(rec, uid))
        if page == "video":
            return h.media(rec.video(uid, playback=True))
        if page == "clip":
            row = rec.clip(uid)
            return h.reply(row)
        if page == "detection":
            from .evidence import detection

            return h.reply(detection(rec, uid, float(q.get("time", 0)), q.get("run")))
        if not self.research:
            raise FileNotFoundError
        if page == "pilot":
            from .pilot import report

            return h.reply(report(rec, uid, self.jobs.state()["active"]))
        if page == "pilot-image":
            from .pilot import frame

            return h.media(frame(rec, q.get("run", ""), uid))
        if page == "pair":
            return h.reply(rec.dataset_pair(uid))
        if page == "image":
            if uid.startswith("GEN-"):
                file = rec.work / "generations" / key(uid) / "input.png"
                if checksum(file) != read(file.parent / "input.json")["sha256"]:
                    raise ValueError("图像版本不匹配")
                return h.media(file)
            return h.media(rec.image(uid))
        if page == "template":
            return h.media(
                rec.collection
                / {"plan": "collection-template.csv", "track": "track-template.csv"}[
                    uid
                ],
                True,
            )
        if page == "simulation":
            return h.media(simulation_path(rec, uid), True)
        if page == "replays":
            # Only enumerate saved runs. Reading the report never starts a rollout.
            folder = rec.work / "simulations"
            return h.reply(
                sorted(
                    (
                        f.stem
                        for f in folder.glob("SIM-*.json")
                        if f.stem[4:].isdigit() and not f.is_symlink() and f.is_file()
                    ),
                    reverse=True,
                )
            )
        model = rec.model(q.get("model"))
        if page == "model":
            return h.reply(rec.history(model.name))
        if page == "caption-image":
            return h.media(rec.caption_image(model, uid))
        if page == "prediction":
            return h.reply(rec.prediction(model, uid))
        if page == "scene":
            return h.reply(prepare(rec, {**q, "model": model.name})[2])
        if page == "download":
            files = {
                "ledger": rec.archive / "ledger.jsonl",
                "graphs": rec.dataset / "graphs.jsonl",
                "pairs": rec.dataset / "relations.jsonl",
                "demos": rec.dataset / "demonstrations.jsonl",
                "epochs": model / "epochs.jsonl",
                "samples": model / "all.jsonl",
                "protocol": model / "config.json",
                "text": rec.archive / "text.jsonl",
            }
            return h.media(files[uid], True)
        policy = rec.policy(model, q.get("policy") or rec.config["policy"])
        if page == "policy":
            return h.reply(
                {
                    "name": policy.name,
                    "info": read(policy / "result.json"),
                    "history": log_rows(policy / "epochs.jsonl"),
                }
            )
        if page == "experiments":
            return h.reply(
                experiment(rec, model, policy, profiles=q.get("profiles") == "1")
            )
        if page == "trial":
            from .records import index

            demo = rec.samples()[key(uid)]
            trial = dict(index(policy / "rollouts.jsonl")[uid])
            base = rec.root / key(rec.config["baseline"])
            trial.update(
                target=demo["q"],
                seam_mm=demo["seam_mm"],
                duration_demo=demo["duration"],
                standalone=index(base / "predictions.jsonl")[uid]["reference"],
            )
            return h.reply(trial)
        if page == "rollouts":
            return h.media(policy / "rollouts.jsonl", True)
        if page == "iterations":
            return h.media(policy / "epochs.jsonl", True)
        return h.reply({"error": "没有此研究接口"}, 404)


def state_stream(records, params):
    """Bridge simulation callbacks to ASGI's streaming iterator without a server playback delay."""
    import queue
    import threading
    import traceback

    events = queue.Queue()

    def send(kind, data):
        events.put((encode({"event": kind, "data": data}) + "\n").encode())

    def worker():
        try:
            run(records, params, send)
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            send(
                "error",
                str(exc) if isinstance(exc, ValueError) else "仿真输入无效或记录缺失",
            )
        except Exception:  # noqa: BLE001 - stream errors after response headers have been sent
            traceback.print_exc()
            send("error", "仿真中断，请查阅服务器日志")
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()
    yield from iter(events.get, None)


BASE = "/fastrua/rl"
WEB = ROOT / "nexarm_fastrua/web"
ASSETS = {
    "project.js",
    "project.css",
    "weld3d.js",
    "weld-three.js",
    "methods.js",
    "methods.css",
}


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[\w-]{1,90}$")


class Execute(Operation):
    model: str
    policy: str
    geometry: str
    length: float = Field(ge=60, le=360)
    seed: int = Field(default=71236, ge=0, lt=2147483648)
    response: float = Field(default=0.65, ge=0.4, le=0.95)


class Note(Operation):
    phase: Literal["before", "during", "after"]
    start: float
    end: float
    text: str
    reviewer: str
    condition: str
    primitive: Literal["advance", "weave", "pause", "lift", "orient"]
    reason: str
    reviewed: bool = False


class Recognize(Operation):
    job: Literal["recognize"]


class Extract(Operation):
    job: Literal["extract"]
    roi: tuple[float, float, float, float] | None = None


class Discover(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job: Literal["discover"]


class Generate(Operation):
    job: Literal["generate"]
    model: str
    image: str | None = Field(default=None, max_length=2000000)
    instruction: str = Field(min_length=1, max_length=320)
    geometry: str
    condition: str
    length: float = Field(ge=60, le=360)
    left: float = Field(gt=0.05, lt=0.95)
    right: float = Field(gt=0.05, lt=0.95)


class OnlineInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern="^WLD-VLA-[0-9]+$")
    code: str | None = None
    xy: list[tuple[float, float]] | None = Field(
        default=None, min_length=32, max_length=32
    )
    jpeg: str | None = None


class AgentTrain(BaseModel):
    rebuild: bool = False
    model_config = ConfigDict(extra="forbid")
    job: Literal["agent_train"]
    corpus: str = Field(pattern="^WLD-AGENT-[0-9]+$")
    epochs: int = Field(default=8, ge=1, le=50)


class VideoTrain(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job: Literal["video_train"]
    version: str = Field(pattern="^WLD-MOTION-[a-f0-9]{16}$")
    epochs: int = Field(default=8, ge=1, le=50)


class Pilot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job: Literal["pilot"]


class Tune(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job: Literal["train"]
    epochs: int = Field(ge=1, le=30)


class Reinforce(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job: Literal["ppo"]
    model: str
    iterations: int = Field(ge=1, le=1200)
    seed: int = Field(ge=0, lt=2147483648)
    feedback: Literal["phase", "prior", "end", "plain"]


class Resources:
    def __init__(self, live_root, methods_root, data):
        self.data = data
        self.token = secrets.token_urlsafe(32)
        self.methods_root = methods_root
        self.server = self
        self.studio = None
        if methods_root is None and (
            live_root or (DEFAULT / "WLD-SCREEN-v001/ledger.jsonl").is_file()
        ):
            root = live_root or DEFAULT
            self.studio = Studio(Records(root=root, study=root.resolve().parent))

    @staticmethod
    def reply(body, status=200):
        return JSONResponse(body, status_code=status)

    @staticmethod
    def media(path, download=False):
        if not path.is_file():
            raise FileNotFoundError
        return FileResponse(
            path,
            filename=path.name if download else None,
            media_type={
                ".js": "text/javascript",
                ".css": "text/css",
                ".svg": "image/svg+xml",
                ".jsonl": "application/x-ndjson",
            }.get(path.suffix),
        )


def create_app(
    bind="127.0.0.1",
    port=13006,
    clients=(),
    *,
    live_root=None,
    methods_root=None,
    legacy=None,
    data=None,
):
    app = FastAPI(
        title="Weld-RUA", version="1.0", docs_url=None, redoc_url=None, openapi_url=None
    )
    resources = Resources(live_root, methods_root, data)
    archive = (
        legacy(resources)
        if legacy and (data is not None or not resources.studio)
        else None
    )
    studio = resources.studio
    app.state.resources = resources
    hosts = {f"{bind}:{port}"}
    if bind == "127.0.0.1":
        hosts.add(f"localhost:{port}")
    allowed = {"127.0.0.1", bind, *clients}

    @app.middleware("http")
    async def private_origin(request: Request, call_next):
        host = request.headers.get("host", "")
        if (
            not request.client
            or request.client.host not in allowed
            or host not in hosts
        ):
            return resources.reply({"error": "限授权工作站访问"}, 403)
        if request.method not in ("HEAD", "GET"):
            if request.headers.get(
                "origin"
            ) != "http://" + host or not secrets.compare_digest(
                request.headers.get("x-weld-key", "").encode(), resources.token.encode()
            ):
                return resources.reply({"error": "请刷新研究页面"}, 403)
            size = request.headers.get("content-length", "")
            upload = (
                request.url.path == BASE + "/research/live/upload"
                and studio is not None
            )
            limit = shutil.disk_usage(studio.rec.work).free // 4 if upload else 2100000
            if not size.isdigit() or not 0 < int(size) < limit:
                return resources.reply({"error": "上传内容过大或长度无效"}, 413)
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store"
                if "/static/" not in request.url.path
                else "private, max-age=31536000, immutable",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
            }
        )
        return response

    @app.exception_handler(ValueError)
    def invalid(request, exc):
        return resources.reply({"error": str(exc)[:200]}, 422)

    def absent(request, exc):
        return resources.reply({"error": "找不到对应的研究记录"}, 404)

    for cls in (FileNotFoundError, KeyError, StopIteration):
        app.add_exception_handler(cls, absent)

    @app.get("/")
    @app.get(BASE)
    def redirect():
        return RedirectResponse(BASE + "/")

    @app.api_route(BASE + "/", methods=["GET", "HEAD"])
    @app.api_route(BASE + "/rl.html", methods=["GET", "HEAD"])
    def index_page():
        return resources.media(
            WEB / "studio/index.html" if studio else WEB / "project.html"
        )

    app.mount(
        BASE + "/static", StaticFiles(directory=WEB / "studio/static", check_dir=False)
    )

    @app.api_route(BASE + "/{asset}", methods=["GET", "HEAD"])
    def static(asset: str):
        if asset not in ASSETS or (studio and archive is None):
            raise FileNotFoundError
        return resources.media(WEB / asset)

    @app.api_route(BASE + "/research/{page}", methods=["GET", "HEAD"])
    def library(page: str, request: Request):
        if page == "mode":
            return resources.reply(
                {"live": bool(studio), "legacy": archive is not None}
            )
        if not archive or (data is None and page not in PAGES):
            raise FileNotFoundError
        return archive.get(page, dict(request.query_params))

    @app.post(BASE + "/research/{page}")
    def annotate_legacy(page: str, body: dict):
        if not archive or data is None:
            raise FileNotFoundError
        return archive.post(page, body)

    if studio:
        prefix = BASE + "/research/live/"

        from .online import Engine

        online = Engine()

        @app.post(prefix + "online")
        def predict(body: OnlineInput):
            if body.code is not None:
                if body.xy is not None or body.jpeg is not None:
                    raise ValueError("请选择一种前段输入")
                key(body.code)
            elif body.xy is None or not body.jpeg:
                raise ValueError("需要前段图像和位置序列")
            with online.lock:
                if studio.jobs.state()["active"]:
                    raise ValueError("离线任务运行中")
                return online.predict(studio.rec, body.id, body.code, body.model_dump())

        @app.post(prefix + "upload")
        async def upload(request: Request, name: str):
            from .media import ingest

            if studio.jobs.state()["active"]:
                raise ValueError("正在分析上一批视频")
            with tempfile.TemporaryDirectory(dir=studio.rec.work) as folder:
                path = Path(folder) / "input"
                with path.open("wb") as stream:
                    async for chunk in request.stream():
                        stream.write(chunk)
                if path.stat().st_size != int(request.headers["content-length"]):
                    raise ValueError("视频未完整上传")
                return await run_in_threadpool(ingest, studio.rec, path, name)

        @app.api_route(prefix + "{page}", methods=["GET", "HEAD"])
        def retrieve(page: str, request: Request):
            return studio.get(resources, page, dict(request.query_params))

        @app.post(prefix + "job", status_code=202)
        def start(
            body: Extract
            | Discover
            | Recognize
            | Generate
            | Tune
            | Reinforce
            | Pilot
            | VideoTrain
            | AgentTrain,
        ):
            if not studio.research and body.job not in (
                "video_train",
                "agent_train",
                "extract",
                "discover",
                "recognize",
            ):
                raise ValueError("该目录未安装训练数据和模型")
            with online.lock:
                online.release()
                return studio.jobs.start(body.model_dump(mode="json"))

        @app.post(prefix + "note")
        def annotate(body: Note):
            return studio.rec.note(body.model_dump())

        @app.post(prefix + "mujoco")
        def mujoco_command(body: dict):
            import json as _json
            raw = _json.dumps(body, ensure_ascii=False).encode("utf-8")
            try:
                reply = _mujoco_request("POST", "/", raw, timeout=25)
                return resources.reply(_json.loads(reply.decode("utf-8")))
            except Exception as exc:
                raise ValueError(f"MuJoCo 仿真服务异常: {exc}") from exc

        @app.post(prefix + "focus")
        def focus(body: Operation):
            scenes.prioritize(studio.rec, body.id)
            return {"id": body.id}

        @app.post(prefix + "execute")
        def simulate(body: Execute):
            if not studio.research:
                raise FileNotFoundError
            return StreamingResponse(
                state_stream(studio.rec, body.model_dump()),
                media_type="application/x-ndjson",
            )

    return app
