"""Private HTTP interface for the observation agent and annotation tools."""

from __future__ import annotations

import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from ... import ROOT
from ..files import DEFAULT
from ..viewer import PAGES
from .jobs import Jobs
from .records import Records, pick


class Studio:
    def __init__(self, records):
        self.rec = records
        self.jobs = Jobs(records)

    def get(self, h, page, q):
        rec = self.rec
        uid = q.get("id", "")
        if page == "overview":
            clips = [
                pick(
                    c,
                    "id caption process title quality source_id start end split imported",
                )
                for u, c in rec.clips().items()
                if c["kind"] == "archive_rgb"
            ]
            return h.reply({"clips": clips, "key": h.server.token})
        if page == "jobs":
            return h.reply(self.jobs.state())
        if page == "discovery":
            from .discovery import latest

            return h.reply(latest(rec, uid))
        if page == "video":
            return h.media(rec.video(uid))
        if page == "clip":
            row = rec.clip(uid)
            return h.reply(row)
        if page == "detection":
            from .evidence import detection

            return h.reply(detection(rec, uid, float(q.get("time", 0)), q.get("run")))
        raise FileNotFoundError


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


class Extract(Operation):
    job: Literal["extract"]
    roi: tuple[float, float, float, float] | None = None


class Discover(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job: Literal["discover"]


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
    archive = legacy(resources) if legacy and not resources.studio else None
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
        if studio or asset not in ASSETS:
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
        def start(body: Extract | Discover):
            return studio.jobs.start(body.model_dump(mode="json"))

        @app.post(prefix + "note")
        def annotate(body: Note):
            return studio.rec.note(body.model_dump())

    return app
