"""Serve the NexArm console on a GPU host with the original robot gateway as its device API."""
import argparse
import asyncio
import base64
import getpass
import hashlib
import os
from pathlib import Path
import secrets
import sys

from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar, web
from yarl import URL

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nexarm_fastrua.workbench_shell import render_shell
from nexarm_fastrua.lento_jobs import LentoJobs

WEB = ROOT / "nexarm_fastrua" / "web"
PAGES = {
    "/fastrua/": ("index.html", "simulation"),
    "/fastrua/real/": ("real.html", "real"),
    "/fastrua/lento/": ("lento.html", "lento"),
    "/fastrua/real/calibration/": ("calibration.html", "calibration"),
    "/fastrua/rl/": ("rl.html", "reinforcement"),
}
ASSETS = {
    **{"/fastrua/" + name: name for name in ("app.js", "style.css", "shell.css", "real.js", "real.css")},
    "/fastrua/real/calibration/calibration.js": "calibration.js",
    "/fastrua/real/calibration/calibration.css": "calibration.css",
    "/fastrua/rl/app.js": "rl.js",
    "/fastrua/rl/style.css": "rl.css",
    "/fastrua/lento/app.js": "lento.js",
    "/fastrua/lento/style.css": "lento.css",
}
SIM_READ = {"/api/sim/" + name for name in ("status", "tasks", "media", "live")} | {"/api/rl/status"}
SIM_WRITE = {f"/api/{area}/{op}" for area in ("sim", "rl") for op in ("start", "stop")}
RESPONSE_HEADERS = {
    "content-type", "content-length", "content-encoding", "content-range", "accept-ranges",
    "content-disposition", "last-modified", "etag", "www-authenticate",
    "x-camera-state", "x-camera-time", "x-pose-skew", "x-camera-pose",
}


def digest(header):
    return hashlib.sha256(header.encode()).digest()


def error(status, message, **headers):
    return web.json_response({"error": message}, status=status, headers={"Cache-Control": "no-store", **headers})


class Console:
    def __init__(self, authority, verifier, dist, robot, simulation):
        self.authority = authority
        self.verifier = verifier
        self.robot = robot
        self.simulation = simulation
        self.offline_key = secrets.token_urlsafe(32)
        self.robot_key = None
        self.lento = LentoJobs()
        self.camera_streams = set()
        self.pages = {
            route: render_shell((WEB / filename).read_text(encoding="utf-8"), page, lento=True)
            for route, (filename, page) in PAGES.items()
        }
        # Only publish the built UI, never the source tree, .env, data or model weights.
        self.files = {"/": dist / "index.html", "/index.html": dist / "index.html"}
        for folder in ("assets", "model"):
            for path in (dist / folder).rglob("*"):
                if path.is_file() and path.resolve().is_relative_to(dist.resolve()):
                    self.files["/" + path.relative_to(dist).as_posix()] = path
        self.files.update({url: WEB / name for url, name in ASSETS.items()})
        for path in self.files.values():
            if not path.is_file():
                raise FileNotFoundError(path)

    async def client(self, app):
        async with ClientSession(auto_decompress=False, cookie_jar=DummyCookieJar(),
                                 trust_env=False, skip_auto_headers={"Accept-Encoding"}) as client:
            self.http = client
            yield
            await self.lento.close()

    def valid_key(self, request):
        key = request.headers.get("X-Sim-Key", "").encode()
        return any(secrets.compare_digest(key, expected.encode())
                   for expected in (self.robot_key, self.offline_key) if expected)

    async def shutdown(self, app):
        # Live multipart responses have no last frame. End them before aiohttp
        # waits for handlers, leaving time for the normal job cancellation path.
        streams = tuple(self.camera_streams)
        for task in streams:
            task.cancel()
        await self.lento.close()
        if streams:
            await asyncio.gather(*streams, return_exceptions=True)

    async def dispatch(self, request):
        h = request.headers
        if h.getall("Host", []) != [self.authority]:
            return error(403, "请使用工作台地址访问")
        if len(h.getall("Authorization", [])) != 1 or not secrets.compare_digest(
            digest(h.get("Authorization", "")), self.verifier
        ):
            return error(401, "请登录远程控制台", **{"WWW-Authenticate": 'Basic realm="NexArm Control"'})
        path = request.path
        write = request.method == "POST"
        if request.method not in ("GET", "HEAD", "POST"):
            return error(405, "请求方式不支持")
        if write:
            if h.getall("Origin", []) != ["http://" + self.authority]:
                return error(403, "请从当前工作台页面操作")
            if h.get("Content-Encoding") or not 0 < (request.content_length or 0) <= 65536:
                return error(400, "请求大小无效")
        elif path in self.pages:
            return web.Response(text=self.pages[path], content_type="text/html", headers={"Cache-Control": "no-cache"})
        elif path in self.files:
            return web.FileResponse(self.files[path], headers={"Cache-Control": "no-cache"})

        if not path.startswith(("/api/", "/fastrua/api/")) or request.rel_url.raw_path != path or ".." in path:
            return error(404, "资源不存在")

        if path.startswith("/fastrua/api/lento-joint"):
            return error(404, "资源不存在")
        if path.startswith("/fastrua/api/lento/"):
            return await self.lento.dispatch(self, request)
        if write and path.startswith("/fastrua/api/real/calibration/tcp-") and self.lento.busy:
            return error(409, "请等待 Lento 任务结束后再标定")
        is_sim = path.startswith(("/fastrua/api/sim/", "/fastrua/api/rl/"))
        upstream = self.simulation if is_sim else self.robot
        target = path.removeprefix("/fastrua") if is_sim else path
        headers = {k: h[k] for k in ("Range", "If-Range") if k in h}
        if is_sim:
            if target not in (SIM_WRITE if write else SIM_READ):
                return error(404, "资源不存在")
            if write:
                if not self.valid_key(request):
                    return error(403, "请刷新工作台")
                if request.content_length > 4096:
                    return error(400, "请求大小无效")
        else:
            # Real commands must still pass the original controller's own session checks.
            headers.update({k: h[k] for k in ("Authorization", "X-Control-Key", "X-Sim-Key", "X-Operator") if k in h})
            if write:
                headers["Origin"] = self.robot
        body = await request.read() if write else None
        if write:
            headers["Content-Type"] = "application/json"
        if request.rel_url.raw_query_string:
            target += "?" + request.rel_url.raw_query_string
        session = path == "/fastrua/api/session" and request.method == "GET"
        timeout = ClientTimeout(total=None, sock_connect=3, sock_read=5 if session else
                                (1800 if path.endswith(("/archive", "/video", "/export")) else 30))
        sent = False
        stream = request.method == "GET" and path == "/fastrua/api/real/camera"
        if stream:
            self.camera_streams.add(asyncio.current_task())
        try:
            # Fixed destinations, no redirects, no retries of commands and no proxy environment.
            async with self.http.request(request.method, URL(upstream + target, encoded=True),
                                         data=body, headers=headers, timeout=timeout,
                                         allow_redirects=False) as source:
                if session and source.status == 200:
                    data = await source.json()
                    self.robot_key = data["key"]
                    return web.json_response(data, headers={"Cache-Control": "no-store"})
                outgoing = {k: v for k, v in source.headers.items() if k.lower() in RESPONSE_HEADERS}
                outgoing["Cache-Control"] = "private, no-store"
                response = web.StreamResponse(status=source.status, headers=outgoing)
                await response.prepare(request)
                sent = True
                if request.method != "HEAD":
                    async for chunk in source.content.iter_chunked(65536):
                        await response.write(chunk)
                return response
        except (ClientError, asyncio.TimeoutError, OSError):
            if sent:
                # Signal a truncated file or camera stream instead of appending a JSON response.
                if request.transport is not None:
                    request.transport.close()
                return response
            if session:
                # Only simulation accepts this key. Hardware never accepts a substitute credential.
                return web.json_response({"key": self.offline_key}, headers={"Cache-Control": "no-store"})
            return error(503, "GPU 仿真服务未连接" if is_sim else "机械臂主机暂时离线，请检查原控制台连接")
        finally:
            if stream:
                self.camera_streams.discard(asyncio.current_task())

    def application(self):
        app = web.Application(client_max_size=65537)
        app.cleanup_ctx.append(self.client)
        app.on_shutdown.append(self.shutdown)
        app.router.add_route("*", "/{path:.*}", self.dispatch)
        return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=13005)
    parser.add_argument("--robot", help="Original gateway IPv4 address and port")
    parser.add_argument("--dist", type=Path, default=ROOT.parent / "nexarm-console" / "dist")
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--init", action="store_true", help="Initialize verifier from the existing gateway password")
    args = parser.parse_args()
    if args.init:
        password = getpass.getpass("NexArm console password: ")
        if len(password) < 12:
            parser.error("Use the existing high-entropy control password")
        token = base64.b64encode(("nexarm:" + password).encode()).decode()
        with os.fdopen(os.open(args.verifier, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(digest("Basic " + token))
        return
    if not args.host or not args.robot:
        parser.error("--host and --robot are required")
    verifier = args.verifier.read_bytes()
    if len(verifier) != 32:
        parser.error("Invalid verifier")
    console = Console(f"{args.host}:{args.port}", verifier, args.dist, "http://" + args.robot,
                      "http://127.0.0.1:18881")
    web.run_app(console.application(), host=args.host, port=args.port, access_log=None,
                handler_cancellation=True)


if __name__ == "__main__":
    main()
