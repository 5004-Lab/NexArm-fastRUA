"""Exercise both branches of the GPU gateway against loopback test servers only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from scripts.run_gpu_console import Console, digest


class ConsoleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def echo(request):
            self.calls.append((request.raw_path, request.headers, await request.read()))
            if request.path == "/fastrua/api/session":
                return web.json_response({"key": "test-session"})
            if request.path == "/api/camera":
                return web.Response(body=b"sample", content_type="image/jpeg", headers={"X-Camera-State": "live"})
            return web.json_response({"ok": True})

        backend = web.Application()
        backend.router.add_route("*", "/{path:.*}", echo)
        self.backend = TestServer(backend)
        await self.backend.start_server()
        self.addAsyncCleanup(self.backend.close)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        dist = Path(directory.name)
        (dist / "index.html").write_text("demo")
        (dist / ".env").write_text("private")
        self.auth = "Basic test-fixture"
        self.headers = {"Host": "console:13005", "Authorization": self.auth}
        self.origin = "http://console:13005"
        self.robot = str(self.backend.make_url("/")).rstrip("/")
        self.gateway = Console("console:13005", digest(self.auth), dist, self.robot, self.robot)
        self.client = TestClient(TestServer(self.gateway.application()))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_access_and_local_pages(self):
        for path in ("/", "/api/state", "/fastrua/", "/fastrua/api/rl/status"):
            self.assertEqual((await self.client.get(path, headers={"Host": "console:13005"})).status, 401)
        self.assertEqual((await self.client.get("/", headers={"Authorization": self.auth})).status, 403)
        self.assertEqual((await self.client.get("/.env", headers=self.headers)).status, 404)
        self.assertEqual(await (await self.client.get("/", headers=self.headers)).text(), "demo")
        for path in ("/fastrua/", "/fastrua/real/", "/fastrua/real/calibration/", "/fastrua/rl/"):
            self.assertIn("page-nav", await (await self.client.get(path, headers=self.headers)).text())
        self.assertFalse(self.calls)

    async def test_control_preserves_operator_and_token(self):
        headers = {**self.headers, "X-Control-Key": "test-control", "X-Operator": "operator"}
        bad = await self.client.post("/api/preview-target", headers={**headers, "Origin": "http://other"}, json={})
        self.assertEqual(bad.status, 403)
        self.assertFalse(self.calls)
        response = await self.client.post("/api/preview-target", headers={**headers, "Origin": self.origin}, json={})
        self.assertEqual(response.status, 200)
        self.assertEqual(len(self.calls), 1)
        path, forwarded, body = self.calls[0]
        self.assertEqual((path, body), ("/api/preview-target", b"{}"))
        self.assertEqual(forwarded["Origin"], self.robot)
        for name in ("Authorization", "X-Control-Key", "X-Operator"):
            self.assertEqual(forwarded[name], headers[name])

    async def test_camera_headers_and_encoded_query(self):
        path = "/api/camera?file=a%2Bb%20c"
        response = await self.client.get(path, headers=self.headers)
        self.assertEqual(response.headers["X-Camera-State"], "live")
        self.assertEqual(await response.read(), b"sample")
        self.assertEqual(self.calls[0][0], path)

    async def test_simulation_requires_session_and_omits_credentials(self):
        headers = {**self.headers, "Origin": self.origin}
        path = "/fastrua/api/sim/start"
        self.assertEqual((await self.client.post(path, headers=headers, json={})).status, 403)
        self.assertFalse(self.calls)
        session = await self.client.get("/fastrua/api/session", headers=self.headers)
        headers["X-Sim-Key"] = (await session.json())["key"]
        self.assertEqual((await self.client.post(path, headers=headers, json={})).status, 200)
        self.assertEqual(self.calls[-1][0], "/api/sim/start")
        self.assertNotIn("Authorization", self.calls[-1][1])
        self.assertNotIn("X-Sim-Key", self.calls[-1][1])
        # A real operation keeps the gateway token, and can never fall through to the simulator.
        result = await self.client.post("/fastrua/api/real/calibration/check", headers=headers, json={})
        self.assertEqual(result.status, 200)
        self.assertEqual(self.calls[-1][0], "/fastrua/api/real/calibration/check")
        self.assertEqual(self.calls[-1][1]["X-Sim-Key"], "test-session")

    async def test_offline_simulation_and_unavailable_hardware(self):
        unused = TestServer(web.Application())
        await unused.start_server()
        self.gateway.robot = str(unused.make_url("/")).rstrip("/")
        await unused.close()
        self.assertEqual((await self.client.get("/api/state", headers=self.headers)).status, 503)
        session = await self.client.get("/fastrua/api/session", headers=self.headers)
        headers = {**self.headers, "Origin": self.origin, "X-Sim-Key": (await session.json())["key"]}
        result = await self.client.post("/fastrua/api/rl/start", headers=headers, json={})
        self.assertEqual(result.status, 200)
        self.assertEqual(self.calls[0][0], "/api/rl/start")
