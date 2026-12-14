"""Use loopback fixtures only. These tests never connect to a robot or a GPU."""
import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from nexarm_fastrua.lento_scene import Scene, SceneError, Simulator, rectify
from nexarm_fastrua.lento_policy import parse_call
from nexarm_fastrua.lento_jobs import LentoJobs
from scripts.run_gpu_console import Console, digest


class Primitives(unittest.TestCase):
    def test_region_filter_preserves_separate_targets(self):
        from scripts.lento_perception import distinct_regions
        boxes = [{"label":"bowl","box":b} for b in ([0,0,1000,800], [100,100,200,200],
                                                     [110,100,210,200], [400,100,500,200])]
        self.assertEqual(distinct_regions(boxes), [boxes[1], boxes[3]])

    def test_valid(self):
        for code, arg in [
            ('robo.ground(query="cup")', 'cup'), ('robo.move_delta(dxyz=[0,0,0.01])', [0,0,.01]),
            ('robo.move_pose(xyz=[.4,0,.1])', [.4,0,.1]), ('robo.set_gripper(gripper=-1)', 'open'),
            ('robo.set_gripper(gripper=1)', 'close'), ('robo.finish(status="stuck", summary="stop")', 'stop'),
        ]:
            self.assertEqual(parse_call(code)["arg"], arg)
        self.assertEqual(parse_call("point(1000,0)", pointing=True), [1000, 0])
        self.assertIsNone(parse_call("absent()", pointing=True))

    def test_reject_expressions_and_extra_statements(self):
        for code in ['robo.move_delta(dxyz=[0,0,1])', 'robo.move_pose(xyz=[1e400,0,0])',
                     'robo.move_delta(dxyz=[True,0,0])', 'robo.move_delta(dxyz=[0,0])',
                     'robo.set_gripper(gripper=True)', 'robo.ground(query="")', 'other.finish("x")',
                     'robo.ground(query="a"); robo.set_gripper(gripper=1)',
                     'robo.ground(query=print("hi"))', 'robo.unknown(xyz=[])',
                     'robo.finish(status="success", summary=123)', 'robo.move_delta(**x)',
                     'robo.set_gripper(gripper=0,steps=2)', 'robo.ground(query="x", query="y")']:
            with self.subTest(code=code), self.assertRaises(SceneError):
                parse_call(code)
        for code in ["point(-1,1)", "point(2,1001)", "point(1.,1)", "point(True,0)", "absent(0)"]:
            with self.assertRaises(SceneError):
                parse_call(code, pointing=True)
        with self.assertRaises(SceneError):
            Simulator("../../etc", 0)

    def test_depth_requires_consistent_points(self):
        scene = Scene({}, [], "wrist", np.full((9,9), .3), [10,10,4,4], np.eye(4))
        scene.pose[0,3] = .1
        self.assertEqual(scene.locate(500,500)["xyz_m"], [.1,0,.3])
        scene.depth[:,5:] = .6
        self.assertIn("error", scene.locate(500,500))
        scene.depth[:] = np.nan
        self.assertIn("error", scene.locate(500,500))

    def test_encoder_bracket_uses_sensor_time_and_rejects_motion(self):
        before = {"connected":True, "hz":10, "angles":[0]*6, "revision":51.0}
        after = dict(before, revision=52.0)
        with tempfile.TemporaryDirectory() as d:
            # The frame was captured between reads. Reaching calibration means the bracket passed.
            with self.assertRaises(FileNotFoundError):
                rectify(None, None, before, after, 51.2, Path(d))
            for change, stamp in [({}, 50.0), ({"moving":True}, 51.2), ({"revision":57},51.2),
                                  ({"angles":[1]*6},51.2)]:
                with self.assertRaises(ValueError):
                    rectify(None, None, before, {**after, **change}, stamp, Path(d))


class Workbench(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        for service in ("health", "perception", "semantic_map"):
            mock = patch("nexarm_fastrua.lento_policy." + service, new=AsyncMock(return_value=None))
            mock.start()
            self.addCleanup(mock.stop)
        self.robot_calls = []

        async def echo(request):
            self.robot_calls.append((request.method, request.path))
            if request.path == "/api/state":
                return web.json_response({"connected": True, "tcp": [100,0,200]})
            if request.path == "/api/camera/external":
                if getattr(self, "drop_first", False):
                    self.drop_first = False
                    return web.Response(status=503)
                return web.Response(body=b"fixture", headers={"X-Camera-Time": "100"})
            return web.Response(status=404)

        backend = web.Application()
        backend.router.add_route("*", "/{path:.*}", echo)
        self.backend = TestServer(backend)
        await self.backend.start_server()
        self.addAsyncCleanup(self.backend.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "index.html").write_text("fixture")
        self.url = str(self.backend.make_url("/")).rstrip("/")
        self.gateway = Console("console:13005", digest("Basic fixture"), self.tmp, self.url, self.url)
        self.gateway.lento = LentoJobs(self.tmp / "history")
        self.gateway.robot_key = "abc"
        self.h = {"Host":"console:13005", "Authorization":"Basic fixture",
                  "Origin":"http://console:13005", "X-Sim-Key":"abc"}
        self.client = TestClient(TestServer(self.gateway.application()))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.start = "/fastrua/api/lento/start"
        self.body = {"mode":"real", "task":"test"}

    async def test_authentication_and_navigation(self):
        for page in ("/fastrua/lento/", "/fastrua/api/lento/status", "/fastrua/lento/app.js"):
            r = await self.client.get(page, headers={"Host":self.h["Host"]})
            self.assertEqual(r.status,401)
        for bad in ({"X-Sim-Key":"bad"}, {"Origin":"http://other"}):
            r = await self.client.post(self.start, headers={**self.h,**bad}, json=self.body)
            self.assertEqual(r.status,403)
        for path in ("/fastrua/real/", "/fastrua/lento/", "/fastrua/", "/fastrua/rl/"):
            html = await (await self.client.get(path, headers=self.h)).text()
            links = html.split('<nav class="page-nav"')[1].split("</nav>")[0]
            self.assertRegex(links, r'Fast-RUA 真机</a>\s*<a href="/fastrua/lento/"')
            self.assertEqual(links.count('aria-current="page"'), 1)
        self.assertFalse(self.robot_calls)

    async def test_invalid_request(self):
        for bad in [{"mode":"sim","bench":"libero_spatial_t1;echo"}, {"limit":99},
                    {"limit":True}, {"task":""}, {"mode":"robot"}, {"preview":"false"},
                    {"execute":True,"preview":True},{"execute":"true"},{"execute":True,"mode":"sim"}]:
            r = await self.client.post(self.start, headers=self.h, json={**self.body,**bad})
            self.assertEqual(r.status,400)
        self.assertFalse(self.robot_calls)

    async def test_hardware_step_requires_fresh_approval(self):
        from nexarm_fastrua.lento_execution import ReviewedMotion
        calls = []
        async def fake_edge(op, payload):
            calls.append(op)
            if op == "plan":
                return {"step":{"jaw":"close"}, "ticket":"secret", "expires_in":45}
            if op == "commit":
                return {"running":True}
            return {"executed":True,"settled":True,"jaw_ticks":1234}
        scene = Scene({"wrist":"b2s="}, [.1,0,.2], "wrist", depth=np.ones((10,10)))
        decision = {"code":"robo.set_gripper(gripper=1)", "action":{"name":"set_gripper","arg":"close"},
                    "timing":{}}
        confirm = "/fastrua/api/lento/confirm"
        with patch("nexarm_fastrua.lento_jobs.observe", new=AsyncMock(return_value=scene)), \
                patch("nexarm_fastrua.lento_execution.observe", new=AsyncMock(return_value=scene)), \
                patch("nexarm_fastrua.lento_policy.decide", new=AsyncMock(return_value=decision)), \
                patch.object(ReviewedMotion,"request",new=AsyncMock(side_effect=fake_edge)):
            response = await self.client.post(self.start,headers=self.h,json={**self.body,"execute":True,"limit":1})
            credentials = await response.json()
            job = self.gateway.lento.current
            for _ in range(50):
                if job["phase"]=="review":break
                await asyncio.sleep(.01)
            self.assertEqual(job["phase"], "review")
            self.assertEqual(calls, ["plan"])
            self.assertNotIn(credentials["owner"], str(job))
            self.assertNotIn("secret", str(job))
            for bad in [{"owner":"other"}, {"id":"other"}, {"turn":2}]:
                response = await self.client.post(confirm,headers=self.h,json={**credentials,"turn":1,**bad})
                self.assertEqual(response.status,409)
            self.assertEqual(calls, ["plan"])
            for expected in [200,409]:
                response = await self.client.post(confirm,headers=self.h,json={**credentials,"turn":1})
                self.assertEqual(response.status,expected)
            await self.gateway.lento.worker
            self.assertEqual(calls, ["plan","commit","pulse"])
            self.assertEqual(job["frame"],1)
            self.assertTrue(job["turns"][0]["receipt"]["settled"])
            self.assertIsNone(self.gateway.lento.motion)
        response = await self.client.post("/fastrua/api/lento-joint/commit",headers=self.h,json={})
        self.assertEqual(response.status,404)
        self.assertFalse(self.robot_calls)

    async def test_automatic_motion_requires_live_owner_and_no_per_step_confirmation(self):
        from nexarm_fastrua.lento_execution import ReviewedMotion
        client=ReviewedMotion(None,"http://127.0.0.1","auth","key",automatic=True)
        calls=[]
        async def fake_edge(op, data):
            calls.append(op)
            if op=="plan":
                return {"step":{"jaw":"open"}, "ticket":"token"}
            return {"settled":True,"executed":True}
        client.request=fake_edge
        scene=Scene({},[.1,0,.2],"wrist",depth=np.ones((5,5)))
        self.assertFalse(client.heartbeat({"owner":"wrong"}))
        with self.assertRaises(SceneError):
            await client.step(scene,{},1,lambda **kw:None)
        self.assertEqual(calls,[])
        self.assertTrue(client.heartbeat({"owner":client.owner}))
        with patch("nexarm_fastrua.lento_execution.observe",new=AsyncMock(return_value=scene)):
            for i in range(2):
                result=await asyncio.wait_for(client.step(scene,{},i+1,lambda **kw:None),1)
                self.assertTrue(result["executed"])
        self.assertEqual(calls,["plan","commit","plan","commit"])
        client.last_seen-=10
        with self.assertRaises(SceneError):
            client.check_connection()

    async def test_changed_observation_or_stop_prevents_commit(self):
        from nexarm_fastrua.lento_execution import ReviewedMotion
        for stop in (True,False):
            client=ReviewedMotion(None,"http://127.0.0.1","auth","key")
            calls=[]
            async def fake_edge(op, data):
                calls.append(op)
                return {"step":{"jaw":"open"}, "ticket":"token", "expires_in":45}
            client.request=fake_edge
            scene=Scene({},[.1,0,.2],"wrist",depth=np.ones((5,5)))
            changed=Scene({},[.1,0,.2],"wrist",depth=np.ones((5,5))*.5)
            with patch("nexarm_fastrua.lento_execution.observe",new=AsyncMock(return_value=changed)):
                task=asyncio.create_task(client.step(scene,{},1,lambda **kw:None))
                await asyncio.sleep(.01)
                if stop:
                    task.cancel()
                else:
                    self.assertTrue(client.confirm({"owner":client.owner,"turn":1}))
                with self.assertRaises(asyncio.CancelledError if stop else SceneError):
                    await task
            self.assertEqual(calls,["plan","cancel"])

    async def test_real_motion_never_dispatched(self):
        decision = {"code":"robo.set_gripper(gripper=-1)", "action":{"name":"set_gripper","arg":"open"},
                    "timing":{}}
        with patch("nexarm_fastrua.lento_policy.decide", new=AsyncMock(return_value=decision)):
            r = await self.client.post(self.start, headers=self.h, json=self.body)
            identifier = (await r.json())["id"]
            await self.gateway.lento.worker
        job = self.gateway.lento.current
        self.assertEqual(job["state"],"done")
        self.assertFalse(job["turns"][0]["receipt"]["executed"])
        self.assertTrue(self.robot_calls)
        self.assertTrue(all(m=="GET" for m,_ in self.robot_calls))
        self.assertFalse(job["depth"])
        self.assertEqual(job["tcp"], [.1,0,.2])
        self.assertEqual(LentoJobs(self.tmp / "history").current["id"], identifier)
        frame = "/fastrua/api/lento/frame?id=" + identifier + "&view=external&n="
        self.assertEqual(await (await self.client.get(frame + "0", headers=self.h)).read(), b"fixture")
        self.assertEqual((await self.client.get(frame + "../", headers=self.h)).status,404)
        self.assertNotIn("Basic fixture", (self.tmp / "history" / identifier / "run.json").read_text())

    async def test_camera_dropout_retried_without_using_previous_frames(self):
        self.drop_first = True
        r = await self.client.post(self.start, headers=self.h, json={**self.body, "preview":True})
        self.assertEqual(r.status, 200)
        await self.gateway.lento.worker
        self.assertEqual(self.robot_calls.count(("GET", "/api/camera/external")), 2)
        job = self.gateway.lento.current
        self.assertEqual(job["state"], "done")
        self.assertEqual(job["cameras"], ["external"])
        self.assertEqual(job["turns"], [])
        self.assertFalse(job["depth"])

    async def test_only_simulator_can_report_success(self):
        simulator = AsyncMock()
        scene = Scene({"external":"b2s="}, [0,0,.1], "external")
        simulator.step.return_value = (scene, {"instruction":"move", "success":False, "step":0})
        entry = {"code":'robo.finish(status="success", summary="done")',
                 "action":{"name":"finish","status":"success","arg":"done"}, "timing":{}}
        with patch.object(Simulator, "__aenter__", return_value=simulator), \
                patch.object(Simulator, "__aexit__", return_value=False), \
                patch.object(Simulator, "step", simulator.step), \
                patch("nexarm_fastrua.lento_policy.decide", new=AsyncMock(return_value=entry)):
            r = await self.client.post(self.start, headers=self.h,
                                       json={"mode":"sim", "bench":"libero_spatial_t0", "limit":1})
            self.assertEqual(r.status, 200)
            await self.gateway.lento.worker
        job = self.gateway.lento.current
        self.assertFalse(job["success"])
        self.assertEqual(job["turns"][0]["receipt"]["error"], "task_not_complete")
        self.assertFalse(self.robot_calls)

    async def test_stop_and_busy(self):
        with patch("nexarm_fastrua.lento_jobs.observe", new=lambda *_: asyncio.sleep(30)):
            r = await self.client.post(self.start, headers=self.h, json=self.body)
            identifier = (await r.json())["id"]
            r = await self.client.post(self.start, headers=self.h, json=self.body)
            self.assertEqual(r.status,409)
            for key,code in [("wrong",409), (identifier,200)]:
                r = await self.client.post("/fastrua/api/lento/stop",headers=self.h,json={"id":key})
                self.assertEqual(r.status,code)
            self.assertFalse(self.gateway.lento.busy)
            self.assertEqual(self.gateway.lento.current["state"],"stopped")
