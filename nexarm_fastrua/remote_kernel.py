"""Run upstream cells on the x86 GPU host; dispatch physical tools on the robot.

The ARM host lacks upstream's Landlock/seccomp implementation. No generated Python
is run there. RPC values use upstream's restricted unpickler, never pickle.loads.
Only the loopback API behind the project SSH tunnel exposes these endpoints.
"""
from __future__ import annotations

import base64
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
import pickle
import threading
import time
import uuid

import httpx

from . import enable_upstream


def encode(value):
    return base64.b64encode(pickle.dumps(value, protocol=5)).decode("ascii")


def decode(value):
    enable_upstream()
    from rua_harness.kernel.wire import HostUnpickler
    if not isinstance(value, str) or len(value) > 12_000_000:
        raise ValueError("Invalid RPC payload size")
    return HostUnpickler(BytesIO(base64.b64decode(value, validate=True))).load()


class CellSession:
    def __init__(self, root):
        enable_upstream()
        from rua_harness.kernel.host import Kernel
        self.id = uuid.uuid4().hex
        self.pending = None
        self.answer = None
        self.reply_event = threading.Event()
        self.lock = threading.Lock()
        self.result = None
        self.failure = None
        self.busy = False
        self.closed = False
        self.last_activity = time.monotonic()
        self.kernel = Kernel(Path(root)/self.id/"workspace", self.dispatch, cpu_s=15, idle_s=90, total_s=180)
        self.kernel.start()
        note = self.kernel.sandbox_note
        if "landlock ABI" not in note or "seccomp:" not in note or "skipped" in note:
            self.kernel.close()
            raise RuntimeError(f"Required OS isolation unavailable: {note}")

    def dispatch(self, name, args, kwargs):
        from rua_harness.kernel.host import CallFailed
        with self.lock:
            self.reply_event.clear()
            self.answer = None
            self.pending = {"kind": "call", "call_id": uuid.uuid4().hex, "name": name,
                            "payload": encode((args, kwargs))}
        if not self.reply_event.wait(90):
            raise CallFailed("RobotError", "Robot-side tool response timed out")
        with self.lock:
            answer = self.answer
            self.pending = None
        if self.closed or answer is None:
            raise CallFailed("RobotError", "Robot-side session was closed")
        if answer.get("error"):
            raise CallFailed(answer.get("kind", "RobotError"), answer["error"])
        return decode(answer["payload"])

    def start_run(self, code):
        if not isinstance(code, str) or len(code) > 100_000:
            raise ValueError("Invalid cell code")
        with self.lock:
            if self.busy or self.closed:
                raise ValueError("Cell session is busy or closed")
            self.result = self.failure = None
            self.busy = True
            self.last_activity = time.monotonic()

        def work():
            try:
                self.result = asdict(self.kernel.run(code))
            except BaseException as exc:
                self.failure = f"{type(exc).__name__}: {exc}"
            finally:
                self.busy = False
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        self.last_activity = time.monotonic()
        with self.lock:
            if self.pending is not None and not self.reply_event.is_set():
                return self.pending
            if self.failure:
                return {"kind": "error", "error": self.failure}
            if not self.busy and self.result is not None:
                return {"kind": "done", "result": self.result}
            return {"kind": "running"}

    def reply(self, body):
        with self.lock:
            if self.pending is None or body.get("call_id") != self.pending["call_id"] or self.reply_event.is_set():
                raise ValueError("No matching pending robot call")
            self.answer = body
            self.last_activity = time.monotonic()
            self.reply_event.set()

    def close(self):
        self.closed = True
        self.reply_event.set()
        self.kernel.close()


def register_routes(app, root):
    from fastapi.responses import JSONResponse
    sessions = {}
    lock = threading.Lock()

    def reap():
        while True:
            time.sleep(30)
            with lock:
                expired = [key for key, session in sessions.items() if time.monotonic()-session.last_activity > 240]
                old = [sessions.pop(key) for key in expired]
            for session in old:
                session.close()
    threading.Thread(target=reap, daemon=True).start()

    def get(key):
        with lock:
            if key not in sessions:
                raise ValueError("Unknown or expired cell session")
            return sessions[key]

    @app.post("/kernel/start")
    def start():
        with lock:
            if len(sessions) >= 2:
                return JSONResponse({"error": "At most two cell sessions are allowed"}, status_code=409)
            session = CellSession(root)
            sessions[session.id] = session
        return {"id": session.id, "sandbox": session.kernel.sandbox_note}

    @app.post("/kernel/{key}/run")
    def run(key: str, body: dict):
        get(key).start_run(body["code"])
        return {"ok": True}

    @app.get("/kernel/{key}/poll")
    def poll(key: str):
        return get(key).poll()

    @app.post("/kernel/{key}/reply")
    def reply(key: str, body: dict):
        get(key).reply(body)
        return {"ok": True}

    @app.post("/kernel/{key}/close")
    def close(key: str):
        with lock:
            session = sessions.pop(key, None)
        if session is not None:
            session.close()
        return {"ok": True}


class RemoteKernel:
    def __init__(self, url, dispatch):
        self.http = httpx.Client(base_url=url.rstrip("/"), timeout=30, trust_env=False)
        self.dispatch = dispatch
        self.session = None
        self.sandbox_note = ""

    def request(self, method, path, **kwargs):
        r = self.http.request(method, path, **kwargs)
        if r.is_error:
            raise RuntimeError(f"Remote cell API {r.status_code}: {r.text[:500]}")
        return r.json()

    def run(self, code):
        enable_upstream()
        from rua_harness.kernel.host import CallFailed, CellResult, Stop
        if self.session is None:
            started = self.request("POST", "/kernel/start")
            self.session, self.sandbox_note = started["id"], started["sandbox"]
        prefix = "/kernel/"+self.session
        self.request("POST", prefix+"/run", json={"code": code})
        deadline = time.monotonic()+210
        while time.monotonic() < deadline:
            item = self.request("GET", prefix+"/poll")
            if item["kind"] == "done":
                return CellResult(**item["result"])
            if item["kind"] == "error":
                raise RuntimeError(item["error"])
            if item["kind"] == "call":
                answer = {"call_id": item["call_id"]}
                try:
                    args, kwargs = decode(item["payload"])
                    answer["payload"] = encode(self.dispatch(item["name"], args, kwargs))
                except CallFailed as exc:
                    answer.update(kind=exc.kind, error=exc.text)
                except Stop as exc:
                    answer.update(kind="RobotError", error=str(exc))
                except Exception as exc:
                    answer.update(kind="RobotError", error=f"{type(exc).__name__}: {exc}")
                self.request("POST", prefix+"/reply", json=answer)
            else:
                time.sleep(.02)
        raise TimeoutError("Remote cell exceeded its wall-time limit")

    def close(self):
        try:
            if self.session:
                self.request("POST", "/kernel/"+self.session+"/close")
        finally:
            self.http.close()
