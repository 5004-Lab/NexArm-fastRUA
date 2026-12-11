"""Observe -> model -> sandboxed Python -> feedback, with complete local records."""
from __future__ import annotations

from dataclasses import asdict
from itertools import count
import json
from pathlib import Path
import time

import httpx
from PIL import Image

from . import ROOT, enable_upstream
from .console import Console, MotionRefused
from .cameras import Cameras


def run_episode(config, instruction, output, *, execute=False, turns=None):
    enable_upstream()
    from .remote_kernel import RemoteKernel
    from rua_harness.runtime.conversation import Conversation
    from rua_harness.runtime.episode import TOOLS
    from .host import NexArmHost

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    console = Console(config, allow_motion=execute)
    cameras = Cameras(console, config)
    host, kernel = None, None
    attached = []
    conversation = Conversation((ROOT/"prompts"/"nexarm.md").read_text(encoding="utf-8"),
                                images_max=6, images_low=3)
    result = {"mode": "execute" if execute else "shadow", "instruction": instruction,
              "success": None, "success_source": "requires independent human/physical verification",
              "model": config["model"], "turns": [], "motion_calls": 0}

    def attach(kind, rgb, caption):
        pic = conversation.picture(rgb, caption, kind=kind)
        path = output/f"observation-{pic.number:03d}.jpg"
        Image.fromarray(rgb).save(path)
        pic.file = path.name
        attached.append(pic)

    try:
        if execute:
            failures = console.gates()
            if failures:
                raise MotionRefused("; ".join(failures))
            cameras.calibration()
        host = NexArmHost(console, cameras, config, instruction, attach=attach)
        # Do not acquire ownership merely to inspect a scene or run model inference.
        host.look("all")
        conversation.user(instruction + "\nRobot state: " + json.dumps(host.state(), ensure_ascii=False), attached[:])
        attached.clear()
        kernel = RemoteKernel(config["model_url"], host.dispatch)
        with httpx.Client(timeout=240, trust_env=False) as api:
            for turn in (count() if turns is None else range(turns)):
                for number in conversation.trim():
                    conversation.pictures.pop(number, None)
                t0 = time.perf_counter()
                r = api.post(config["model_url"].rstrip("/")+"/v1/chat/completions", json={
                    "model": config["model"], "messages": conversation.wire(), "tools": TOOLS,
                    "max_tokens": 384, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
                if r.is_error:
                    raise RuntimeError(f"Model API {r.status_code}: {r.text[:2000]}")
                response = r.json()
                elapsed = time.perf_counter()-t0
                msg = response["choices"][0]["message"]
                calls = msg.get("tool_calls") or []
                entry = {"turn": turn, "decision_seconds": elapsed, "usage": response.get("usage"),
                         "message": msg, "cells": []}
                result["turns"].append(entry)
                conversation.assistant(msg.get("content") or "", calls)
                print(json.dumps({"turn": turn, "decision_seconds": round(elapsed, 3), "message": msg}, ensure_ascii=False), flush=True)
                if not calls:
                    result["ended_by"] = "model_text_without_tool"
                    break
                finished = False
                for call in calls:
                    function = call["function"]
                    args = function["arguments"]
                    args = json.loads(args) if isinstance(args, str) else args
                    if function["name"] == "finish":
                        result["model_verdict"] = args
                        result["ended_by"] = "model_finish"
                        finished = True
                        break
                    if function["name"] != "python" or not isinstance(args.get("code"), str):
                        raise ValueError("Model returned an unsupported tool call")
                    cell = kernel.run(args["code"])
                    entry["cells"].append(asdict(cell))
                    conversation.tool(call["id"], (cell.output + ("\nERROR: " + cell.error if cell.error else ""))[:16000])
                    if cell.error and execute:
                        console.stop()
                        result["ended_by"] = "live_tool_error"
                        finished = True
                        break
                    if cell.stopped:
                        finished = True
                        break
                if attached:
                    conversation.user("Requested camera observations.", attached[:])
                    attached.clear()
                if finished:
                    break
            else:
                result["ended_by"] = "turn_limit"
        return result
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["motion_calls"] = console.motion_calls
        result["sandbox"] = kernel.sandbox_note if kernel else None
        result["conversation"] = conversation.for_record()
        try:
            console.close()
        finally:
            if kernel:
                kernel.close()
            if host:
                host.close()
            (output/"result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
