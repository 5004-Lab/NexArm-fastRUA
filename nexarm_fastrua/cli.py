from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import httpx
import numpy as np
from PIL import Image

from . import ROOT
from .cameras import Cameras, load_calibration, observation_cameras
from .console import Console


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("calibration"):
        calibration = Path(config["calibration"])
        if not calibration.is_absolute():
            config["calibration"] = str(path.parent/calibration)
    for field in ("realsense_geometry","native_geometry"):
        if config.get(field):
            geometry=Path(config[field])
            if not geometry.is_absolute():config[field]=str(path.parent/geometry)
    return config


def doctor(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    console = Console(config)
    cameras = Cameras(console, config)
    report = {"checks": {}, "motion_executed": False}
    required=observation_cameras(config)
    report['required_observation_cameras']=required
    try:
        state = console.state()
        report["robot"] = state
        report["motion_gates"] = console.gates(state)
        for cam in ("head", "wrist", "external"):
            try:
                frame = cameras.capture(cam, refresh=True)
                Image.fromarray(frame.rgb).save(output/f"{cam}.jpg")
                report["checks"][cam] = {"ok": True, "shape": list(frame.rgb.shape), "stamp": frame.stamp}
                if frame.depth is not None:
                    np.save(output/"depth_m.npy", frame.depth)
                    report["depth_metadata"] = frame.metadata
                    report["checks"][cam]["valid_depth_percent"] = float(100*np.isfinite(frame.depth).mean())
            except Exception as exc:
                report["checks"][cam] = {"ok": False, "error": str(exc)}
        try:
            cal, _ = cameras.calibration()
            report["checks"]["calibration"] = {"ok": True, "calibration": cal}
        except Exception as exc:
            report["checks"]["calibration"] = {"ok": False, "error": str(exc)}
        for key, url in (("model", config["model_url"]), ("sam3", config["sam3_url"])):
            try:
                with httpx.Client(timeout=5, trust_env=False) as api:
                    response = api.get(url.rstrip("/")+"/health")
                    response.raise_for_status()
                    info = response.json()
                    report["checks"][key] = {"ok": info.get("ok") is True, "details": info}
            except Exception as exc:
                report["checks"][key] = {"ok": False, "error": str(exc)}
        report["ready_for_live_motion"] = not report["motion_gates"] and all(
            report['checks'][key]['ok'] for key in required+['calibration','model','sam3'])
    finally:
        console.close()
        (output/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("ready_for_live_motion") else 2


def main():
    p = argparse.ArgumentParser(description="NexArm Fast-RUA deployment and real-camera checks")
    p.add_argument("--config", default=str(ROOT/"configs"/"nexarm.example.json"))
    commands = p.add_subparsers(dest="command", required=True)
    d = commands.add_parser("doctor", help="read-only robot, RGB-D, calibration and model checks")
    d.add_argument("--output", default=".runs/doctor-"+datetime.now().strftime("%Y%m%d-%H%M%S"))
    r = commands.add_parser("run", help="real-camera code agent; shadow by default")
    r.add_argument("--task", required=True)
    r.add_argument("--execute", action="store_true", help="enable real arm/gripper motion after all gates pass")
    r.add_argument("--turns", type=int, help="Optional explicit limit; default runs until finish or stop")
    r.add_argument("--output", default=".runs/episode-"+datetime.now().strftime("%Y%m%d-%H%M%S"))
    c = commands.add_parser("calibrate", help="fit camera-to-base transform with held-out physical points")
    c.add_argument("--points", required=True)
    c.add_argument("--output", required=True)
    b = commands.add_parser("chessboard", help="capture real checkerboard RGB-D and camera-relative pose; no robot motion")
    b.add_argument("--columns", type=int, required=True, help="inner corners per row, not square count")
    b.add_argument("--rows", type=int, required=True, help="inner corner rows")
    b.add_argument("--square-mm", type=float, required=True)
    b.add_argument("--output", required=True)
    h = commands.add_parser("handeye-capture", help="read-only multi-pose wrist chessboard collection")
    h.add_argument("--columns", type=int, default=6)
    h.add_argument("--rows", type=int, default=8)
    h.add_argument("--square-mm", type=float, default=24)
    h.add_argument("--count", type=int, default=16)
    h.add_argument("--seconds", type=int, default=600)
    h.add_argument("--output", required=True)
    h.add_argument("--resume", action="store_true", help="continue the same fixed-board session without overwriting samples")
    s = commands.add_parser("handeye-solve", help="solve wrist-camera hand-eye transform with held-out validation")
    s.add_argument("--samples", required=True)
    s.add_argument("--mount-link", choices=["auto","link4","gripper_link","firmware_tcp"], default="auto")
    s.add_argument("--output", required=True)
    a = p.parse_args()
    try:
        if a.command == "calibrate":
            from .calibration import calibrate
            data = calibrate(json.loads(Path(a.points).read_text(encoding="utf-8")))
            output = Path(a.output)
            if output.exists():
                raise ValueError("Choose a new calibration filename to preserve provenance")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(str(output.resolve()))
            return 0
        if a.command == "handeye-solve":
            from .handeye import solve_handeye
            data = solve_handeye(json.loads(Path(a.samples).read_text(encoding="utf-8")), a.mount_link)
            output = Path(a.output)
            if output.exists():
                raise ValueError("Choose a new calibration output filename")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(json.dumps(data, indent=2))
            return 0
        config = load_config(a.config)
        if a.command == "doctor":
            return doctor(config, a.output)
        if a.command == "chessboard":
            from .chessboard import capture_board
            console = Console(config)
            try:
                frame = Cameras(console, config).capture("head", refresh=True)
                result = capture_board(frame, a.output, columns=a.columns, rows=a.rows, square_mm=a.square_mm)
                print(json.dumps({k:v for k,v in result.items() if k not in ("pixels", "board_points_m", "camera_depth_points_m")}, indent=2))
                return 0
            finally:
                console.close()
        if a.command == "handeye-capture":
            from .handeye import collect
            console = Console(config)
            try:
                collect(Cameras(console, config), a.output, columns=a.columns, rows=a.rows,
                        square_mm=a.square_mm, count=a.count, seconds=a.seconds, resume=a.resume)
                return 0
            finally:
                console.close()
        from .runner import run_episode
        result = run_episode(config, a.task, a.output, execute=a.execute, turns=a.turns)
        print(json.dumps({"result": str(Path(a.output).resolve()/"result.json"),
                          "motion_calls": result["motion_calls"], "success": result["success"]}, ensure_ascii=False))
        return 0
    except (RuntimeError, ValueError, OSError, httpx.HTTPError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
