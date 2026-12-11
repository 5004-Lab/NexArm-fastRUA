from io import BytesIO
import json
import struct
import sys
import time

import httpx
import numpy as np
import pytest

from nexarm_fastrua.cameras import decode_depth, load_calibration
from nexarm_fastrua.calibration import calibrate
from nexarm_fastrua.console import Console, MotionRefused, SettledShortfall
from nexarm_fastrua.gpu_server import hf_messages, parse_reply


def config():
    return {"console_url": "http://127.0.0.1:8765", "tcp_verified": True,
            "workspace_m": [[-.2, -.2, .02], [.3, .3, .4]], "table_z_m": 0,
            "gripper_closed_deg": 0, "gripper_open_deg": 28.6}


def fake_console(cfg=None, power=True, allow=False):
    seen = []
    state = {"connected": True, "power_ok": power, "voltage": 12 if power else 4.2,
             "hz": 10, "tcp": [100, 0, 100], "operator_busy": False, "read_only": False}

    def handler(request):
        seen.append((request.method, request.url.path, json.loads(request.content) if request.content else None))
        if request.url.path == "/api/state":
            return httpx.Response(200, json=state)
        if request.url.path == "/api/session":
            return httpx.Response(200, json={"key": "test-key"})
        return httpx.Response(200, json={"positions": [1]*6})

    http = httpx.Client(base_url="http://127.0.0.1:8765", transport=httpx.MockTransport(handler))
    return Console(cfg or config(), allow_motion=allow, client=http), seen


def test_preview_converts_metres_to_mm_and_never_arms():
    console, seen = fake_console()
    console.preview([.123, -.045, .1])
    posts = [x for x in seen if x[0] == "POST"]
    assert posts == [("POST", "/api/preview-target", {"xyz": [123, -45, 100]})]
    console.close()


def test_shadow_gripper_never_posts_motion():
    console, seen = fake_console()
    with pytest.raises(MotionRefused, match="Read-only"):
        console.gripper("close")
    assert not any(x[0] == "POST" for x in seen)
    console.close()


@pytest.mark.parametrize("axes,accepted", [([6], True), ([3, 6], False)])
def test_opening_shortfall_preserves_feedback_for_visual_verification(monkeypatch, axes, accepted):
    console, seen = fake_console()
    reason = "J6 单轴运动停稳未到位（J6 实测 1250 / 目标 1191）"
    initial = {"feedback": [[2000, 0]] * 5 + [[1834, 0]]}
    stopped = {
        "feedback": [[2003, 0]] * 5 + [[1250, 0]],
        "fastrua_motion_outcome": {"active_axes": axes, "target": [2003] * 5 + [1191]},
        "result": reason, "connected": True, "power_ok": True, "hz": 10,
        "operator_busy": False, "moving": False,
    }

    def shortfall(**kwargs):
        raise SettledShortfall(reason)

    monkeypatch.setattr(console, "_claim_control", lambda: None)
    monkeypatch.setattr(console, "check_joint_command", lambda state, target: [0] * 6)
    monkeypatch.setattr(console, "state", lambda: stopped)
    monkeypatch.setattr(console, "wait_motion", shortfall)
    if accepted:
        result = console.move_jaw(initial, 1191, accept_settled=True)
        assert result["jaw_open_attempt_settled"]
        assert result["feedback"][5][0] == 1250
    else:
        with pytest.raises(SettledShortfall):
            console.move_jaw(initial, 1191, accept_settled=True)
    assert len([request for request in seen if request[1] == "/api/jog"]) == 1
    console.close()


@pytest.mark.parametrize("requested", [True, False])
def test_legacy_controller_can_report_stopped_pose_without_encoder_arrival(monkeypatch, requested):
    console, _ = fake_console()
    target = [1853, 1897, 1965, 2184, 2043, 1892]
    stopped = {
        "result": "关节运动停稳未到位（J3 实测 1941 / 目标 1965）",
        "connected": True, "power_ok": True, "hz": 10, "operator_busy": False, "moving": False,
        "armed": False, "fastrua_motion_outcome": {
            "status": "not_reached", "settled": True, "target": [*target[:5], 1891],
            "residual": [2, -2, -24, 2, 0, 0],
        },
    }
    monkeypatch.setattr(console, "state", lambda: stopped)
    if requested:
        receipt = console.wait_motion(target=target, settle_to_pose=True)
        assert receipt["fastrua_pose_validation_pending"]
        assert receipt["fastrua_motion_outcome"]["residual"][2] == -24
    else:
        with pytest.raises(SettledShortfall):
            console.wait_motion(target=target)
    console.close()


def test_bad_power_blocks_even_explicit_execute():
    console, seen = fake_console(power=False, allow=True)
    with pytest.raises(MotionRefused, match="power_ok=false"):
        console.arm()
    assert not any(x[0] == "POST" for x in seen)
    console.close()


def test_workspace_and_table_constraints():
    console, _ = fake_console()
    with pytest.raises(MotionRefused, match="workspace"):
        console.preview([.4, 0, .1])
    with pytest.raises(MotionRefused):
        console.preview([.1, 0, .001])
    for point in ([float("nan"), 0, .1], [float("inf"), 0, .1], [1, 2]):
        with pytest.raises(ValueError):
            console.preview(point)
    console.close()


def test_missing_tcp_workspace_and_table_refused():
    cfg = config()
    cfg.update(tcp_verified=False, workspace_m=None, table_z_m=None)
    console, _ = fake_console(cfg=cfg, allow=True)
    assert len(console.gates()) == 3
    with pytest.raises(MotionRefused):
        console.arm()
    console.close()


def test_live_move_step_cap_before_arming():
    console, seen = fake_console(allow=True)
    with pytest.raises(MotionRefused, match="max_step_m"):
        console.move([.2, 0, .1])
    assert not any(x[0] == "POST" for x in seen)
    console.close()


def test_nonfinite_safety_configuration_cannot_disable_step_or_table_gates():
    cfg = config()
    cfg.update(table_z_m=float("nan"), max_step_m=float("nan"))
    console, seen = fake_console(cfg=cfg, allow=True)
    with pytest.raises(MotionRefused):
        console.move([.2, 0, .1])
    assert not any(x[0] == "POST" for x in seen)
    console.close()


def test_bad_gripper_values_are_never_clamped():
    console, seen = fake_console(allow=True)
    for value in ("anything", -1, 2, float("nan")):
        with pytest.raises(ValueError):
            console.gripper(value)
    assert not any(x[0] == "POST" for x in seen)
    console.close()


def test_raw_depth_plane_and_zero_invalid_not_preview():
    meta = {"version": 2, "width": 2, "height": 1, "depth_scale_m": .0001}
    header = json.dumps(meta).encode()
    packet = struct.pack("<I", len(header)) + header + np.array([1000, 0, 5000, 5000], dtype="<u2").tobytes()
    depth, _ = decode_depth(packet)
    assert depth[0, 0] == pytest.approx(.1)
    assert np.isnan(depth[0, 1])
    with pytest.raises(ValueError, match="size mismatch"):
        decode_depth(packet[:-1])


def calibration_points():
    rng = np.random.default_rng(5)
    a = rng.uniform(-.1, .1, (9, 3))
    a[:, 2] += .3
    t = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    b = a@t.T + [.05, .02, -.2]
    return {"serial": "test-d405", "resolution": [640, 480], "mount": "fixed",
            "fit": {"camera_m": a[:6].tolist(), "base_m": b[:6].tolist()},
            "validation": {"camera_m": a[6:].tolist(), "base_m": b[6:].tolist()}}


def test_calibration_with_independent_validation_and_serial_binding(tmp_path):
    cal = calibrate(calibration_points())
    assert cal["validation_max_mm"] < 1e-6
    path = tmp_path/"cal.json"
    path.write_text(json.dumps(cal))
    load_calibration(path, serial="test-d405", resolution=(640, 480))
    with pytest.raises(ValueError, match="serial"):
        load_calibration(path, serial="different-camera")
    with pytest.raises(ValueError, match="resolution"):
        load_calibration(path, resolution=(1280, 720))


def test_calibration_rejects_false_validation_and_nonrigid(tmp_path):
    points = calibration_points()
    points["validation"]["base_m"][0][0] += .02
    with pytest.raises(ValueError, match="rejected"):
        calibrate(points)
    points = calibration_points()
    points["validation"]["camera_m"][0] = points["fit"]["camera_m"][0]
    with pytest.raises(ValueError, match="independent"):
        calibrate(points)
    cal = calibrate(calibration_points())
    cal["T_base_camera"][0][0] = 3
    path = tmp_path/"bad.json"
    path.write_text(json.dumps(cal))
    with pytest.raises(ValueError, match="rigid"):
        load_calibration(path)


def test_model_parser_preserves_code_and_does_not_execute_it():
    text = '<think></think>Observe.<tool_call>{"name":"python","arguments":{"code":"print(robot.state())"}}</tool_call>'
    message = parse_reply(text)
    assert message["content"] == "Observe."
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["code"] == "print(robot.state())"
    with pytest.raises(ValueError, match="Unsupported"):
        parse_reply('<tool_call>{"name":"shell","arguments":{"cmd":"rm"}}</tool_call>')


def test_gpu_server_refuses_remote_image_fetches():
    with pytest.raises(ValueError, match="inline"):
        hf_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://example.com/a.jpg"}}]}])


def test_released_qwen35_xml_tool_format_and_multiline_python():
    text = '<tool_call>\n<function=python>\n<parameter=code>\nx = 1\nif x < 2:\n    print(robot.state())\n</parameter>\n</function>\n</tool_call>'
    msg = parse_reply(text)
    code = json.loads(msg["tool_calls"][0]["function"]["arguments"])["code"]
    assert code == 'x = 1\nif x < 2:\n    print(robot.state())'
    with pytest.raises(ValueError, match="Incomplete"):
        parse_reply(text[:-12])


@pytest.mark.skipif(sys.version_info < (3, 10), reason="Upstream host requires supported Python >=3.10")
def test_live_tool_refusal_latches_episode_and_blocks_later_motion():
    from types import SimpleNamespace
    from nexarm_fastrua.host import NexArmHost
    from rua_harness.kernel.host import CallFailed
    events = []
    host = NexArmHost.__new__(NexArmHost)
    host.console = SimpleNamespace(allow_motion=True, stop=lambda: events.append("stop"))
    host.faulted = None

    def refuse(*args, **kwargs):
        raise MotionRefused("target not reachable")

    host.goto = refuse
    host.gripper = lambda *args: events.append("gripper")
    with pytest.raises(CallFailed, match="not reachable"):
        host.dispatch("goto", ("left", [.1, 0, .1]), {})
    with pytest.raises(CallFailed, match="Episode locked"):
        host.dispatch("gripper", ("left", "close"), {})
    assert events == ["stop"]
