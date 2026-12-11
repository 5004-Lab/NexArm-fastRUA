from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_fastrua.console import MotionRefused, SettledShortfall
from scripts.run_real_hover import Hover
from scripts.run_real_pick_place import PickPlace, ScenePoseError


def test_route_continues_from_feedback_after_15_mm_shortfall(monkeypatch):
    goal_xyz = np.array([.12632, .08676, .13292])
    second_xyz = np.array([.138, .078, .08])
    start = np.array([1710, 2200, 1470, 2300, 2042, 1191])
    target = np.array([1660, 2204, 1472, 2370, 2042, 1191])
    measured = np.array([1660, 2204, 1434, 2370, 2042, 1191])
    second_target = np.array([1712, 1900, 1450, 2277, 2042, 1191])
    initial = {"feedback": [[pulse, 0] for pulse in start], "tcp": [140, 70, 160]}
    stopped = {
        "feedback": [[pulse, 0] for pulse in measured],
        "tcp": [116.9, 78.8, 123.3],
        "fastrua_pose_validation_pending": True,
    }
    final = {"feedback": [[pulse, 0] for pulse in second_target], "tcp": (second_xyz * 1000).tolist()}
    samples = iter([initial, stopped])
    robot = SimpleNamespace(state=lambda: next(samples), check_joint_readiness=lambda state: None)
    host = Hover(robot, None, goal_xyz, [], None, True)
    checked = []
    commands = []

    def check(source, destination, *args, **kwargs):
        checked.append((source.tolist(), destination.tolist()))

    def execute(state, command):
        commands.append((state, command.tolist()))
        return stopped if state is initial else final

    monkeypatch.setattr(host, "check_joint_segment", check)
    monkeypatch.setattr(host, "execute_segment", execute)
    assert host.follow_route(initial, [(goal_xyz, target), (second_xyz, second_target)], None) is final
    assert commands == [(initial, target.tolist()), (stopped, second_target.tolist())]
    assert (measured.tolist(), measured.tolist()) in checked
    assert (measured.tolist(), second_target.tolist()) in checked
    receipt = host.motion_result(stopped, np.linalg.norm(stopped["tcp"] - goal_xyz * 1000))
    assert receipt["settled"]
    assert receipt["error_mm"] == pytest.approx(15.6, abs=.1)


def test_pick_hover_passes_measured_pose_below_nominal_height_to_descent(monkeypatch):
    initial = {"tcp": [122.3, 70.0, 183.9], "feedback": [[1700, 0]] * 6}
    stopped = {"tcp": [125.5, 72.4, 127.8], "feedback": [[1690, 0]] * 6}
    robot = SimpleNamespace(state=lambda: initial, check_joint_readiness=lambda state: None)
    host = PickPlace(robot, None, [], np.array([.1364, .0796, .0236]), np.array([.1364, .0796, .22]), None)
    hover_route = [(host.hover, np.array([1704, 2204, 1504, 2400, 2042, 1191]))]
    monkeypatch.setattr(host, "approach_plan", lambda state, origin: (hover_route, -75))

    def follow(state, route, clearance):
        assert route is hover_route
        assert clearance is None
        return stopped

    monkeypatch.setattr(host, "follow_route", follow)
    host.motion_stage = "hover"
    host.goal = host.hover
    assert host.move()["actual_xyz"] == pytest.approx([.1255, .0724, .1278])
    assert stopped["tcp"][2] < host.hover[2] * 1000 - 5

    def descend(state):
        assert state is stopped
        return [], None

    monkeypatch.setattr(host, "grasp_and_separate", descend)
    host.motion_stage = "grasp"
    assert host.movement_plan(stopped, np.asarray(stopped["tcp"]) / 1000) == ([], None)


def test_release_prefers_opening_center_before_joint_travel(monkeypatch):
    state = {"tcp": [140, 75, 195], "feedback": [[10, 0]] * 6}
    robot = SimpleNamespace(config={"table_z_m": 0.})
    host = PickPlace(robot, None, [], np.array([.14, .08, .024]), np.array([.14, .08, .22]), None)
    host.remember_container({"center": [.30, .06], "top_z": .078,
                             "opening_xy": [[.24, .02], [.36, .02], [.36, .10], [.24, .10]]})
    attempts = []

    def carry(state, target, *, clearance_z):
        attempts.append(target)
        assert clearance_z == pytest.approx(.112)
        return [(target, np.full(6, 10))]

    monkeypatch.setattr(host, "carry_path", carry)
    monkeypatch.setattr(host, "route_cost", lambda state, route: route[0][0][2])
    target = host.reachable_release(state, host.cached_container)
    assert target[:2] == pytest.approx([.30, .06])
    assert all(np.allclose(point[:2], target[:2]) for point in attempts)


@pytest.mark.parametrize("crosses_rim", [False, True])
def test_retraction_can_lift_from_outside_without_crossing_the_rim(monkeypatch, crosses_rim):
    state = {"tcp": [230, 60, 120], "feedback": [[10, 0]] * 6}
    host = PickPlace(None, None, [], np.array([.14, .08, .024]), np.array([.14, .08, .22]), None)
    host.remember_container({"center": [.30, .06], "top_z": .078,
                             "opening_xy": [[.24, .02], [.36, .02], [.36, .10], [.24, .10]]})
    monkeypatch.setattr(host, "carry_path", lambda state, target: [(target, np.full(6, 10))])
    monkeypatch.setattr(host, "check_carry_height", lambda *args: None)
    x = .25 if crosses_rim else .23
    monkeypatch.setattr(host, "segment_tcp", lambda *args: iter([np.array([.23, .06, .12]), np.array([x, .06, .121])]))
    if crosses_rim:
        with pytest.raises(MotionRefused, match="容器边缘"):
            host.release_retreat(state, .14)
    else:
        assert host.release_retreat(state, .14)[-1][0] == pytest.approx([.23, .06, .20])


def test_observation_keeps_safe_stopped_pose_after_waypoint_shortfall(monkeypatch):
    stopped = {
        "tcp": [101.4, 64.8, 186.9],
        "result": "已停稳，等待位姿验收",
        "feedback": [[1676, -326], [2517, 1311], [1424, -1448],
                     [2346, -261], [2042, -5], [1191, -753]],
    }
    robot = SimpleNamespace(state=lambda: stopped, check_joint_readiness=lambda state: None)
    invalidated = []
    host = Hover(robot, SimpleNamespace(invalidate=lambda: invalidated.append(True)), None, [], None, True)
    checked = []

    def shortfall(*args):
        raise SettledShortfall("末端残差 15.5 mm", controller_result=stopped["result"])

    monkeypatch.setattr(host, "follow_route", shortfall)
    monkeypatch.setattr(host, "check_joint_segment", lambda a, b, **kw: checked.append((a.tolist(), b.tolist(), kw)))
    assert host.move_for_observation({}, [], .16) is stopped
    assert checked == [([1676, 2517, 1424, 2346, 2042, 1191], [1676, 2517, 1424, 2346, 2042, 1191],
                        {"clearance_z": .16})]
    assert invalidated == [True]

    def power_fault(*args):
        raise MotionRefused("供电中断")

    monkeypatch.setattr(host, "follow_route", power_fault)
    with pytest.raises(MotionRefused, match="供电中断"):
        host.move_for_observation({}, [])
    assert invalidated == [True]


@pytest.mark.parametrize("visible_after_moving", [True, False])
def test_pick_preview_requires_container_measurement_at_actual_view(monkeypatch, visible_after_moving):
    stopped = {"tcp": [101.4, 64.8, 186.9], "feedback": [[1, 0]] * 6}
    robot = SimpleNamespace(state=lambda: stopped, check_joint_readiness=lambda state: None)
    host = PickPlace(robot, None, [], np.array([.117, .08, .01]), np.array([.117, .08, .22]), None)
    operations = []

    def measure():
        operations.append("measure")
        if "observe" in operations and visible_after_moving:
            host.remember_container({"center": [.33, .09], "top_z": .06,
                                     "opening_xy": [[.27, .04], [.39, .04], [.39, .14], [.27, .14]]})
            return {"native_depth_points": 200}
        return None

    def observe():
        operations.append("observe")
        if measure() is None:
            raise ScenePoseError("没有可用的容器深度")

    def approach(state, origin):
        operations.append("approach")
        assert state is stopped
        assert np.allclose(origin, [.1014, .0648, .1869])
        return [], -75

    monkeypatch.setattr(host, "verified_container_opening", measure)
    monkeypatch.setattr(host, "find_container_view", observe)
    monkeypatch.setattr(host, "approach_plan", approach)
    if visible_after_moving:
        host.preview_pick({"tcp": [116, 80, 220]})
        assert operations == ["measure", "observe", "measure", "approach"]
    else:
        with pytest.raises(ScenePoseError, match="没有可用的容器深度"):
            host.preview_pick({"tcp": [116, 80, 220]})
        assert operations == ["measure", "observe", "measure"]
