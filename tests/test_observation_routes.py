from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_fastrua.console import MotionRefused, SettledShortfall
from scripts.run_real_hover import Hover
from scripts.run_real_pick_place import PickPlace, ScenePoseError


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
        return [], None, -75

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
