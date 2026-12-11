from types import SimpleNamespace

import numpy as np

from nexarm_fastrua.grasp_geometry import match_receptacle
from scripts.run_real_pick_place import PickPlace, requested_batch


def test_task_uses_only_current_pick_observations():
    point = np.array([.23, 0., .04])
    host = PickPlace(None, None, [], point, point, None)
    assert 'scene_memory' not in host._dispatch('task', (), {})
    assert host._dispatch('things', (), {}) == []

def test_partly_occluded_receptacle_requires_matching_visible_rim():
    reference = np.zeros((120, 120, 3), np.uint8)
    outline = np.zeros((120, 120), bool)
    outline[20:100, 20:100] = True
    reference[outline] = (40, 140, 80)
    visible = np.zeros_like(outline)
    visible[20:45, 20:100] = True
    current = np.zeros_like(reference)
    current[visible] = reference[visible]

    match = match_receptacle(reference, outline, current, visible)
    assert match['partially_occluded']
    assert match['visible_reference_fraction'] == .3125
    shifted = np.roll(visible, 18, axis=1)
    assert match_receptacle(reference, outline, current, shifted) is None
    current[visible] = (0, 0, 0)
    assert match_receptacle(reference, outline, current, visible) is None


def test_four_block_request_uses_inventory_or_preserves_colour_order():
    assert requested_batch('把桌面上的四个积木依此按放入绿色盒子里。') == ([], 4)
    assert requested_batch('把桌面上的四个积木按照绿色、红色、蓝色、粉红色依此按放入绿色盒子里。') == (
        ['green block', 'red cylinder', 'blue block', 'pink puck'], 4,
    )


def test_gripper_opens_after_placement_without_a_second_pose_check(monkeypatch):
    state = {"tcp": [311.6, 94.8, 180.7], "feedback": [[0, 0]] * 5 + [[1891, 0]]}
    robot = SimpleNamespace(state=lambda: state, check_joint_readiness=lambda sample: None,
                            config={"table_z_m": 0, "minimum_tcp_clearance_m": .01})
    cameras = SimpleNamespace(capture=lambda *args, **kwargs: SimpleNamespace(rgb=np.zeros((3, 3, 3))))
    grasp = np.array([.22, .02, .03])
    host = PickPlace(robot, cameras, [], grasp, grasp, None)
    host.closed = True
    host.gripped_at = grasp
    host.container_rim_z = .09
    host.container_opening = [[.29, .04], [.41, .04], [.41, .16], [.29, .16]]
    assert host.release_ready(state)
    host.place_completed = True
    called = []

    def jaws(sample, goal, *, closing):
        called.append((goal, closing))
        return {"feedback": [[0, 0]] * 5 + [[1250, 0]]}

    def forbidden(*args, **kwargs):
        raise AssertionError("Opening the gripper must not replan or recheck the placement pose")

    monkeypatch.setattr(host, "set_jaws", jaws)
    monkeypatch.setattr(host, "release_ready", forbidden)
    monkeypatch.setattr(host, "follow_route", forbidden)
    receipt = host.grip("open")
    assert called == [(host.OPEN_PULSE, False)]
    assert receipt["actual_pulse"] == 1250 and not receipt["requires_visual_verification"]
