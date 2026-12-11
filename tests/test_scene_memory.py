from types import SimpleNamespace

import numpy as np

from nexarm_fastrua import scene_memory
from scripts.run_real_pick_place import PickPlace, requested_batch


def test_new_episode_reuses_only_positions_in_the_same_calibration(tmp_path, monkeypatch):
    config = {'table_z_m': 0.0}
    frame = SimpleNamespace(metadata={'robot_feedback': [[2000, 0]] * 6})
    monkeypatch.setattr(scene_memory, 'DIRECTORY', tmp_path / 'first-run')
    first = scene_memory.SceneMemory(config)
    first.observe('cup', {'center': [0.23, 0.0, 0.04]}, frame)

    monkeypatch.setattr(scene_memory, 'DIRECTORY', tmp_path / 'next-run')
    second = scene_memory.SceneMemory(config)
    assert second.position('cup')['view_pulses'] == [2000] * 5
    second.observe('cup', {'center': [0.24, 0.0, 0.04]}, frame)
    assert second.position('cup')['initial_position_m'] == [0.23, 0.0, 0.04]
    assert scene_memory.SceneMemory({'table_z_m': .01}).position('cup') is None
    second.mark('cup', 'placed', destination='basket')
    assert scene_memory.SceneMemory(config).position('cup') is None


def test_partly_occluded_receptacle_requires_matching_visible_rim():
    reference = np.zeros((120, 120, 3), np.uint8)
    outline = np.zeros((120, 120), bool)
    outline[20:100, 20:100] = True
    reference[outline] = (40, 140, 80)
    visible = np.zeros_like(outline)
    visible[20:45, 20:100] = True
    current = np.zeros_like(reference)
    current[visible] = reference[visible]

    match = scene_memory.match_receptacle(reference, outline, current, visible)
    assert match['partially_occluded']
    assert match['visible_reference_fraction'] == .3125
    shifted = np.roll(visible, 18, axis=1)
    assert scene_memory.match_receptacle(reference, outline, current, shifted) is None
    current[visible] = (0, 0, 0)
    assert scene_memory.match_receptacle(reference, outline, current, visible) is None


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
    assert receipt["actual_pulse"] == 1250 and receipt["requires_visual_verification"]
