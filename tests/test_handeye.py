import json
import sys

import cv2
import numpy as np
import pytest

from nexarm_fastrua.cameras import load_calibration
from nexarm_fastrua.chessboard import object_points
from nexarm_fastrua.handeye import solve_for_link, solve_handeye

pytestmark=pytest.mark.skipif(sys.version_info<(3,10),reason="Calibration runtime requires the project's Python >=3.10")


def pose(rotation, xyz):
    t = np.eye(4)
    t[:3,:3] = cv2.Rodrigues(np.asarray(rotation,float))[0]
    t[:3,3] = xyz
    return t


def samples():
    rng = np.random.default_rng(14)
    x = pose([.1,-.05,.12],[.025,.01,.04])
    board = pose([.02,.03,0],[.2,.1,0])
    records = []
    for _ in range(20):
        g = pose(rng.uniform(-.4,.4,3),rng.uniform(-.1,.1,3)+[0,0,.3])
        after_roll = g@pose([0,0,rng.uniform(-.5,.5)],[0,0,.04])
        c = np.linalg.inv(x)@np.linalg.inv(g)@board
        records.append({"T_camera_board":c.tolist(),"T_base_mounts":{"link4":g.tolist(),"gripper_link":after_roll.tolist()},
                        "serial":"synthetic-test-only","resolution":[640,480],"square_mm":25,"inner_corners":[6,8],
                        "kinematics_sha256":"test-model","board_points_m":object_points(6,8,.025).tolist()})
    return records,x


def test_eye_in_hand_convention_and_independent_validation(tmp_path):
    records,x = samples()
    result = solve_handeye(records)
    assert result["mount_link"] == "link4"
    assert np.allclose(result["T_mount_camera"],x,atol=1e-8)
    assert result["validation_max_mm"] < 1e-5
    file = tmp_path/"handeye.json"
    file.write_text(json.dumps(result))
    load_calibration(file,serial="synthetic-test-only",resolution=(640,480),mount="wrist")
    with pytest.raises(ValueError,match="mounting"):
        load_calibration(file,mount="fixed")


def test_handeye_rejects_moved_board_and_degenerate_motion():
    records,_ = samples()
    records[3]["T_camera_board"][0][3] += .03
    with pytest.raises(ValueError,match="validation failed"):
        solve_for_link(records,"link4")
    records,_ = samples()
    for record in records:
        record["T_base_mounts"]["link4"] = np.eye(4).tolist()
    with pytest.raises(ValueError,match="independent rotations"):
        solve_for_link(records,"link4")


def test_handeye_never_accepts_too_few_poses_or_changed_model():
    records,_ = samples()
    with pytest.raises(ValueError,match="at least 12"):
        solve_for_link(records[:8],"link4")
    records[4]["kinematics_sha256"] = "different-model"
    with pytest.raises(ValueError,match="changed"):
        solve_for_link(records,"link4")


def test_noisy_handeye_refines_only_extrinsics_and_preserves_metric_board_size():
    records,_=samples()
    rng=np.random.default_rng(31)
    for record in records:
        pose=np.asarray(record['T_camera_board'])
        pose[:3,3]+=rng.normal(0,.0004,3)
        pose[:3,:3]=cv2.Rodrigues(rng.normal(0,.002,3))[0]@pose[:3,:3]
        record['T_camera_board']=pose.tolist()
    result=solve_for_link(records,'link4')
    assert result['training_only_se3_refinement'] is True
    assert result['validation_max_mm']<5
    assert result['square_mm']==25
    assert result['fit_poses']==15 and result['validation_poses']==5
