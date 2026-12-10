import json

import numpy as np
import pytest

from nexarm_fastrua.native_kinematics import NativeGeometry,forward,inverse

PARAMETERS=[110.45,225,36.97,145,0,130.23,0,50,70.5]


def test_forward_matches_two_real_documented_no_motion_firmware_replies():
    for angles,xyz in [([-16.9,126.1,-70.9,-91.1,8,-75],[82,25,357]),
                       ([1.2,125.2,-90.8,-80,-6.1,-75],[111,-2,304])]:
        pose=forward(angles,PARAMETERS)
        assert np.max(np.abs(pose[:3,3]*1000-xyz))<=.55
        assert np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-8)


def test_native_ik_preserves_measured_pitch_and_roll_and_reconstructs_xyz():
    q=np.array([-16.9,126.1,-70.9,-91.1,8,-75])
    point=forward(q,PARAMETERS)[:3,3]+[.003,-.002,.004]
    candidates=inverse(point,q,PARAMETERS)
    assert candidates
    for result in candidates:
        assert np.allclose(forward(result,PARAMETERS)[:3,3],point,atol=1e-8)
        assert result[1:4].sum()==pytest.approx(q[1:4].sum())
        assert result[4]==q[4] and result[5]==q[5]
    with pytest.raises(ValueError,match="reach"):
        inverse([2,0,0],q,PARAMETERS)


def test_native_profile_refuses_unverified_geometry_and_changed_angle_mapping(tmp_path):
    path=tmp_path/'native.json'
    profile={"verified":False,"kinematics_params_mm":PARAMETERS,"native_angle_deci_deg_per_pulse":[.87890625]*6,
             "native_angle_deci_deg_intercept":[0]*6,"fk_validation_poses":16,"fk_validation_max_coordinate_mm":.49,
             "angle_mapping_max_error_deci_deg":.5}
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError,match="FK checks"):
        NativeGeometry(path)
    profile['verified']=True;path.write_text(json.dumps(profile));geometry=NativeGeometry(path)
    with pytest.raises(ValueError,match="angle mapping changed"):
        geometry.pose({'feedback':[[2000,0]]*6})


def test_firmware_diagnostic_rejects_all_motion_and_mode_opcodes():
    from nexarm_fastrua.firmware_readonly import FirmwareReader
    reader=FirmwareReader()
    try:
        for opcode in [8,50,61,63,68,70,97,98]:
            with pytest.raises(ValueError,match="no-motion"):
                reader.query(opcode)
    finally:reader.close()
