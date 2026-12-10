"""In-memory calibration for the existing, proven console motion controller.

The original console files and default service remain untouched. A dedicated
Fast-RUA service owns the same hardware only while this overlay is running.
"""
import hashlib
import json

import numpy as np


def apply_calibration(model,native,table_z_m):
    if table_z_m is None or not np.isfinite(table_z_m) or not -.2<=table_z_m<=.2:
        raise ValueError("Measured tabletop height is required for the calibrated controller")
    joints=json.loads((model.ROOT/'src/joints.json').read_text())
    # Start from the exact original URDF geometry and its zero-angle axes.
    original_zero=np.asarray([j['zero'] for j in joints])
    original_scale=np.asarray([j['sign']/j['ticks'] for j in joints])
    model.ZERO,model.SCALE=original_zero,original_scale
    tree=model.KINEMATIC_TREE
    v2=next(item[2] for item in tree if item[1]=='link3')
    v3=next(item[2] for item in tree if item[1]=='link4')
    links=model.transforms(original_zero)
    v4=links['link4'][1].T@(model.tool_position(links)-links['link4'][0])
    urdf=np.array([np.arctan2(v[2],v[0]) for v in (v2,v3,v4)])
    p=native.parameters
    offsets=np.arctan2(-p[[2,4,6]],p[[1,3,5]])
    constant=np.degrees([0,urdf[0]-offsets[0],urdf[1]-urdf[0]+offsets[0]-offsets[1],
                         urdf[2]-urdf[1]+offsets[1]-offsets[2],0])
    direction=np.array([1,-1,-1,-1,-1])
    slope=np.radians(direction*native.slope[:5]/10)
    zero=-(direction*native.intercept[:5]/10+constant)/(direction*native.slope[:5]/10)
    envelope=np.asarray(native.profile['observed_pulse_envelope'])
    for i in range(5):
        joints[i].update(zero=round(float(zero[i]),10),ticks=round(float(1/abs(slope[i])),10),sign=int(np.sign(slope[i])),
                         min=int(min(joints[i]['min'],envelope[0,i])),max=int(max(joints[i]['max'],envelope[1,i])))
    model.JOINTS=joints
    model.ZERO=np.asarray([j['zero'] for j in joints])
    model.SCALE=np.asarray([j['sign']/j['ticks'] for j in joints])
    model.FLOOR=round(1000*table_z_m,9)
    errors=[]
    feedback=native.profile.get('validation_feedback',[])
    if len(feedback)<12:
        raise ValueError("Controller overlay requires preserved real firmware validation poses")
    for values in feedback:
        pulses=[v[0] for v in values]
        predicted=np.asarray(model.tool_position(model.transforms(pulses)))
        expected=native.pose({'feedback':values})[:3,3]*1000
        errors.append(float(np.linalg.norm(predicted-expected)))
    if max(errors)>1.5:
        raise ValueError(f"Calibrated URDF collision model disagrees with verified native TCP by {max(errors):.2f}mm")
    metadata={'native_geometry_signature':native.signature,'joints':joints,'floor_mm':model.FLOOR,
              'verified_pose_count':len(errors),'native_vs_urdf_max_tcp_error_mm':round(max(errors),6),
              'source':'in-memory overlay; original source/configuration files unchanged'}
    signature=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
    return metadata,signature
