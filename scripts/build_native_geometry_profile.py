"""Build a private native geometry profile from preserved real read-only audits."""
import argparse
import json
from pathlib import Path

import numpy as np

from nexarm_fastrua.native_kinematics import forward


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--samples",required=True)
    p.add_argument("--parameters-audit",required=True)
    p.add_argument("--fk-audit",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    records=json.loads(Path(a.samples).read_text())
    parameters=json.loads(Path(a.parameters_audit).read_text())["64"]["kinematics_params"]
    checks=json.loads(Path(a.fk_audit).read_text())
    if len(records)!=len(checks) or len(records)<12:
        raise ValueError("Every physical calibration posture needs a no-motion firmware FK check")
    errors=[]
    for record,check in zip(records,checks):
        actual=check["firmware_fk_raw"]
        angles=np.asarray([p[1] for p in record["feedback"]])/10
        errors.append(float(np.max(np.abs(forward(angles,parameters)[:3,3]*1000-actual[:3]))))
    if max(errors)>.55:
        raise ValueError("Native FK does not match the documented firmware responses")
    feedback=np.asarray([r["feedback"] for r in records],float)
    slopes=np.array([.87890625]*3+[-.87890625]+[.87890625]*2)
    intercept=np.median(feedback[:,:,1]-feedback[:,:,0]*slopes,axis=0)
    angle_error=float(np.max(np.abs(feedback[:,:,0]*slopes+intercept-feedback[:,:,1])))
    if angle_error>2:raise ValueError("Firmware angle mapping is not stable across the recorded poses")
    result={"verified":True,"frame":"firmware_tcp","source":"actual command-64 parameters and command-6 FK responses; no motion",
            "kinematics_params_mm":parameters,"fk_validation_poses":len(checks),"fk_validation_max_coordinate_mm":max(errors),
            "native_angle_deci_deg_per_pulse":slopes.tolist(),"native_angle_deci_deg_intercept":intercept.tolist(),
            "angle_mapping_max_error_deci_deg":angle_error,
            "validation_feedback":[r["feedback"] for r in records],
            "observed_pulse_envelope":[feedback[:,:,0].min(0).tolist(),feedback[:,:,0].max(0).tolist()]}
    output=Path(a.output)
    if output.exists():raise ValueError("Choose a new native geometry profile filename")
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
