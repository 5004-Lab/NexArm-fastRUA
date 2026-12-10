"""Preserve original samples and derive native poses from their actual MCU feedback."""
import argparse
import json
from pathlib import Path

from nexarm_fastrua.native_kinematics import NativeGeometry


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--samples",required=True)
    p.add_argument("--native-geometry",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    output=Path(args.output)
    if output.exists():raise ValueError("Choose a new derived samples filename")
    native=NativeGeometry(args.native_geometry)
    records=json.loads(Path(args.samples).read_text())
    for record in records:
        record["source_model_T_base_mounts"]=record["T_base_mounts"]
        record["source_model_kinematics_sha256"]=record["kinematics_sha256"]
        record["T_base_mounts"]={"firmware_tcp":native.pose({"feedback":record["feedback"]}).tolist()}
        record["kinematics_sha256"]=native.signature
        record["native_pose_source"]=native.profile["source"]
    output.write_text(json.dumps(records,indent=2),encoding="utf-8")
    print('Derived',len(records),'native poses; original observations and feedback preserved')


if __name__=="__main__":main()
