"""Read factory calibration without opening streams; run with the installed RealSense SDK.

SDK projection/deprojection builds lookup maps once. Runtime never treats the
depth imager's K as the RGB K or substitutes the filtered preview for raw depth.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyrealsense2 as rs


def intrinsic(k):
    return {"fx":k.fx,"fy":k.fy,"ppx":k.ppx,"ppy":k.ppy,"model":str(k.model),"coeffs":list(k.coeffs)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--serial",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    output=Path(args.output)
    if output.exists():
        raise ValueError("Choose a new factory geometry filename")
    context=rs.context()
    device=next(d for d in context.query_devices() if d.get_info(rs.camera_info.serial_number)==args.serial)
    profiles=[]
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            if profile.is_video_stream_profile():
                video=profile.as_video_stream_profile()
                if video.width()==640 and video.height()==480 and profile.fps()==15:
                    profiles.append(profile)
    depth=next(p for p in profiles if p.stream_type()==rs.stream.depth and p.format()==rs.format.z16)
    color=next(p for p in profiles if p.stream_type()==rs.stream.color and p.format()==rs.format.rgb8)
    kd,kc=depth.as_video_stream_profile().get_intrinsics(),color.as_video_stream_profile().get_intrinsics()
    e=depth.get_extrinsics_to(color)
    # RealSense extrinsics arrays are column-major, unlike NumPy's default reshape.
    rotation=np.array(e.rotation).reshape(3,3,order="F")
    transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=e.translation
    rays=np.empty((480,640,3),np.float32)
    maps=np.empty((480,640,2),np.float32)
    for v in range(480):
        for u in range(640):
            rays[v,u]=rs.rs2_deproject_pixel_to_point(kd,[float(u),float(v)],1.0)
            maps[v,u]=rs.rs2_project_point_to_pixel(kc,[(u-kc.ppx)/kc.fx,(v-kc.ppy)/kc.fy,1.0])
    rectified=intrinsic(kc);rectified.update(model="distortion.none",coeffs=[0.0]*5)
    metadata={"serial":args.serial,"resolution":[640,480],"fps":15,
              "native_depth_intrinsics":intrinsic(kd),"native_color_intrinsics":intrinsic(kc),
              "rectified_intrinsics":rectified,"T_color_depth":transform.tolist(),
              "source":"pyrealsense2 factory profile; SDK deprojection/projection lookup maps"}
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,metadata=np.array(json.dumps(metadata)),depth_rays=rays,map_x=maps[:,:,0],map_y=maps[:,:,1])
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":main()
