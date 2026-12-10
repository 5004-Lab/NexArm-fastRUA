"""Rectify RGB and z-buffer native depth into the same ideal color pinhole frame."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


class FactoryGeometry:
    def __init__(self,path):
        path=Path(path)
        self.sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as data:
            self.metadata=json.loads(str(data["metadata"]))
            self.rays=data["depth_rays"].copy()
            self.map_x=data["map_x"].copy()
            self.map_y=data["map_y"].copy()
        width,height=self.metadata["resolution"]
        if self.rays.shape!=(height,width,3) or self.map_x.shape!=(height,width) or self.map_y.shape!=(height,width):
            raise ValueError("Factory geometry map dimensions are invalid")
        if not np.isfinite(self.rays).all() or not np.isfinite(self.map_x).all() or not np.isfinite(self.map_y).all():
            raise ValueError("Factory geometry maps contain nonfinite values")
        self.transform=np.asarray(self.metadata["T_color_depth"],float)

    def apply(self,rgb,depth,metadata):
        h,w=depth.shape
        if metadata.get("serial")!=self.metadata["serial"] or [w,h]!=self.metadata["resolution"] or rgb.shape!=(h,w,3):
            raise ValueError("Factory geometry serial or stream resolution mismatch")
        kd=self.metadata["native_depth_intrinsics"]
        if any(abs(float(metadata["intrinsics"][k])-float(kd[k]))>1e-3 for k in ("fx","fy","ppx","ppy")):
            raise ValueError("Native depth calibration changed; export new factory geometry")
        rectified=cv2.remap(rgb,self.map_x,self.map_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        valid=np.isfinite(depth)&(depth>0)
        points=self.rays[valid]*depth[valid,None]
        color=points@self.transform[:3,:3].T+self.transform[:3,3]
        positive=color[:,2]>0
        color=color[positive]
        k=self.metadata["rectified_intrinsics"]
        u=np.rint(color[:,0]*k["fx"]/color[:,2]+k["ppx"]).astype(int)
        v=np.rint(color[:,1]*k["fy"]/color[:,2]+k["ppy"]).astype(int)
        inside=(u>=0)&(u<w)&(v>=0)&(v<h)
        aligned=np.full(h*w,np.inf,np.float32)
        np.minimum.at(aligned,v[inside]*w+u[inside],color[inside,2])
        aligned=aligned.reshape(h,w)
        aligned[~np.isfinite(aligned)]=np.nan
        # Do not interpolate/fill depth. Every valid output z is a measured point.
        return rectified,aligned,dict(metadata,intrinsics=k,native_depth_intrinsics=metadata["intrinsics"],
                                     rgb_depth_registered=True,geometry_sha256=self.sha256,
                                     geometry_source=self.metadata["source"],depth_alignment="factory-extrinsic z-buffer to rectified color")
