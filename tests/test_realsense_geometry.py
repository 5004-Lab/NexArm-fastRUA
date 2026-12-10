import json

import numpy as np
import pytest

from nexarm_fastrua.realsense_geometry import FactoryGeometry


def geometry(tmp_path,translation=(0,0,0)):
    h,w=3,4
    v,u=np.mgrid[:h,:w]
    k={"fx":10,"fy":10,"ppx":1.5,"ppy":1,"model":"distortion.none","coeffs":[0]*5}
    rays=np.stack([(u-1.5)/10,(v-1)/10,np.ones((h,w))],axis=-1).astype(np.float32)
    transform=np.eye(4);transform[:3,3]=translation
    metadata={"serial":"test","resolution":[w,h],"native_depth_intrinsics":k,
              "rectified_intrinsics":k,"T_color_depth":transform.tolist(),"source":"synthetic test only"}
    path=tmp_path/"geometry.npz"
    np.savez_compressed(path,metadata=np.array(json.dumps(metadata)),depth_rays=rays,
                        map_x=u.astype(np.float32),map_y=v.astype(np.float32))
    return FactoryGeometry(path),k


def test_identity_geometry_preserves_measured_depth_and_invalid_holes(tmp_path):
    g,k=geometry(tmp_path)
    rgb=np.arange(36,dtype=np.uint8).reshape(3,4,3)
    depth=np.full((3,4),.3,np.float32);depth[1,1]=np.nan
    image,aligned,meta=g.apply(rgb,depth,{"serial":"test","intrinsics":k})
    assert np.array_equal(image,rgb)
    assert np.allclose(aligned,depth,equal_nan=True)
    assert meta["rgb_depth_registered"] is True


def test_depth_alignment_uses_optical_extrinsic_and_never_fills_holes(tmp_path):
    g,k=geometry(tmp_path,(.03,0,0))
    image,depth,meta=g.apply(np.zeros((3,4,3),np.uint8),np.full((3,4),.3,np.float32),{"serial":"test","intrinsics":k})
    assert np.isnan(depth[:,0]).all()
    assert np.allclose(depth[:,1:],.3)


def test_geometry_rejects_wrong_serial_or_changed_native_intrinsics(tmp_path):
    g,k=geometry(tmp_path)
    rgb=np.zeros((3,4,3),np.uint8);depth=np.ones((3,4),np.float32)
    with pytest.raises(ValueError,match="serial"):
        g.apply(rgb,depth,{"serial":"other","intrinsics":k})
    with pytest.raises(ValueError,match="calibration changed"):
        g.apply(rgb,depth,{"serial":"test","intrinsics":dict(k,fx=11)})
