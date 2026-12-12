"""Regression coverage for clipped silhouettes and independent opening measurements."""
from types import SimpleNamespace

import numpy as np

from nexarm_fastrua.aperture import placement
from nexarm_fastrua.visual_transfer import prompts


def geometry():
    y,x=np.indices((140,190))
    body=(x<105)&(y>10)&(y<130)
    mouth=(abs(x-43)<24)&(abs(y-55)<20)
    part=(abs(x-145)<10)&(abs(y-60)<39)
    depth=np.where(body & ~mouth,.25,.36)
    frame=SimpleNamespace(rgb=np.zeros((*x.shape,3),np.uint8),depth=depth,
                          metadata={'intrinsics':dict(fx=360,fy=360,ppx=95,ppy=70)})
    def item(mask):
        return SimpleNamespace(mask=mask,score=.9)
    sam=SimpleNamespace(segment=lambda *a,**k:[item(part),item(mouth)])
    return frame,sam,item(body),item(mouth),item(part)


def test_clipped_body_and_ambiguous_source_do_not_change_rim_depth():
    f,sam,body,mouth,part=geometry()
    result,bodies,holes=placement(sam,f,np.eye(4),[body,part],True,sources=[body,part])
    assert len(bodies)==1 and bodies[0] is body
    assert len(holes)==1 and np.array_equal(holes[0].mask,mouth.mask)
    assert result[0]['inner_rim'] and result[0]['top_z']==.25
    np.testing.assert_allclose(result[0]['center'][:2],np.array([-52,-15])*.25/360,atol=.001)


def test_never_use_hidden_edges_or_fill_depth_from_background():
    f,sam,body,mouth,_=geometry()
    f.depth[body.mask & ~mouth.mask]=0
    assert placement(sam,f,np.eye(4),[body],True)[0] is None
    f.depth[:]=.25
    mouth.mask[:]=np.roll(mouth.mask,-20,axis=1)
    assert placement(sam,f,np.eye(4),[body],True)[0] is None


def test_reject_shifted_rim_after_grasp():
    f,sam,body,_,_=geometry()
    old=placement(sam,f,np.eye(4),[body],True)[0][0]
    moved=np.eye(4)
    moved[0,3]=.15
    assert placement(sam,f,moved,[body],True,anchor=old)[0] is None


def test_shape_modifiers_are_not_duplicated():
    assert 'white hollow cylinder' in list(prompts('white cylinder bucket'))
    assert 'red plastic rod' in list(prompts('red plastic shaft'))
