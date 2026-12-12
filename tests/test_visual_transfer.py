"""Pure parsing and visual grounding; never send a motion command."""
from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_fastrua.visual_transfer import literal_transfer, segment_target


@pytest.mark.parametrize('task,source,destination', [
    ('把右侧的物体放入左侧的物体里面。','right object','left object'),
    ('把右侧的连杆放入左侧的物体里面。','right connecting rod','left object'),
    ('这是一个轴孔装配，把桌面上轴放入孔里。','shaft','hole'),
    ('把桌面上白色的杆子放入白色的桶里。','white rod','white bucket'),
    ('Place the ceramic tile onto the rubber mat','ceramic tile','rubber mat'),
    ('把紫色垫圈放在铝合金托架上','紫色垫圈','铝合金托架'),
])
def test_open_descriptions(task,source,destination):
    assert literal_transfer(task,fallback=True)==([source],destination)


@pytest.mark.parametrize('task',['不要把轴放入孔里','把它放入孔里','把右边的物体放入右边的物体',
                                 '把杆子放入孔里吗？','Put 3 blocks in the green container'])
def test_dont_invent_roles_or_change_quantity(task):
    assert literal_transfer(task,fallback=True) is None


def test_ground_position_and_omit_wrist_jaws():
    # The gripper had the highest right-side score on the original frame.
    masks=[SimpleNamespace(box=box,score=.9) for box in (
        (460,330,639,479),(80,330,270,479),(369,157,446,342),(69,248,241,371))]
    sam=SimpleNamespace(segment=lambda rgb,text,min_score:masks if text=='object' else [])
    rgb=np.zeros((480,640,3),np.uint8)
    assert segment_target(sam,rgb,'right object',wrist=True)==[masks[2]]
    assert segment_target(sam,rgb,'left object',wrist=True)==[masks[3]]
    assert segment_target(sam,rgb,'right object',wrist=True,refinement=True)==masks[2:]


def test_unlisted_names_pass_through():
    seen=[]
    sam=SimpleNamespace(segment=lambda rgb,text,min_score:seen.append(text) or [])
    segment_target(sam,np.zeros((480,640,3),np.uint8),'aluminium heat sink')
    assert seen==['aluminium heat sink']
