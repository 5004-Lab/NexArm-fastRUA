"""No hardware or model calls: verify selection, re-identification and group routing."""
from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_fastrua.target_order import (
    all_categories, choose_target, limit_inventory, refined_target, tabletop_groups, visual_labels,
)


def candidate(x, base_x, score=.844, samples=40):
    grasp = dict(grasp_xyz=[base_x, .04, .03], grasp_samples=samples)
    return dict(pixel_box=[x, 190, x+50, 259], score=score, grasp=grasp)


def test_same_score_is_independent_of_detector_order_and_invalid_depth():
    a, b = candidate(322, .29), candidate(527, .21)
    bad = [dict(grasp=None), candidate(20, float('nan'))]
    for pair in ([a, b], [b, a]):
        assert choose_target(bad+pair) is a
        assert choose_target(bad+pair, True) is b
    assert choose_target(bad) is None
    stronger = candidate(322, .31, score=.95)
    assert choose_target([a, stronger]) is stronger


def test_changed_view_pins_original_object():
    # The leftmost pixel at hover belongs to the neighbour.
    before = [.29, .04, .03]
    original, neighbour = candidate(410, .291), candidate(200, .27)
    assert refined_target([neighbour, original], before) is original['grasp']
    assert refined_target([candidate(18, .1)], before) is None


def test_counts_and_generic_categories():
    assert limit_inventory(['pen','pen','cube'], [], 2) == ['pen','pen']
    assert limit_inventory(['pen','pen','cube'], ['cube','pen'], 2) == ['pen','cube']
    assert visual_labels(['block 1','block 2','screwdriver 1']) == ['block','block','screwdriver']
    assert visual_labels(['orange cup #1','orange cup #2','red cap']) == ['orange cup','orange cup','red cap']
    assert all_categories('把所有杯子放入盒子', ['cup 1','cup 2']) == ['cup']
    assert all_categories('把一个杯子放入盒子', ['cup']) is None


def test_groups_do_not_expand_single_or_excluded_items():
    plan = tabletop_groups('先把桌子上的积木和螺丝刀放入绿色的盒子里。')
    assert [g['targets'] for g in plan] == [[], ['screwdriver']]
    two = tabletop_groups('先把桌子上的积木按照从右到左的顺序放入绿色的盒子里，先然后把桌子上的螺丝刀按照从左到右的顺序放入绿色的盒子里。')
    assert [g['order'] for g in two] == ['right_to_left', 'left_to_right']
    for task in ('不要把积木放进绿色盒子', '把螺丝刀放入绿色盒子', '把一个积木放入绿色盒子',
                 '把蓝色积木放入绿色盒子', '请问积木是否已经放进绿色盒子'):
        assert tabletop_groups(task) is None


@pytest.mark.parametrize('label', ['red cube','eraser','toy car'])
def test_two_graspable_masks_share_the_same_rule(monkeypatch,label):
    from scripts import run_real_hover as hover
    depth = np.full((140,240), .17)
    rgb = np.zeros((140,240,3), dtype=np.uint8)
    frame = SimpleNamespace(rgb=rgb, depth=depth, metadata={
        'intrinsics':dict(ppx=120, ppy=70, fx=250, fy=250)})
    cameras = SimpleNamespace(calibration=lambda **k:(None,np.eye(4)), capture=lambda *a,**k:frame)
    masks = []
    for x in (145, 32):
        mask = np.zeros_like(depth,dtype=bool)
        mask[48:94,x:x+46] = True
        masks.append(SimpleNamespace(box=[x,48,x+46,94], mask=mask, score=.85))
    class Sam:
        def __init__(self,*a,**k):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def segment(self,rgb,text,**k):return masks if text==label else []
    monkeypatch.setattr(hover,'Sam3Client',Sam)
    monkeypatch.setattr(hover,'emit',lambda **k:None)
    monkeypatch.setattr(hover,'trace_picture',lambda *a,**k:None)
    for reverse,expected in [(False,32),(True,145)]:
        _,objects,_=hover.locate(None,cameras,dict(sam3_url='mock',table_z_m=.12),
                                 block=label,require_grasp=True,frame=frame,right_to_left=reverse)
        assert len(objects)==1 and objects[0]['pixel_box'][0]==expected
        masks.reverse()
    depth[:]=0
    with pytest.raises(hover.ScenePoseError,match='有效深度'):
        hover.locate(None,cameras,dict(sam3_url='mock',table_z_m=.12),
                     block=label,require_grasp=True,frame=frame)


def test_mixed_inventory_picks_repeated_instances_once_each(monkeypatch):
    from nexarm_fastrua import model_runtime
    from scripts import run_real_pick_place as pick
    task='先把桌子上的积木和螺丝刀放入绿色的盒子里。'
    args=SimpleNamespace(task=task,automatic=True,continue_held=False,continue_place=False,
                         resume_grasp=None,place_goal=None)
    robot=SimpleNamespace(state=lambda:{},check_joint_readiness=lambda _:None,close=lambda:None)
    counts=iter([2,1,0])
    calls=[]
    monkeypatch.setattr(model_runtime,'ensure_models',lambda *args:None)
    monkeypatch.setattr(pick,'Console',lambda config:robot)
    monkeypatch.setattr(pick,'emit',lambda **kw:None)
    monkeypatch.setattr(pick,'tabletop_inventory',lambda *args,**kwargs:['blue block','blue block','green block'])
    monkeypatch.setattr(pick,'confirmed_count',lambda *args:next(counts))
    monkeypatch.setattr(pick,'run_pick',lambda item,cfg,label,**kw:calls.append((label,item.pick_reverse)))
    pick.run_inventory_groups(args,{'model_url':'mock'},tabletop_groups(task))
    assert calls==[(label,False) for label in ('blue block','blue block','green block','screwdriver','screwdriver')]
    calls.clear()
    counts=iter([3,2,1])
    pick.run_tool_group(args,{'model_url':'mock'},
                        dict(targets=['screwdriver'],destination='green container',count=2,order='right_to_left'))
    assert calls==[('screwdriver',True)]*2
