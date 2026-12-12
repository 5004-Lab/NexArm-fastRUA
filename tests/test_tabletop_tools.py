from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_fastrua.tabletop_tools import measure_handle, same_handle, screwdriver_group
from scripts import run_real_pick_place as pick


def test_repeated_instruction():
    group = screwdriver_group('把桌面的螺丝刀依此放入绿色盒子里。')
    assert group['targets'] == ['screwdriver'] and group['count'] is None
    assert screwdriver_group('把桌面上的两把螺丝刀依次放进绿色容器里')['count'] == 2
    for task in ('不要把螺丝刀依次放入绿色盒子里', '把一把螺丝刀放入绿色盒子里', '观察螺丝刀'):
        assert screwdriver_group(task) is None


def test_handle_with_missing_shaft_and_table_clearance():
    mask = np.zeros((120, 220), bool)
    mask[46:74, 30:100] = True
    mask[58:62, 100:211] = True
    depth = np.full(mask.shape, .4)
    depth[mask] = np.nan
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = .4
    def measure():
        return measure_handle(mask, depth, dict(fx=400, fy=400, ppx=65, ppy=60), transform, -.008, .010)
    with pytest.raises(ValueError, match='深度不足'):
        measure()
    depth[46:74, 30:100] = .386
    depth[50:52, 45:90] = np.nan
    obj = measure()
    assert obj['height_mm'] == pytest.approx(14)
    x, y, z = obj['grasp']['grasp_xyz']
    assert abs(x) < .003 and abs(y) < .003 and .010 <= z < .014
    depth[46:74, 30:100] = .393
    assert measure()['grasp'] is None


def test_refinement_does_not_switch_handles():
    a = dict(center=[.2,.1,.02],grasp={'grasp_xyz':[.2,.1,.01]})
    b = dict(center=[.3,-.1,.02],grasp={'grasp_xyz':[.3,-.1,.01]})
    assert same_handle([b,a],a['center']) is a['grasp']
    with pytest.raises(ValueError):
        same_handle([b],a['center'])


@pytest.mark.parametrize('counts,expected', [([2,1,0],2),([2,2],1)])
def test_group_recounts_after_release(monkeypatch,counts,expected):
    from nexarm_fastrua import model_runtime
    robot=SimpleNamespace(state=lambda:{},check_joint_readiness=lambda state:None,close=lambda:None)
    monkeypatch.setattr(model_runtime,'ensure_models',lambda *args:None)
    monkeypatch.setattr(pick,'Console',lambda cfg:robot)
    monkeypatch.setattr(pick,'confirmed_count',lambda *args:counts.pop(0))
    calls=[]
    monkeypatch.setattr(pick,'run_pick',lambda item,cfg,label,**kw:calls.append(label))
    group=screwdriver_group('把桌面的螺丝刀依次放入绿色盒子里')
    if expected==1:
        with pytest.raises(pick.ScenePoseError,match='松爪后'):
            pick.run_tool_group(SimpleNamespace(),{'model_url':'test'},group)
    else:
        pick.run_tool_group(SimpleNamespace(),{'model_url':'test'},group)
    assert calls==['screwdriver']*expected
