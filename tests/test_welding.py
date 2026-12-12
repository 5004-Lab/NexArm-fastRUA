"""Offline experiments only, no external service dependencies."""
import csv
import json
import threading
from zipfile import ZipFile

import numpy as np
import pytest

from nexarm_fastrua.weld_geometry import Fixture, JOINTS
from nexarm_fastrua.weld_policy import TEACHER, ZERO, imitate, learn, rollout
from nexarm_fastrua.weld_service import DEFAULT, WeldLab, check


@pytest.mark.parametrize('kind', JOINTS)
def test_reference_and_contact(kind):
    f=Fixture(dict(DEFAULT,joint=kind))
    assert np.allclose(f.frame @ f.frame.transpose(0,2,1),np.eye(3))
    assert np.allclose(np.linalg.det(f.frame),1)
    assert np.allclose(f.tip-f.root,f.cfg['gap']*f.normal)
    assert np.allclose(f.s[-1],f.n*f.dt*f.cfg['speed'])
    assert f.touches(f.root,f.normal).all()
    assert not f.touches(f.tip,f.normal).any()
    if kind=='ring':
        assert np.allclose(f.root[0],f.root[-1])
        assert np.allclose(f.normal[0],f.normal[-1])
    if kind=='diagonal':
        assert np.allclose(f.root[-1]-f.root[0],f.cfg['length']*np.array([.8,.6,0]))
    if kind=='incline':
        assert np.isclose(np.ptp(f.root[:,2]),f.cfg['length']/2)
    n=0
    for line in f.obj().splitlines():
        if line.startswith('v '):
            n+=1
        if line.startswith(('l ','f ')):
            assert all(1<=int(x)<=n for x in line.split()[1:])


def test_seeded_matched_conditions_and_termination():
    f=Fixture(dict(DEFAULT,noise=3,gap=6))
    stats,t=rollout(f,[ZERO,ZERO],'test',0,32,record=True)
    _,u=rollout(f,[ZERO],'test',0,32,record=True)
    _,v=rollout(f,[ZERO],'train',0,32,record=True)
    assert np.array_equal(t['tcp'][:,0],t['tcp'][:,1])
    assert np.array_equal(t['tcp'][:,0],u['tcp'][:,0])
    assert not np.array_equal(u['tcp'],v['tcp'])
    assert stats['contact'].any()
    assert not np.any(stats['passed'] & stats['contact'])
    assert np.array_equal(t['valid'][1:],t['valid'][:-1]&~t['contact'][:-1])
    assert np.all(t['reward'][t['valid']&t['contact']]==-2)
    assert np.allclose(t['valid'].mean(axis=0),stats['coverage'])


def test_learning_and_selection():
    f=Fixture(DEFAULT)
    stats,t=rollout(f,[TEACHER],'demo',0,24,record=True)
    keep=t['valid']&stats['passed'][None,:,:]
    w=imitate(t['obs'][keep],t['action'][keep])
    assert np.allclose(w,TEACHER,atol=.01)
    with pytest.raises(ValueError):
        imitate(t['obs'][keep][:0],t['action'][keep][:0])
    policy,history=learn(f,w,3,lambda _:None,lambda:None)
    assert history[-1]['train_episodes']==240
    val=rollout(f,[policy],'validation',0,8)['reward'].mean()
    assert np.isclose(val,max(r['reward'] for r in history),atol=1e-6)


def test_export_and_transfer(tmp_path):
    lab=WeldLab(tmp_path)
    def run(action,**kw):
        key=lab.start(dict(action=action,**kw))['id']
        lab.worker.join(timeout=20)
        state=lab.status(key)['run']
        assert state['state']=='completed',state.get('error')
        assert not lab.status()['active']
        with ZipFile(lab.file(key,'zip')) as z:
            assert z.testzip() is None
            assert json.loads(z.read('manifest.json'))['id']==key
            assert 'fixture.obj' in z.namelist()
        with lab.file(key,'csv').open(encoding='utf-8',newline='') as stream:
            rows=list(csv.DictReader(stream))
        assert len(rows)==state['samples']
        assert sum(float(row['terminal']) for row in rows)==state['episodes']*len(state['summary'])
        assert all(not float(r['contact']) or float(r['terminal']) for r in rows)
        assert set(lab.episode(key,0))==set(state['summary'])
        with pytest.raises(ValueError):
            lab.episode(key,state['episodes'])
        return key
    demo=run('collect',count=4)
    with pytest.raises(ValueError):
        lab.start(dict(action='train',config={'gap':7},source=demo))
    trained=run('train',updates=2,source=demo,config={'smoothness':.5})
    params=json.loads(lab.file(trained,'policy').read_bytes())
    assert params['simulation_only'] and params['algorithm']=='BC+ARS'
    eva=run('evaluate',source=trained,config={'joint':'ring','noise':2.25})
    assert lab.status(eva)['run']['episodes']==32
    assert lab.status(eva)['run']['source']==trained
    for key,kind in [(demo,'policy'),(trained,'../state.json'),('../','csv')]:
        with pytest.raises(ValueError):
            lab.file(key,kind)


def test_cancel_and_invalid_config(tmp_path,monkeypatch):
    lab=WeldLab(tmp_path)
    for opts in [{'joint':'x'},{'seed':False},{'gap':float('nan')},{'hardware':True}]:
        with pytest.raises(ValueError):
            check(opts)
    with pytest.raises(ValueError):
        lab.start(dict(action='evaluate'))
    gate=threading.Event()
    def blocked(folder,record,update,stop):
        gate.wait(timeout=5)
        stop()
    monkeypatch.setattr(lab,'execute',blocked)
    key=lab.start(dict(action='train'))['id']
    try:
        with pytest.raises(ValueError):
            lab.start(dict(action='collect'))
        lab.stop(key)
    finally:
        gate.set()
    lab.worker.join(timeout=10)
    assert lab.status(key)['run']['state']=='stopped'
    with pytest.raises(ValueError):
        lab.file(key,'zip')
