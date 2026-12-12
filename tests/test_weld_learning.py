"""Simulation-only regression tests for the mixed experiment and projected skill path."""
import csv
from collections import Counter
from zipfile import ZipFile

import numpy as np
import pytest

from nexarm_fastrua import lab_data, weld_mixed as mixed, weld_skill
from nexarm_fastrua.lab_data import read
from nexarm_fastrua.weld_mix_service import MixedLab
from nexarm_fastrua.weld_service import DEFAULT
from nexarm_fastrua.weld_skill import Skills,canonical


def test_training_is_balanced_and_never_constructs_holdouts(monkeypatch):
    original=mixed.Fixture
    created=set()
    def spy(cfg):
        created.add(cfg['joint'])
        return original(cfg)
    monkeypatch.setattr(mixed,'Fixture',spy)
    cfg=dict(DEFAULT,seed=113,smoothness=.5)
    w,best,history,schedule=mixed.train(cfg,mixed.TRAIN,2,lambda *_:None,lambda:None)
    assert created==set(mixed.TRAIN)
    assert Counter(r['joint'] for r in schedule)=={j:2 for j in mixed.TRAIN}
    assert np.isfinite(w).all()
    for k,name in enumerate(mixed.METHODS):
        assert best[k]==np.argmax([h['methods'][name]['selection'] for h in history])


def test_full_mix_archive_and_reconstruction(tmp_path):
    lab=MixedLab(tmp_path)
    for joints in [['butt'],list(mixed.JOINTS),['ring','ring'],['x','butt']]:
        with pytest.raises(ValueError):
            lab.start(dict(train=joints))
    key=lab.start(dict(train=['butt','diagonal'],seed=17,repeat=1,epochs=1))['id']
    lab.worker.join(timeout=30)
    r=lab.status(key)['run']
    assert r['state']=='completed',r.get('error')
    assert r['explored']==480 and r['tested']==7*2*4*32
    assert len(r['summary'])==56
    with ZipFile(lab.file(key,'zip')) as z:
        assert not z.testzip()
        rows=list(csv.DictReader(z.read('scores.csv').decode().splitlines()))
    replay=lab.replay(key,'ring',2.25,17,3)
    for row in rows:
        if row['joint']=='ring' and row['noise']=='2.25' and row['episode']=='3':
            assert row['split']=='held'
            k=row['method']
            track=replay['tracks'][k]
            assert track['score']['rmse']==pytest.approx(float(row['rmse']))
            assert track['score']['entry']==pytest.approx(np.mean(np.square(track['mm'][:8]))**.5)
            u=np.array(track['action'][:8])
            d2=np.diff(np.vstack([np.zeros(5),u]),n=2,axis=0)
            assert np.mean(d2*d2)**.5==pytest.approx(track['score']['entry_jitter'])
    with pytest.raises(ValueError):
        lab.replay(key,'ring',2.25,17,-1)


def test_video_learning_is_repeatable_and_phase_anchored(tmp_path):
    lab=Skills(tmp_path)
    a=lab.learn(dict(source='commons',count=12))
    b=lab.learn(dict(source='commons',count=12))
    assert a['weights']==b['weights'] and len(a['augmentations'])==12
    assert a['source']['depth'] is None and a['source']['torch_orientation'] is None
    assert np.allclose([a['path'][0],a['path'][-1]],[[0,0],[1,0]])
    assert len(a['points'])==644
    assert a['comparison'][0]['rmse_pct']>a['comparison'][-1]['rmse_pct']
    assert len(a['phases'])==3
    xy=np.array(a['raw'])
    assert np.allclose(canonical(9*xy@np.array([[0,1],[-1,0]])+5),xy)
    updated=lab.learn(dict(source='commons',count=0,range=[6,25],parent=b['id']))
    assert updated['parent']==b['id'] and updated['weights']!=b['weights']
    replay=lab.simulate(updated['id'],'ring','',None)
    assert len(replay['tracks'])==1
    assert not np.allclose(replay['scene']['tip'],replay['nominal'])
    for bad in [dict(count=100),dict(breaks=[90,20]),dict(parent='../'),dict(range=[0,1])]:
        with pytest.raises(ValueError):
            lab.learn(dict(source='commons',**bad))


def test_split_groups_and_no_fake_experience(tmp_path,monkeypatch):
    path=tmp_path/'skills'
    lab=Skills(path)
    monkeypatch.setattr(weld_skill,'Skills',lambda:lab)
    def sample(key,parent=None):
        return lab.learn(dict(source='user',sha256=key*64,points=[[i/20,i,3] for i in range(50)],
                              count=2,parent=parent))
    a=sample('a')
    b=sample('b',a['id'])
    c=sample('c')
    def build(name,entries):
        folder=tmp_path/name
        folder.mkdir()
        lab_data.build(folder,dict(name=name,source='welding',skills=[r['id'] for r in entries],validation=20))
        return read(folder/'manifest.json')
    m=build('set',[a,b,c])
    assert m['state']=='ready'
    assert m['stats']['groups']==2 and m['stats']['train']+m['stats']['val']==9
    assert m['stats'].get('images',0)==0
    assert not (tmp_path/'set'/'images').exists()
    assert build('dups',[a,a])['state']=='failed'


def test_public_video_export(tmp_path,monkeypatch):
    pytest.importorskip('cv2')
    lab=Skills(tmp_path/'skills')
    monkeypatch.setattr(weld_skill,'Skills',lambda:lab)
    r=lab.learn(dict(source='commons'))
    folder=tmp_path/'set'
    folder.mkdir()
    lab_data.build(folder,dict(name='demo',source='welding',skills=[r['id']],validation=20))
    m=read(folder/'manifest.json')
    assert m['state']=='ready',m
    assert m['stats']['images']==9 and m['stats']['train']==3 and not m['stats']['val']
    with ZipFile(folder/'dataset.zip') as archive:
        assert len([f for f in archive.namelist() if f.endswith('.jpg')])==9
        assert b'"annotation":null' in archive.read('train.jsonl').replace(b'\\',b'')
