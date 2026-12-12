"""Offline task, execution routing and training-data contracts."""
import json
import sys
from zipfile import ZipFile

import pytest

from nexarm_fastrua import lab_data as data, lab_service as service
from nexarm_fastrua.real_jobs import RealJobs
from nexarm_fastrua.task_catalog import TASKS
from nexarm_fastrua.task_plans import checked_plan, parse_task, step


@pytest.mark.parametrize('card',TASKS,ids=[c['id'] for c in TASKS])
def test_library_examples(card):
    for text in card['examples']:
        plan=parse_task(text)
        assert {k:plan[k] for k in ('kind','steps')}==card['plan']
        assert checked_plan(card['negative'])!=card['plan']


def test_composition_and_resets():
    p=parse_task('先复位，再把三个积木从左到右放入绿色盒子，然后把蓝色橡皮放到白碗里，最后自动回到初始位置。')
    assert p['reset_before'] and p['reset_after']
    assert p['steps']==[step([],'green container','left_to_right',3),step(['blue eraser'],'white bowl')]
    assert not parse_task('无需复位，将红色圆柱放进绿色盒子')['reset_before']
    assert parse_task('把桌面上的四个积木按照绿色、红色、蓝色、粉红色依此按放入绿色盒子里。')['steps'][0]['targets']==[
        'green block','red cylinder','blue block','pink puck']
    assert parse_task('这件物体可以放进去吗')['kind']=='observe'
    assert parse_task('只观察，把蓝色积木放进去了吗')['kind']=='observe'
    assert parse_task('复位')['kind']=='park'
    assert parse_task('抓起桌面上竖立的绿色积木，放入绿色容器')['steps']==[step(['upright green block'],'green container')]
    assert parse_task('Put 3 blocks in the green container')['steps']==[step([],'green container','left_to_right',3)]


def test_guard_and_model():
    def model(text):
        return {'kind':'transfer','steps':[step(['orange cork'],'white bowl')]}
    assert parse_task('帮我把橘色软木塞归放到白色碗',model)['source']=='Fast-RUA'
    for text in ['不要把红色圆柱放入白色碗','把它放入绿色盒子','把红色圆柱堆叠到蓝色积木上',
                 '如果看到红色就把橡皮放入白碗','把蓝色橡皮放到神秘容器','把4个积木从右到左放到另一只碗']:
        with pytest.raises(ValueError):
            parse_task(text,model)
    with pytest.raises(ValueError):
        parse_task('把银色螺母放入白色碗',lambda _:dict(kind='transfer',steps=[step(['nut'],'white bowl')],code='goto'))
    for entry in [step(['cup'],'floor'),step(['cup','cup'],'green box'),step(['shaft'],'hole')]:
        assert checked_plan(dict(kind='transfer',steps=[entry]))['steps']==[entry]
    with pytest.raises(ValueError):
        checked_plan(dict(kind='transfer',steps=[step(['cup'],'cup')]))
    assert parse_task('把右侧的物体放入左侧的物体里面。')['steps']==[step(['right object'],'left object')]


def test_preview_binding_without_robot():
    service=RealJobs()
    import time
    service.previews['id']=('复位',{},time.monotonic())
    with pytest.raises(ValueError,match='指令变化'):
        service.start('把蓝色积木放进白碗','id')


def test_batch_wiring(monkeypatch):
    from scripts import run_real_pick_place as script
    groups=[]
    events=[]
    monkeypatch.delenv('NEXARM_TASK_PLAN',raising=False)
    monkeypatch.setattr(script,'load_config',lambda _:dict(model_url='offline'))
    monkeypatch.setattr(script,'emit',lambda **kw:events.append(kw))
    def fake_batch(args,config,batch,**kw):
        groups.append((batch,kw))
        return batch[1]
    monkeypatch.setattr(script,'run_batch',fake_batch)
    monkeypatch.setattr(sys,'argv',['script','config','--automatic','--task','先复位，再把蓝色橡皮放进白色碗，再把红色圆柱放进绿色容器，最后复位'])
    script.main()
    assert [k['resets'] for _,k in groups]==[(True,False),(False,True)]
    assert [k['destination'] for _,k in groups]==['white bowl','green container']
    assert events[-1]['phase']=='model_finish' and events[-1]['verdict']['visual_verified'] is False


@pytest.fixture
def lab(tmp_path,monkeypatch):
    for module in [data,service]:
        monkeypatch.setattr(module,'SETS',tmp_path/'sets')
        monkeypatch.setattr(module,'JOBS',tmp_path/'jobs')
    monkeypatch.setattr(data,'SIM',tmp_path/'sim')
    return service.TrainingLab(local=True)


def build(lab,**options):
    key=lab.create(dict(name='offline',**options))['id']
    lab.builder.join(15)
    return lab.status(dataset=key)['dataset']


def test_build_language(lab):
    m=build(lab,source='templates',tasks=[c['id'] for c in TASKS])
    assert m['state']=='ready'
    groups={}
    with ZipFile(service.artifact('dataset',m['id'])) as archive:
        for part in ['train','val']:
            rows=list(map(json.loads,archive.read(part+'.jsonl').splitlines()))
            assert rows and all(r['rejected'] for r in rows)
            assert len(rows)==m['stats'][part]
            groups[part]={r['meta']['group'] for r in rows}
    assert groups['train'].isdisjoint(groups['val'])
    assert len({e['split'] for e in m['preview']})==2
    with pytest.raises(ValueError):
        lab.train({'dataset':m['id'],'method':'sft'})
    with pytest.raises(ValueError):
        service.artifact('dataset','../escape')


def test_explicit_selection_never_falls_back_to_a_previous_version(lab):
    previous=build(lab,source='templates',tasks=['sequence'])
    assert lab.status()['dataset']['id']==previous['id']
    assert lab.status(dataset='999')['dataset'] is None
    key=lab.create(dict(name='next',source='templates',tasks=['sort']))['id']
    try:
        current=lab.status(dataset=key)['dataset']
        if current:
            assert current['id']==key and current['state'] in ('building','ready')
    finally:
        lab.builder.join(15)
    assert lab.status(dataset=key)['dataset']['state']=='ready'
    with ZipFile(service.artifact('dataset',key)) as archive:
        assert json.loads(archive.read('manifest.json'))['id']==key


def test_annotations(lab):
    row=dict(task='核对桌面',chosen=TASKS[0]['plan'])
    assert build(lab,source='reviewed',rows=[row,row])['stats']['duplicates']==1
    other=dict(row,chosen=TASKS[2]['plan'])
    assert build(lab,source='reviewed',rows=[row,other])['state']=='failed'
    assert build(lab,source='reviewed',rows=[dict(row,rejected=row['chosen'])])['state']=='failed'


def test_episodes(lab):
    for idx,success in enumerate([True,False,True,True]):
        job=data.SIM/str(idx)
        episode=job/'episode'
        episode.mkdir(parents=True)
        data.write(job/'job.json',dict(id=str(idx),mode='agent',state='completed',task='libero_goal_t0',seed=idx%2))
        data.write(episode/'result.json',dict(task='libero_goal_t0',success=success,verdict=dict(success=success)))
        (episode/'cam.jpg').write_bytes(b'fixture')
        data.write(episode/'transcript.json',[
            dict(role='system',content='system'),
            dict(role='user',content=[dict(type='picture',file='../cam.jpg' if idx==3 else 'cam.jpg')]),
            dict(role='assistant',tool_calls=[dict(type='function',function=dict(name='python',arguments={'code':'print(1)'}))])])
    m=build(lab,source='simulation',suite='libero_goal')
    assert m['state']=='ready',m
    assert m['stats']['train']==1 and m['stats']['images']==1 and m['stats']['val']==0
    assert m['stats']['not_successful']==m['stats']['duplicates']==m['stats']['invalid']==1
    with ZipFile(service.artifact('dataset',m['id'])) as archive:
        row=json.loads(archive.read('train.jsonl'))
        assert archive.read(row['images'][0])==b'fixture'
        assert row['messages'][-1]['tool_calls']
