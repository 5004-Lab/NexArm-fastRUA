"""Simulation-only data collection and policy experiments. No control or model RPC."""
from __future__ import annotations

import csv
import json
import math
import threading
import time
from zipfile import ZIP_DEFLATED, ZipFile

from . import ROOT
from .lab_data import write,read
from .lab_service import at

BASE=ROOT/'.runs/welding'
DEFAULT={'joint':'diagonal','length':144,'gap':9,'speed':10,'noise':1.5,'seed':42,'smoothness':2.0}
ALLOWED={'length':(80,240),'gap':(6,16),'speed':(4,18),'noise':(0,3),'seed':(0,9999999),'smoothness':(0,3)}
FILES={'zip':'experiment.zip','obj':'fixture.obj','csv':'samples.csv','policy':'policy.json',
       'scores':'scores.csv','curve':'learning.csv'}
ENGINE='torch-tracking-v1'


def check(raw):
    from .weld_geometry import JOINTS
    if not isinstance(raw,dict) or set(raw)-set(DEFAULT):
        raise ValueError('仅接受焊缝仿真参数')
    cfg={**DEFAULT,**raw}
    if not isinstance(cfg['joint'],str) or cfg['joint'] not in JOINTS:
        raise ValueError('接头类型无效')
    for name,(a,b) in ALLOWED.items():
        v=cfg[name]
        if type(v) not in (int,float) or not math.isfinite(v) or not a<=v<=b:
            raise ValueError(f'{name} 范围为 {a}–{b}')
    if type(cfg['seed'])!=int:
        raise ValueError('种子应为整数')
    return cfg


def write_samples(folder,f,labels,stats,trace,stop):
    """Archive per-step events, including contact failures. Exclude post-terminal padding."""
    from .weld_policy import COORDS
    import numpy as np
    replay=folder/'episodes'
    replay.mkdir()
    with (folder/'samples.csv').open('w',newline='',encoding='utf-8') as out:
        rows=csv.writer(out)
        rows.writerow(['policy','episode','step','time_s','s_mm',
            *[key+'_'+axis for key in ('seam','reference_tcp','tcp','reference_axis','axis') for axis in 'xyz'],
            *COORDS,'position_mm','angle_deg','reward','contact','terminal',
            *['obs_'+c+'_'+v for c in COORDS for v in ('state','rate','integral')],
            *['action_'+c for c in COORDS]])
        for e in range(trace['valid'].shape[2]):
            stop()
            frames={}
            for p,label in enumerate(labels):
                n=int(trace['valid'][:,p,e].sum())
                arr=lambda key:trace[key][:n,p,e]
                frames[label]={key:np.round(arr(key),6).tolist() for key in
                                ['tcp','axis','mm','deg','reward','error']}
                frames[label]['contact']=bool(stats['contact'][p,e])
                frames[label]['passed']=bool(stats['passed'][p,e])
                frames[label]['rmse']=round(float(stats['rmse'][p,e]),5)
                steps=np.arange(1,n+1)
                numeric=np.column_stack([steps*f.dt,f.s[1:n+1],f.root[1:n+1],f.tip[1:n+1],arr('tcp'),
                    f.normal[1:n+1],arr('axis'),arr('error'),arr('mm'),arr('deg'),arr('reward'),
                    arr('contact'),steps==n,arr('obs').reshape(n,15),arr('action')])
                rows.writerows([label,e,i,*values] for i,values in enumerate(numeric.round(7).tolist(),1))
            write(replay/(str(e)+'.json'),frames)
    with (folder/'scores.csv').open('w',newline='',encoding='utf-8') as out:
        writer=csv.writer(out)
        writer.writerow(['policy','episode',*stats])
        for p,label in enumerate(labels):
            for e in range(trace['valid'].shape[2]):
                writer.writerow([label,e,*[col[p,e].item() for col in stats.values()]])


class WeldLab:
    def __init__(self,base=None):
        self.base=base or BASE
        self.lock=threading.RLock()
        self.active=None
        self.cancel=threading.Event()
        self.worker=None

    def status(self,id=''):
        with self.lock:
            records=[]
            for file in sorted(self.base.glob('*/state.json'),reverse=True):
                try:
                    record=read(file)
                except (OSError,ValueError):
                    continue
                if record['state']=='running' and record['id']!=self.active:
                    record.update(state='interrupted',phase='服务中断')
                records.append(record)
            focus=id or self.active or (records[0]['id'] if records else '')
            selected=next((r for r in records if r['id']==focus),None)
            return dict(active=self.active,run=selected,
                        runs=[{k:r[k] for k in ('id','action','state','config','started')} for r in records])

    def scene(self,config):
        from .weld_geometry import Fixture,JOINTS
        return dict(**Fixture(check(config)).scene(),joints=JOINTS)

    def completed(self,key):
        folder=at(self.base,key)
        state=read(folder/'state.json')
        if state['state']!='completed' or state['engine']!=ENGINE:
            raise ValueError('请选择本版已完成的仿真实验')
        return folder,state

    def file(self,id,kind):
        folder,_=self.completed(id)
        if kind not in FILES or not (folder/FILES[kind]).is_file():
            raise ValueError('该实验没有此类文件')
        return folder/FILES[kind]

    def episode(self,id,index):
        folder,record=self.completed(id)
        if type(index)!=int or not 0<=index<record['episodes']:
            raise ValueError('回合编号无效')
        return read(folder/'episodes'/(str(index)+'.json'))

    def stop(self,id):
        with self.lock:
            if not id or self.active!=id:
                raise ValueError('实验已经结束')
            self.cancel.set()
            return {'id':id}

    def start(self,options):
        if not isinstance(options,dict) or set(options)-{'config','action','count','updates','source'}:
            raise ValueError('不支持该仿真请求')
        cfg=check(options.get('config',{}))
        action=options.get('action')
        count=options.get('count',24)
        updates=options.get('updates',32)
        source=options.get('source') or None
        if action not in ('collect','train','evaluate'):
            raise ValueError('请选择采集、训练或迁移评估')
        if type(count)!=int or not 4<=count<=128 or type(updates)!=int or not 1<=updates<=200:
            raise ValueError('采集回合数 4–128，训练迭代数 1–200')
        if action=='evaluate' and not source:
            raise ValueError('请先选择已训练的策略')
        if source:
            _,previous=self.completed(source)
            if action=='train' and previous['action']=='collect':
                if any(previous['config'].get(k)!=v for k,v in cfg.items() if k!='smoothness'):
                    raise ValueError('示范与训练配置不同，请载入所选示范的配置，或选择从零训练')
            elif action!='evaluate' or previous['action']!='train':
                raise ValueError('数据或策略类型不匹配')
        return self.launch(cfg,action,source=source,updates=updates if action=='train' else 0,
                           count=count if action=='collect' else 0)

    def launch(self,cfg,action,**extra):
        with self.lock:
            if self.active:
                raise ValueError('已有焊缝实验运行中')
            folder=self.base/str(time.time_ns())
            folder.mkdir(parents=True)
            record=dict(id=folder.name,config=cfg,engine=ENGINE,action=action,started=time.time(),
                        state='running',phase='构建三维工件',progress=0,curve=[],**extra)
            write(folder/'state.json',record)
            self.active=folder.name
            self.cancel.clear()
            self.worker=threading.Thread(target=self.run,args=(folder,record),daemon=True)
            self.worker.start()
            return {'id':folder.name}

    def run(self,folder,record):
        def stop():
            if self.cancel.is_set():
                raise InterruptedError('已停止本次实验')
        def update(phase,progress,**values):
            stop()
            record.update(phase=phase,progress=progress,**values)
            with self.lock:
                write(folder/'state.json',record)
        try:
            self.execute(folder,record,update,stop)
        except InterruptedError:
            record.update(state='stopped',phase='已停止')
        except Exception as exc:
            record.update(state='failed',phase='实验中断',error=str(exc)[:450])
        finally:
            with self.lock:
                record['finished']=time.time()
                try:
                    write(folder/'state.json',record)
                finally:
                    self.active=None

    def execute(self,folder,record,update,stop):
        import numpy as np
        from .weld_geometry import Fixture
        from .weld_policy import ZERO,TEACHER,TEST_SIZE,LIMIT_MM,LIMIT_DEG,imitate,rollout,learn,summary
        f=Fixture(record['config'])
        (folder/'fixture.obj').write_text(f.obj(),encoding='ascii')
        write(folder/'scene.json',f.scene())
        source=record['source']
        action=record['action']
        if action=='collect':
            update('采集带扰动的控制器示范',15)
            labels=['PD']
            stats,trace=rollout(f,[TEACHER],'demo',0,record['count'],record=True,stop=stop)
            # Successful trajectories only for imitation. The exported CSV includes all attempts.
            use=trace['valid'] & stats['passed'][None,:,:]
            np.savez_compressed(folder/'demo.npz',obs=trace['obs'][use],action=trace['action'][use])
            record['usable_steps']=int(use.sum())
            record['split']='demo'
        else:
            labels=['Open','PD']
            policies=[ZERO,TEACHER]
            if action=='train':
                initial=ZERO
                if source:
                    update('用合格示范拟合初始策略',4)
                    with np.load(self.file_demo(source),allow_pickle=False) as data:
                        initial=imitate(data['obs'],data['action'])
                    labels.append('BC')
                    policies.append(initial)
                steps=record['updates']
                def report(history):
                    i=history[-1]['iteration']
                    update(f'ARS 策略搜索 · {i} / {steps}',6+int(69*i/steps),curve=history)
                weights,history=learn(f,initial,steps,report,stop)
                with (folder/'learning.csv').open('w',newline='',encoding='utf-8') as out:
                    writer=csv.DictWriter(out,fieldnames=list(history[0]))
                    writer.writeheader()
                    writer.writerows(history)
                write(folder/'policy.json',dict(engine=ENGINE,config=record['config'],source=source,
                      algorithm='BC+ARS' if source else 'ARS',weights=weights.tolist(),
                      best_iteration=history[-1]['best'],simulation_only=True))
            else:
                weights=np.array(read(self.file(source,'policy'))['weights'])
            labels.append('ARS')
            policies.append(weights)
            update('独立测试集 · 配对评估',78)
            stats,trace=rollout(f,policies,'test',0,TEST_SIZE,record=True,stop=stop)
            record['split']='test'
        record.update(summary={label:summary(stats,i) for i,label in enumerate(labels)},
                      episodes=stats['passed'].shape[1],samples=int(trace['valid'].sum()),
                      limits=dict(p95_mm=LIMIT_MM,p95_deg=LIMIT_DEG))
        update('写入轨迹、动作、奖励与模型',86)
        write_samples(folder,f,labels,stats,trace,stop)
        update('打包实验',96)
        record.update(phase='已完成',state='completed',progress=100,finished=time.time())
        with ZipFile(folder/'experiment.zip','w',ZIP_DEFLATED) as archive:
            for name in ('fixture.obj','scene.json','samples.csv','scores.csv','learning.csv','policy.json','demo.npz'):
                if (folder/name).is_file():
                    archive.write(folder/name,name)
            archive.writestr('manifest.json',json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False))

    def file_demo(self,id):
        return self.completed(id)[0]/'demo.npz'


def register_welding(app,lab):
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    def call(fn,*args):
        try:
            return fn(*args)
        except (ValueError,OSError,TypeError,KeyError,ImportError) as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.get('/api/rl/weld/status')
    def status(id:str=''):
        return lab.status(id)

    @app.get('/api/rl/weld/episode')
    def episode(id:str,index:int):
        return call(lab.episode,id,index)

    @app.get('/api/rl/weld/file')
    def file(id:str,kind:str):
        path=call(lab.file,id,kind)
        return FileResponse(path,filename=id+'-'+path.name)

    @app.post('/api/rl/weld/scene')
    def scene(body:dict):
        return call(lab.scene,body)

    @app.post('/api/rl/weld/start')
    def start(body:dict):
        return call(lab.start,body)

    @app.post('/api/rl/weld/stop')
    def stop(body:dict):
        return call(lab.stop,body.get('id'))

    from .weld_mix_service import MixedLab
    from .weld_skill import Skills
    mixed=MixedLab()
    skills=Skills()

    @app.get('/api/rl/weld/mix/status')
    def mixed_status(id:str=''):
        return mixed.status(id)

    @app.post('/api/rl/weld/mix/start')
    def mixed_start(body:dict):
        return call(mixed.start,body)

    @app.post('/api/rl/weld/mix/stop')
    def mixed_stop(body:dict):
        return call(mixed.stop,body.get('id'))

    @app.get('/api/rl/weld/mix/replay')
    def mixed_replay(id:str,joint:str,noise:float,seed:int,episode:int):
        return call(mixed.replay,id,joint,noise,seed,episode)

    @app.get('/api/rl/weld/mix/file')
    def mixed_file(id:str,kind:str):
        path=call(mixed.file,id,kind)
        return FileResponse(path,filename=id+'-'+path.name)

    @app.get('/api/rl/weld/skill/list')
    def skill_list():
        return skills.list()

    @app.get('/api/rl/weld/skill/get')
    def skill_get(id:str):
        return call(skills.get,id)

    @app.post('/api/rl/weld/skill/learn')
    def skill_learn(body:dict):
        return call(skills.learn,body)

    @app.get('/api/rl/weld/skill/replay')
    def skill_replay(id:str,joint:str,mix:str=''):
        return call(skills.simulate,id,joint,mix,mixed)
