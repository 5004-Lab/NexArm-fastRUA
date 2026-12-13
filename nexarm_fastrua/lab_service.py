"""One GPU-local builder and one isolated trainer, with persistent run records."""
from __future__ import annotations

from collections import deque
import json
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from . import ROOT
from .lab_data import SETS, JOBS, build, read, write
from .task_catalog import TASKS, SIM_TASKS

MODEL=Path(os.environ.get('FASTRUA_TRAIN_MODEL',os.environ.get('MODEL_PATH',
           '/mnt/disk_2T/wangji/models/Fast-RUA-4B-SFT')))
ACTIVE=('starting','running','stopping','building')


def at(root,key):
    if not isinstance(key,str) or not key.isascii() or not key.isdigit() or len(key)>24:
        raise ValueError('无效记录编号')
    folder=(root/key).resolve()
    if folder.parent!=root.resolve() or not folder.is_dir():
        raise ValueError('记录不存在')
    return folder


def files(root,filename):
    for path in sorted(root.glob('*/'+filename),reverse=True):
        try:
            yield read(path)
        except (ValueError,OSError):
            continue


def artifact(kind,key):
    if kind in ('dataset','train','val'):
        folder=at(SETS,key)
        if read(folder/'manifest.json')['state']!='ready':
            raise ValueError('数据集尚未就绪')
        return folder/('dataset.zip' if kind=='dataset' else kind+'.jsonl')
    folder=at(JOBS,key)
    if kind=='weights' and read(folder/'status.json')['state']=='completed':
        return folder/'adapter.zip'
    if kind=='metrics':
        return folder/'metrics.jsonl'
    raise ValueError('文件尚不可用')


def prerequisites():
    missing=[name for name in ('torch','transformers','peft','accelerate') if not importlib.util.find_spec(name)]
    if not (MODEL/'config.json').is_file() or not (MODEL/'.verified.json').is_file():
        missing.append('已核验的 4B 基座模型')
    return missing


class TrainingLab:
    def __init__(self,lock=None,busy=lambda:False,local=False):
        self.lock=lock or threading.RLock()
        self.busy=busy
        self.local=local
        self.builder=None
        self.build_id=None
        self.process=None
        self.run_id=None

    def training(self):
        return self.process is not None and self.process.poll() is None

    def status(self,selected=None,dataset=None):
        with self.lock:
            # Sample activity first. A worker can publish its final manifest and
            # exit between reading the file and checking is_alive()/poll().
            building=bool(self.builder and self.builder.is_alive())
            training=self.training()
            batches=list(files(SETS,'manifest.json'))
            jobs=list(files(JOBS,'status.json'))
            for item in batches:
                if item['state']=='building' and not (item['id']==self.build_id and building):
                    item['state']='interrupted'
            for item in jobs:
                if item['state'] in ACTIVE and (item['id']!=self.run_id or not training):
                    item['state']='interrupted'
            def select(records,key):
                if not key:
                    return records[0] if records else None
                # A record can be transiently absent during an atomic replace.
                # Never substitute a different version for an explicit request.
                return next((item for item in records if item['id']==key),None)
            current=select(jobs,selected)
            selected_set=select(batches,dataset)
            points=[]
            if current:
                path=at(JOBS,current['id'])/'metrics.jsonl'
                if path.is_file():
                    with path.open(encoding='utf-8') as stream:
                        for line in deque(stream,maxlen=2000):
                            try:
                                points.append(json.loads(line))
                            except ValueError:
                                continue
            return dict(datasets=[{k:v for k,v in b.items() if k!='preview'} for b in batches],
                        dataset=selected_set,jobs=jobs,run=current,metrics=points,local=self.local,
                        active=training,building=building,
                        missing=['本地预览不运行训练'] if self.local else prerequisites())

    def create(self,options):
        source=options.get('source')
        name=options.get('name')
        validation=options.get('validation',20)
        if not isinstance(name,str) or not 1<=len(name.strip())<=72:
            raise ValueError('请填写数据集名称')
        if type(validation)!=int or not 0<=validation<=40:
            raise ValueError('验证集占比应为 0–40%')
        if source=='templates':
            ids=options.get('tasks')
            if not isinstance(ids,list) or not ids or not all(key in [t['id'] for t in TASKS] for key in ids):
                raise ValueError('请选择任务类型')
        elif source=='welding':
            keys=options.get('skills')
            if options.get('reviewed') is not True or not isinstance(keys,list) or not 1<=len(keys)<=100:
                raise ValueError('请勾选已审核的视频示范版本')
            from .weld_skill import BASE
            for key in keys:
                at(BASE,key)
        elif source=='reviewed':
            rows=options.get('rows')
            if not isinstance(rows,list) or not rows:
                raise ValueError('请先添加已审核的样本')
            for row in rows:
                if not isinstance(row,dict) or not isinstance(row.get('task'),str) or not row.get('chosen'):
                    raise ValueError('缺少指令或标注')
                row['origin']='reviewed/'+str(row.get('run_id') or 'manual')[:32]
                row['family']='人工审核'
        elif source!='simulation' or options.get('suite','') not in ['',*[s[0] for s in SIM_TASKS]]:
            raise ValueError('未知数据来源或仿真套件')
        with self.lock:
            if self.builder and self.builder.is_alive():
                raise ValueError('正在构建另一份数据集')
            folder=SETS/str(time.time_ns())
            folder.mkdir(parents=True)
            write(folder/'manifest.json',dict(id=folder.name,name=name,state='building',source=source,phase='准备数据'))
            self.build_id=folder.name
            self.builder=threading.Thread(target=build,args=(folder,{**options,'validation':validation}),daemon=True)
            self.builder.start()
            return {'id':folder.name}

    def train(self,options):
        if self.local:
            raise ValueError('本地预览仅开放数据构建')
        dataset=read(at(SETS,options.get('dataset'))/'manifest.json')
        method=options.get('method')
        if dataset['state']!='ready' or method not in ('sft','dpo'):
            raise ValueError('请选择可用数据集和训练方法')
        if method=='dpo' and not dataset['stats'].get('train_pairs'):
            raise ValueError('DPO 需要同一指令的优选与拒选答案')
        epochs,rank,lr=options.get('epochs'),options.get('rank'),options.get('lr')
        if type(epochs)!=int or not 1<=epochs<=20 or rank not in (4,8,16,32) or type(rank)!=int:
            raise ValueError('轮数或 LoRA 秩无效')
        if type(lr) not in (float,int) or not math.isfinite(lr) or not 1e-7<=lr<=1e-3:
            raise ValueError('学习率应在 1e-7 至 1e-3 之间')
        parent=options.get('parent') or None
        if parent:
            previous=read(at(JOBS,parent)/'status.json')
            if (method!='dpo' or previous['state']!='completed' or previous['method']!='sft'
                    or previous['dataset']!=dataset['id']):
                raise ValueError('请选择同一数据集已完成的 SFT 任务作为起点')
            rank=previous['rank']
        with self.lock:
            if self.training() or self.busy():
                raise ValueError('已有训练或仿真占用设备')
            missing=prerequisites()
            if missing:
                raise ValueError('缺少 '+', '.join(missing))
            identifier=str(time.time_ns())
            folder=JOBS/identifier
            folder.mkdir(parents=True)
            record=dict(id=identifier,state='starting',started=time.time(),phase='等待读取显存',
                        dataset=dataset['id'],name=dataset['name'],method=method,epochs=epochs,
                        rank=rank,lr=lr,parent=parent,step=0,model=MODEL.name)
            write(folder/'status.json',record)
            with (folder/'console.log').open('w',encoding='utf-8') as log:
                self.process=subprocess.Popen([sys.executable,'-u','-m','nexarm_fastrua.train_adapter',identifier],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.run_id=identifier
            threading.Thread(target=self.watch,args=(self.process,folder),daemon=True).start()
            return {'id':identifier}

    def watch(self,process,folder):
        rc=process.wait()
        with self.lock:
            state=read(folder/'status.json')
            if state['state'] in ACTIVE:
                stopped=(folder/'cancel').exists()
                state.update(state='stopped' if stopped else 'failed',finished=time.time(),
                             phase='已停止' if stopped else f'训练进程退出，代码 {rc}')
                write(folder/'status.json',state)

    def stop(self,identifier):
        with self.lock:
            if not self.training() or identifier!=self.run_id:
                raise ValueError('该任务已结束或不属于当前进程')
            (at(JOBS,identifier)/'cancel').touch()
            self.process.terminate()
            return {'id':identifier}


def register_lab(app,lab):
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    def run(action,*args):
        try:
            return action(*args)
        except (ValueError,KeyError,OSError,TypeError) as error:
            raise HTTPException(409,str(error)) from error

    from . import weld_study

    @app.get('/api/rl/lab/corpus')
    def corpus(dataset:str=''):
        return run(weld_study.report,dataset)

    @app.get('/api/rl/lab/sample')
    def sample(dataset:str,clip:str,window:str=''):
        return FileResponse(run(weld_study.sample,dataset,clip,window),media_type='image/jpeg')

    @app.get('/api/rl/lab/transfer')
    def transfer(dataset:str,clip:str,joint:str):
        return run(weld_study.replay,dataset,clip,joint)

    @app.get('/api/rl/lab/status')
    def lab_status(run_id:str='',dataset:str=''):
        return run(lab.status,run_id,dataset)

    @app.get('/api/rl/lab/file')
    def download(kind:str,id:str):
        file=run(artifact,kind,id)
        if not file.is_file():
            raise HTTPException(404,'文件尚未生成')
        return FileResponse(file,filename=id+'-'+file.name)

    @app.post('/api/rl/lab/build')
    def create(body:dict):
        return run(lab.create,body)

    @app.post('/api/rl/lab/train')
    def train(body:dict):
        return run(lab.train,body)

    @app.post('/api/rl/lab/stop')
    def stop(body:dict):
        return run(lab.stop,body.get('id'))
