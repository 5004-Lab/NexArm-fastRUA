"""Real Fast-RUA processes and their actual persisted workbench records."""
from __future__ import annotations
from http.client import HTTPConnection
import hashlib
import json
import shutil
import uuid
import os
from pathlib import Path
import signal
import secrets
import subprocess
import threading
import time

from . import ROOT
from .real_replay import process_steps,read_events

DATA=ROOT/'.runs/real'
VIDEO_VIEWS=('all','external','depth','wrist','agent')


def record_folder(identifier):
    if not isinstance(identifier,str) or not identifier.isascii() or not identifier.isdigit():
        raise ValueError('无效的运行编号')
    folder=DATA/identifier
    file=folder/'job.json'
    if folder.is_symlink() or file.is_symlink() or not file.is_file():
        raise ValueError('找不到这条运行记录')
    return folder


def video_path(identifier,view):
    folder=record_folder(identifier)
    if view not in VIDEO_VIEWS:
        raise ValueError('无效的录像请求')
    path=folder/'video'/f'{view}.mp4'
    if path.resolve()!=path.absolute() or not path.is_file():
        raise ValueError('本次运行未生成该视角的录像')
    return path


def start_video(folder,env,started):
    # The recorder only reads camera snapshots and the event journal. Closing
    # its input (even when the gateway exits) ends recording, independently
    # of the robot process group and its stop signal.
    try:
        with (folder/'video.log').open('wb') as log:
            return subprocess.Popen([str(ROOT/'.venv/bin/python'),'-u',
                                     str(ROOT/'scripts/record_real_video.py'),str(folder),str(started)],
                                    cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=log,
                                    stderr=subprocess.STDOUT,start_new_session=True)
    except OSError:
        return None


def save_job(folder,job):
    temporary=folder/'job.tmp'
    temporary.write_text(json.dumps(job,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(folder/'job.json')


class RealJobs:
    def __init__(self, geometry=None):
        self.geometry=geometry
        self.previews={}
        self.lock=threading.Lock();self.process=None;self.job=None
        self.recorder=None
        self.calibration_action=None
        self.manual=None
        self.exports={}
        self.writing=set()
        self.job=next((job for job in self.list() if job['state']!='manual'),None)

    def robot(self):
        connection=HTTPConnection('127.0.0.1',8765,timeout=2)
        try:
            connection.request('GET','/api/state');response=connection.getresponse();s=json.loads(response.read())
            robot={k:s.get(k) for k in ('connected','port','power_ok','voltage','moving','operator_busy','read_only','tcp','angles','feedback','result','hz')}
            if self.geometry:
                robot['tool_pose']=self.geometry.live_pose(s)
            return robot
        except Exception as error:return {'connected':False,'error':str(error)}
        finally:connection.close()

    @staticmethod
    def start_blocker(robot, job_active):
        if job_active:
            return '已有真机任务正在执行或停止'
        if robot.get('error'):
            return '暂时无法读取机械臂控制器状态'
        if not robot.get('connected'):
            if robot.get('port'):
                return '机械臂六轴反馈已中断，请检查控制 USB 连接'
            return '未连接机械臂控制 USB'
        if not robot.get('power_ok'):
            return '机械臂供电未就绪'
        if robot.get('read_only'):
            return '机械臂控制器处于只读模式'
        if robot.get('moving') or robot.get('operator_busy'):
            return '机械臂被占用，请等待当前操作结束'
        return ''

    def read(self, identifier):
        folder=record_folder(identifier)
        job=json.loads((folder/'job.json').read_text(encoding='utf-8'))
        if job.get('id')!=identifier:
            raise ValueError('运行编号与目录不一致')
        if identifier not in self.writing:
            if job['state']=='running':
                job['state']='interrupted'
            if job.get('video',{}).get('state') in ('recording','finalizing'):
                job['video']={'state':'error'}
        return job

    def list(self):
        jobs=[]
        for file in DATA.glob('*/job.json'):
            try:jobs.append(self.read(file.parent.name))
            except (ValueError,OSError,KeyError):continue
        return sorted(jobs,key=lambda j:j.get('started_at',0),reverse=True)

    @staticmethod
    def trash_info():
        trash=DATA/'.trash'
        if trash.is_symlink():
            raise ValueError('无效的回收目录')
        ids=sorted(p.name for p in trash.glob('*') if p.name.isascii() and p.name.isdigit()
                   and not p.is_symlink() and p.is_dir())
        stamp=hashlib.sha256(','.join(ids).encode()).hexdigest()
        return {'count':len(ids),'stamp':stamp},ids

    def bulk_change(self,body):
        # Called under the same lock as record edits and recorder finalization.
        action=body['action']
        trash=DATA/'.trash'
        if action=='empty_trash':
            info,ids=self.trash_info()
            if body.get('stamp')!=info['stamp']:
                raise ValueError('回收目录已有变化，请重新确认')
            for key in ids:
                shutil.rmtree(trash/key)
            return {'removed':len(ids)}

        ids=body.get('ids')
        if not isinstance(ids,list) or not ids or not all(isinstance(i,str) for i in ids):
            raise ValueError('请先选择运行记录')
        ids=list(dict.fromkeys(ids))
        for key in ids:
            self.read(key)
            if key in self.writing:
                raise ValueError('选中的记录仍在执行或录像，请刷新后重试')

        if action=='prepare_export':
            video=body.get('video','none')
            if video not in ('none','all','report'):
                raise ValueError('未知的导出格式')
            now=time.monotonic()
            self.exports={k:v for k,v in self.exports.items() if v[0]>now}
            token=uuid.uuid4().hex
            self.exports[token]=(now+900,ids,video)
            return {'batch':token}

        trash.mkdir(exist_ok=True)
        if trash.is_symlink() or any((trash/key).exists() or (trash/key).is_symlink() for key in ids):
            raise ValueError('回收目录存在冲突，请检查后重试')
        moved=[]
        try:
            for key in ids:
                (DATA/key).rename(trash/key)
                moved.append(key)
        except OSError:
            for key in reversed(moved):
                (trash/key).rename(DATA/key)
            raise
        if self.job and self.job['id'] in ids:
            self.job=None
        return {'deleted':ids}

    def change_record(self,body):
        def field(key,limit,required=False):
            value=body.get(key,'')
            if not isinstance(value,str) or len(value)>limit or (required and not value.strip()):
                raise ValueError('请检查记录内容和长度')
            return value.strip()

        action=body.get('action')
        with self.lock:
            if action in ('batch_delete','prepare_export','empty_trash'):
                return self.bulk_change(body)
            if action=='delete':
                key=body.get('id')
                self.bulk_change({'action':'batch_delete','ids':[key]})
                return {'deleted':key}
            if action=='create':
                stamp=time.time()
                job=dict(id=str(time.time_ns()),mode='manual',state='manual',
                         started_at=stamp,finished_at=stamp,task=field('task',800,True))
            elif action=='edit':
                identifier=body.get('id')
                job=self.read(identifier)
                if identifier in self.writing:
                    raise ValueError('任务正在运行或录像尚未写完')
                if 'task' in body:
                    if job['state']!='manual':
                        raise ValueError('实际执行的指令不可改写，请编辑名称和备注')
                    job['task']=field('task',800,True)
            else:
                raise ValueError('未知的记录操作')
            job.update(title=field('title',120),notes=field('notes',2000),updated_at=time.time())
            folder=DATA/job['id']
            if action=='create':
                folder.mkdir(parents=True)
            save_job(folder,job)
            if self.job and self.job['id']==job['id']:
                self.job=job
            return job

    def archive(self,identifier,stream,batch=None):
        from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
        ids,video=[identifier],'none'
        if batch is not None:
            with self.lock:
                spec=self.exports.get(batch)
            if not spec or spec[0]<time.monotonic():
                raise ValueError('导出链接已过期，请重新选择记录')
            _,ids,video=spec
        with ZipFile(stream,'w',compression=ZIP_DEFLATED,compresslevel=1) as archive:
            manifest=[]
            for key in ids:
                job=self.read(key)
                folder=record_folder(key)
                prefix=key+'/' if batch is not None else ''
                archive.writestr(prefix+'job.json',json.dumps(job,ensure_ascii=False,indent=2))
                steps=process_steps(job,read_events(folder))
                archive.writestr(prefix+'steps.json',json.dumps(steps,ensure_ascii=False,indent=2))
                for path in [folder/'events.jsonl',folder/'console.log',*(folder/'pictures').glob('*')]:
                    if (path.suffix in ('.jsonl','.log','.jpg','.png') and path.is_file()
                            and path.resolve()==path.absolute()):
                        archive.write(path,prefix+path.relative_to(folder).as_posix())
                entry={k:job.get(k) for k in ('id','title','task','started_at','state')}
                if video!='none':
                    entry['video']='无录像'
                    if (folder/'video/all.mp4').is_file():
                        source=video_path(key,'all')
                        if video=='report':
                            from .real_report import report_video
                            source=report_video(source,job)
                        entry['video']=prefix+video+'.mp4'
                        archive.write(source,entry['video'],compress_type=ZIP_STORED)
                manifest.append(entry)
            if batch is not None:
                archive.writestr('index.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        stream.seek(0)

    def status(self,identifier=None):
        with self.lock:
            result=dict(self.job or {'state':'idle'})
            job_active=self.process is not None and self.process.poll() is None
        if identifier:
            result=self.read(identifier)
        robot=self.robot()
        blocker='机械臂控制台正在执行操作' if self.manual and self.manual.status.get('active') else (
            '标定工作台正在使用机械臂' if self.calibration_action else self.start_blocker(robot,job_active))
        result.update(robot=robot,job_active=job_active,start_blocker=blocker,
                      model='Fast-RUA-4B-SFT',vision='SAM3',hardware_motion=True)
        connection=HTTPConnection('127.0.0.1',8765,timeout=2)
        try:
            connection.request('GET','/api/camera-info');response=connection.getresponse();result['cameras']=json.loads(response.read())
        except Exception:result['cameras']={}
        finally:connection.close()
        if result.get('id'):
            folder=DATA/result['id']
            events=read_events(folder)
            result['steps']=process_steps(result,events)
            result['events']=events
            if result.get('state')!='running' and events:
                result['finished_at']=max(result.get('finished_at',0),max(e.get('at',0) for e in events))
            result['pictures']=[{**e,'path':result['id']+'/'+e['path']} for e in events if e.get('path')]
            result['turn']=max([e.get('turn',0) for e in events]+[0])
            result['phase']=events[-1].get('phase','initializing') if events else 'initializing'
            if (folder/'console.log').is_file():result['log']=(folder/'console.log').read_text(errors='replace')[-20000:]
            verdicts=[e for e in events if e.get('phase')=='model_finish']
            if verdicts:result['verdict']=verdicts[-1]
        return result

    def preview(self,task):
        from .task_plans import parse_task,model_parser
        config=json.loads((ROOT/'configs/nexarm.local.json').read_text(encoding='utf-8'))
        plan=parse_task(task,model_parser(config['model_url']))
        identifier=secrets.token_hex(16)
        with self.lock:
            if len(self.previews)>=64:
                self.previews.pop(next(iter(self.previews)))
            self.previews[identifier]=(task.strip(),plan,time.monotonic())
        return {'id':identifier,'plan':plan}

    def start(self,task,preview_id=None):
        if not isinstance(task,str) or not task.strip():raise ValueError('请输入要执行的任务')
        task=task.strip()
        if len(task)>800:raise ValueError('任务请控制在 800 字以内')
        with self.lock:
            plan=None
            if preview_id is not None:
                saved=self.previews.get(preview_id) if isinstance(preview_id,str) else None
                if not saved or task!=saved[0] or time.monotonic()-saved[2]>600:
                    raise ValueError('预览已过期或指令变化，请重新解析')
                plan=saved[1]
            if self.manual and self.manual.status.get('active'):
                raise ValueError('机械臂控制台正在执行操作')
            if self.calibration_action:
                raise ValueError('标定工作台正在使用机械臂')
            active=self.process is not None and self.process.poll() is None
            blocker=self.start_blocker({} if active else self.robot(),active)
            if blocker:raise ValueError(blocker)
            identifier=str(time.time_ns());folder=DATA/identifier;folder.mkdir(parents=True)
            started=time.monotonic()
            self.job={'id':identifier,'state':'running','task':task,'started_at':time.time(),'recording':True,'mode':'real',
                      'video':{'state':'recording'}}
            save_job(folder,self.job)
            env=os.environ.copy();env.update(NEXARM_REAL_RUN_DIR=str(folder),NEXARM_MOTION_RECEIPTS='fastrua',
                                             NEXARM_REAL_STARTED_AT=str(self.job['started_at']),
                                             PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1')
            env.pop('NEXARM_TASK_PLAN',None)
            if plan:
                env['NEXARM_TASK_PLAN']=json.dumps(plan,ensure_ascii=False)
            command=[str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'scripts/run_real_pick_place.py'),str(ROOT/'configs/nexarm.local.json'),'--automatic',f'--task={task}']
            output=(folder/'console.log').open('w')
            self.process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            process=self.process;job=self.job
            self.writing.add(identifier)
            recorder=self.recorder=start_video(folder,env,started)
            if not recorder:job['video']={'state':'error'}
            def finish():
                code=process.wait();output.close()
                if recorder:
                    recorder.stdin.close()
                with self.lock:
                    if job['state']=='running':job['state']='completed' if code==0 else 'failed'
                    job.update(returncode=code,finished_at=time.time())
                    if recorder:job['video']={'state':'finalizing'}
                    save_job(folder,job)
                    if not recorder:self.writing.discard(identifier)
                if recorder:
                    rc=recorder.wait()
                    views=[key for key in VIDEO_VIEWS if (folder/'video'/f'{key}.mp4').is_file()]
                    with self.lock:
                        job['video']={'state':('ready' if rc==0 else 'partial') if views else 'error','views':views}
                        save_job(folder,job)
                        self.writing.discard(identifier)
            threading.Thread(target=finish,daemon=True).start()
            return dict(job)

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.job['state']='stopped';os.killpg(self.process.pid,signal.SIGINT)
            return dict(self.job or {'state':'idle'})


def media_path(value):
    folder=record_folder(value.split('/',1)[0])
    path=(DATA/value).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():raise ValueError('File not found')
    if path.suffix not in ('.jpg','.png','.json','.jsonl','.log'):raise ValueError('Unsupported media')
    return path
