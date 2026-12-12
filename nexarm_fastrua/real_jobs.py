"""Real Fast-RUA processes and their actual persisted workbench records."""
from __future__ import annotations
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import secrets
import subprocess
import threading
import time

from . import ROOT

DATA=ROOT/'.runs/real'
VIDEO_VIEWS=('all','external','depth','wrist','agent')


def video_path(identifier,view):
    if not identifier.isascii() or not identifier.isdigit() or view not in VIDEO_VIEWS:
        raise ValueError('无效的录像请求')
    path=(DATA/identifier/'video'/f'{view}.mp4').resolve()
    if not path.is_relative_to(DATA.resolve()) or not path.is_file():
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
    temporary.write_text(json.dumps(job,ensure_ascii=False,indent=2))
    temporary.replace(folder/'job.json')


class RealJobs:
    def __init__(self, geometry=None):
        self.geometry=geometry
        self.previews={}
        self.lock=threading.Lock();self.process=None;self.job=None
        self.recorder=None
        self.calibration_action=None
        self.manual=None
        saved=sorted((p for p in DATA.glob('*/job.json') if p.parent.name.isdigit()),key=lambda p:int(p.parent.name))
        if saved:
            self.job=json.loads(saved[-1].read_text())
            if self.job['state']=='running':self.job['state']='interrupted'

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

    def list(self):
        jobs=[]
        for file in DATA.glob('*/job.json'):
            try:jobs.append(json.loads(file.read_text()))
            except (ValueError,OSError):continue
        return sorted(jobs,key=lambda j:j.get('started_at',0),reverse=True)

    def status(self,identifier=None):
        with self.lock:
            result=dict(self.job or {'state':'idle'})
            job_active=self.process is not None and self.process.poll() is None
        if identifier:
            if not identifier.isdigit():raise ValueError('Invalid run identifier')
            path=DATA/identifier/'job.json'
            if not path.is_file():raise ValueError('Run not found')
            result=json.loads(path.read_text())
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
            folder=DATA/result['id'];events=[]
            if result.get('video',{}).get('state')=='recording':
                if not self.recorder or self.recorder.poll() is not None:
                    result['video']={'state':'error'}
            if (folder/'events.jsonl').is_file():
                for line in (folder/'events.jsonl').read_text(errors='replace').splitlines():
                    try:events.append(json.loads(line))
                    except ValueError:pass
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
                if recorder:
                    rc=recorder.wait()
                    views=[key for key in VIDEO_VIEWS if (folder/'video'/f'{key}.mp4').is_file()]
                    with self.lock:
                        job['video']={'state':('ready' if rc==0 else 'partial') if views else 'error','views':views}
                        save_job(folder,job)
            threading.Thread(target=finish,daemon=True).start()
            return dict(job)

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.job['state']='stopped';os.killpg(self.process.pid,signal.SIGINT)
            return dict(self.job or {'state':'idle'})


def media_path(value):
    path=(DATA/value).resolve()
    if not path.is_relative_to(DATA.resolve()) or not path.is_file():raise ValueError('File not found')
    if path.suffix not in ('.jpg','.png','.json','.jsonl','.log'):raise ValueError('Unsupported media')
    return path
