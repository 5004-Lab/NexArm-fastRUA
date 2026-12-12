"""Local LIBERO job API for the console's simulation page."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import ROOT, enable_upstream
from .model_runtime import request_start
from .rl_rollouts import RolloutRuns
from .lab_service import TrainingLab, register_lab
from .weld_service import WeldLab, register_welding

enable_upstream()
HARNESS = ROOT / 'upstream/Fast-RUA/harness'
DATA = ROOT / '.runs/simulation'
SIM_PY = Path(os.environ.get('LIBERO_PYTHON', '/mnt/disk_2T/wangji/envs/nexarm-fastrua-libero/bin/python'))
SIM_ENV = Path(os.environ.get('LIBERO_ENV', str(ROOT / '.sim/libero/env.sh')))
app = FastAPI(title='Fast-RUA LIBERO simulation')
lock = threading.RLock()
job = None
process = None
saved=sorted(DATA.glob('*/job.json'),key=lambda p:p.stat().st_mtime)
if saved:
    job=json.loads(saved[-1].read_text())
    if job['state']=='running':
        job['state']='completed' if list(saved[-1].parent.rglob('result.json')) else 'interrupted'


class Start(BaseModel):
    task: str = 'libero_spatial_t0'
    seed: int = Field(default=0, ge=0, le=9999)
    turns: int = Field(default=20, ge=1, le=40)
    mode: str = 'preview'


def tasks():
    return [f'{suite}_t{i}' for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10') for i in range(10)]


def refresh():
    if job and process and process.poll() is not None and job['state'] == 'running':
        job['returncode'] = process.returncode
        job['state'] = 'completed' if process.returncode == 0 else 'failed'
        job['finished_at'] = time.time()
        (DATA/job['id']/'job.json').write_text(json.dumps(job,indent=2))


def records(path):
    if not path.is_file():return []
    result=[]
    for line in path.read_text(errors='replace').splitlines():
        try:result.append(json.loads(line))
        except ValueError:pass
    return result


@app.get('/health')
def health():
    return {'ok': True, 'simulator_installed': SIM_PY.is_file() and SIM_ENV.is_file(), 'hardware_motion': False}


@app.get('/api/sim/tasks')
def task_list():
    return {'tasks': tasks(), 'robot': 'Franka Panda', 'simulator': 'LIBERO / MuJoCo', 'training': False}


@app.post('/api/sim/model/start')
def start_model():
    try:
        with lock:
            if lab.training():
                raise HTTPException(409,'训练进行中，无法启动推理服务')
            request_start()
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        raise HTTPException(503, str(error)) from error
    return {'requested': True}


@app.get('/api/sim/status')
def status():
    with lock:
        refresh()
        result = dict(job) if job else {'state': 'idle'}
    result.update(simulator_installed=SIM_PY.is_file() and SIM_ENV.is_file(), hardware_motion=False)
    if result.get('id'):
        directory = DATA / result['id']
        log = directory / 'console.log'
        result['log'] = log.read_text(errors='replace')[-18000:] if log.exists() else ''
        files = list(directory.glob('episode/**/pictures/*.jpg'))+list(directory.glob('*.jpg'))
        files = sorted(files, key=lambda p: p.stat().st_mtime)
        result['images'] = [{'path': str(p.relative_to(DATA)), 'stamp': p.stat().st_mtime} for p in files]
        result_path=None
        for name in ('preview.json', 'result.json'):
            candidates = list(directory.rglob(name))
            if candidates:
                result_path=candidates[0]
                result['result'] = json.loads(candidates[0].read_text())
        if 'result' in result:
            result['success'] = result['result'].get('success')
            result['failure_details']=result['result'].get('errors',[])
            if not result.get('finished_at') and result['state']!='running':result['finished_at']=result_path.stat().st_mtime
        cells = list(directory.rglob('cells.jsonl'))
        result['activity'] = []
        if cells:
            for line in cells[0].read_text().splitlines():
                try:
                    cell = json.loads(line)
                except ValueError:
                    continue
                result['activity'].append({k: cell.get(k) for k in ('cell', 'turn', 'code', 'output', 'error', 't','step_before','step_after','seconds')})
        event_files=list(directory.rglob('events.jsonl'))
        events=records(event_files[0]) if event_files else []
        kinds={'sim_open','start','reply','cell_start','tool_start','tool_end','tool_call_timing','finish','error'}
        result['events']=[e for e in events if e.get('kind') in kinds]
        result['turn']=max([e.get('turn',0) for e in events]+[0])
        result['model_startup']=records(directory/'model-startup.jsonl')
        live=directory/'live'
        if (live/'state.json').is_file():
            result['live']=json.loads((live/'state.json').read_text())
            result['video_ready']=(live/'video-ready').is_file()
            result['frame_records']=records(live/'frames.jsonl')
        result['phase']='initializing'
        if result['model_startup']:
            startup=result['model_startup'][-1]
            if startup['kind']=='model_loading':result['phase']='model_loading'
            if startup['kind']=='model_start_error':result['failure_details']=[startup['text']]
        for event in result['events']:
            kind=event['kind']
            if kind in ('start','tool_call_timing'):result['phase']='thinking'
            elif kind=='reply':result['phase']='decision'
            elif kind=='cell_start':result['phase']='tools'
            elif kind=='tool_start':
                name=event['name']
                result['phase']='perception' if name in ('find','measure','to_world','look','image','camera') else 'planning' if event.get('dry_run') else 'motion' if name in ('goto','gripper','home','wait') else 'tools'
        if result['mode']=='preview':result['phase']='initializing' if result['state']=='running' else 'preview'
        if result['state']!='running':result['phase']='success' if result.get('success') is True else result['state']
    return result


@app.post('/api/sim/start')
def start(request: Start):
    return start_job(request)


def start_job(request, batch_id=None):
    global job, process
    if request.task not in tasks() or request.mode not in ('preview', 'agent'):
        raise HTTPException(400, '请选择有效的 LIBERO 任务与运行模式')
    if not SIM_PY.is_file() or not SIM_ENV.is_file():
        raise HTTPException(409, 'LIBERO 环境正在安装，完成后即可运行')
    with lock:
        if lab.training():
            raise HTTPException(409,'当前 GPU 正在训练，请等待训练完成')
        if not batch_id and rollouts.active():
            raise HTTPException(409, '强化学习工作台正在采样')
        refresh()
        if process and process.poll() is None:
            raise HTTPException(409, '已有仿真正在运行，请先停止或等待完成')
        identifier = str(time.time_ns())
        directory = DATA / identifier
        directory.mkdir(parents=True)
        env = os.environ.copy()
        env.update(PYTHONPATH=str(HARNESS / 'src'), OPENAI_API_KEY='local-simulation', PYTHONUNBUFFERED='1')
        env['NEXARM_SIM_STREAM_DIR']=str(directory/'live')
        if request.mode == 'preview':
            # Plain export lines are generated by the official setup script.
            from rua_harness.benches.session import read_env_file
            env.update(read_env_file(str(SIM_ENV)))
            command = [str(SIM_PY), str(ROOT / 'scripts/sim_preview.py'), '--task', request.task,
                       '--seed', str(request.seed), '--output', str(directory)]
        else:
            env['NEXARM_SIM_MODEL_STARTUP']=str(directory/'model-startup.jsonl')
            command = [sys.executable, str(ROOT/'scripts/run_sim_episode.py'), '--bench', 'libero',
                       '--task', request.task, '--seed', str(request.seed), '--python', str(SIM_PY),
                       '--env-file', str(SIM_ENV), '--egl', '0', '--out', str(directory / 'episode'),
                       '--set', 'api=openai', '--set', 'api_base=http://127.0.0.1:18880/v1',
                       '--set', 'model=Fast-RUA-4B-SFT', '--set', 'sam3_url=http://127.0.0.1:18880',
                       '--set', 'responses=false', '--set', 'stream=false', '--set', 'reasoning_effort=',
                       '--set', 'images_max=4', '--set', 'images_low=3', '--set', 'depth=true',
                       '--set', 'max_tokens=512',
                       '--set', f'max_turns={request.turns}', '--set', 'budget_s=600']
        with (directory / 'console.log').open('w') as output:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        job = {'id': identifier, 'state': 'running', 'task': request.task, 'seed': request.seed,
               'mode': request.mode, 'started_at': time.time(), 'turn_limit': request.turns}
        if batch_id:
            job['rollout_batch'] = batch_id
        (directory / 'job.json').write_text(json.dumps(job, indent=2))
        return dict(job)


@app.post('/api/sim/stop')
def stop():
    return stop_job()


def stop_job(batch_id=None):
    with lock:
        if job and process and process.poll() is None and job.get('rollout_batch') != batch_id:
            raise HTTPException(409, '请在提交该任务的工作台停止任务')
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            job['state'] = 'stopped'
            job['finished_at'] = time.time()
            (DATA/job['id']/'job.json').write_text(json.dumps(job,indent=2))
    return {'stopped': True, 'hardware_motion': False}


def start_rollout(request, batch_id, index):
    trial = start_job(Start(task=request.task, seed=request.seed + index, turns=request.turns, mode='agent'), batch_id)
    return {key: trial[key] for key in ('id', 'seed', 'started_at', 'state')}


def read_rollout(identifier):
    refresh()
    directory = DATA / identifier
    saved_job = json.loads((directory / 'job.json').read_text())
    if saved_job['state'] == 'running':
        return None
    episode = next(directory.glob('episode/**/result.json'), None)
    result = json.loads(episode.read_text()) if episode else {}
    end = result.get('end') or saved_job['state']
    verdict = result.get('verdict') or {}
    valid = (saved_job['state'] == 'completed' and 'success' in verdict and
             end not in ('gateway_error', 'exception', 'error', 'interrupted'))
    video = directory / 'live/process.mp4'
    transcript = episode.with_name('transcript.json') if episode else None
    return {'state': saved_job['state'], 'reward': int(bool(verdict['success'])) if valid else None,
            'reason': end, 'turns': result.get('turns'), 'steps': result.get('step'),
            'seconds': result.get('seconds') or round(saved_job['finished_at'] - saved_job['started_at'], 1),
            'video': str(video.relative_to(DATA)) if video.is_file() else None,
            'transcript': str(transcript.relative_to(DATA)) if transcript and transcript.is_file() else None}


@app.get('/api/sim/media')
def media(path: str):
    target = (DATA / path).resolve()
    if (not target.is_relative_to(DATA.resolve()) or not target.is_file() or
            (target.suffix not in ('.jpg', '.png', '.mp4') and target.name != 'transcript.json')):
        raise HTTPException(404)
    return FileResponse(target, headers={'Cache-Control': 'no-cache'})


@app.get('/api/sim/live')
def live(id: str,view: str='agentview'):
    if not id.isdecimal() or view not in ('agentview','wrist'):raise HTTPException(404)
    path=DATA/id/'live'/f'{view}.jpg'
    if not path.is_file():raise HTTPException(404)
    def frames():
        while path.is_file():
            data=path.read_bytes()
            yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n'
            if not job or job['id']!=id or not process or process.poll() is not None:break
            time.sleep(.1)
    return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame',headers={'Cache-Control':'no-store'})


rollouts = RolloutRuns(ROOT / '.runs/rl-rollouts', lock, tasks, start_rollout, read_rollout, stop_job)
app.include_router(rollouts.router)
lab=TrainingLab(lock,lambda:rollouts.active() or (process is not None and process.poll() is None))
register_lab(app,lab)
register_welding(app,WeldLab())
