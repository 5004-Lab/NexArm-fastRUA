"""WELD-001. Offline study on camera projections. All coordinates are non-actuating."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np

from .lab_data import line,read,write
from .weld_archive import WORK,RAW
from .weld_corpus import digest
from .weld_skill import canonical

PILOT=WORK/'04_dataset/WLD-PILOT-v001'
TRAIN=WORK/'05_training/WLD-PILOT-LoRA-r08-v001'
TRACKS=WORK/'02_tracks'
NOTES=WORK/'03_knowledge'
EVAL=WORK/'06_evaluation'
ACTION=WORK/'04_dataset/WLD-ACTION-v001'
STUDY=EVAL/'WLD-EVAL-v001.json'
PIN='652562b661f726fa02150ff681ce79fe9fd035ce'
JOINT={'diagonal':'板面对角焊','vertical':'内角立焊','ring':'管板环焊'}
METHODS=['匀速外推','轨迹检索','轨迹检索 + Aug']
PREFIX=60
TOOL=[{'type':'function','function':{'name':'python','description':'Run an offline weld projection in the simulation harness.',
        'parameters':{'type':'object','properties':{'code':{'type':'string'}},'required':['code']}}}]


def projection(c):
    # The source is an already segmented clip. Re-fit only the coordinate frame
    # using the prefix. This cancels the full-clip similarity transform.
    xy=np.asarray(c['raw'])
    a,b=xy[PREFIX]-xy[0]
    if a*a+b*b<1e-8:
        raise ValueError('历史段起终点重合')
    return (xy-xy[0])@np.array([[a,-b],[b,a]])/(a*a+b*b)


def augment(path):
    # Transformation uses only train clips. View rotation, shift and scale
    # disappear in the local frame. Tempo and transverse perturbation remain.
    yield path
    t=np.linspace(0,1,len(path))
    rng=np.random.default_rng(20261212)
    for power in [.82,.91,1.09,1.18]:
        q=np.column_stack([np.interp(t**power,t,v) for v in path.T])
        q[:,1]*=rng.uniform(.85,1.15)
        q+=rng.normal(0,.002,q.shape)*np.sin(np.pi*t[:,None])
        yield projection({'raw':q})


def distance(a,b):
    """Equal-time ADE/FDE, a speed error, and length-normalized dynamic time warping."""
    delta=np.linalg.norm(a[1:]-b[1:],axis=1)
    va=np.linalg.norm(np.diff(a,axis=0),axis=1)
    vb=np.linalg.norm(np.diff(b,axis=0),axis=1)
    pair=np.linalg.norm(a[1:,None]-b[None,1:],axis=-1)
    cost=np.full((len(a),len(a)),np.inf);cost[0,0]=0
    for i in range(1,len(a)):
        for j in range(1,len(a)):
            cost[i,j]=pair[i-1,j-1]+min(cost[i-1,j],cost[i,j-1],cost[i-1,j-1])
    return [float(delta.mean()),float(delta[-1]),float(cost[-1,-1]/len(delta)),float(np.mean(np.abs(va-vb)))]


def trajectories(clips):
    bank=[(r['id'],i,a) for r in clips if r['split']=='train' for i,a in enumerate(augment(projection(r)))]
    results=[]
    for row in clips:
        if row['split']!='val':
            continue
        obs=projection(row)
        past=obs[:PREFIX+1]
        pred=[('linear',past[-1]+np.arange(41)[:,None]*(past[-1]-past[0])/PREFIX)]
        for use_aug in [False,True]:
            label,k,ref=min((c for c in bank if use_aug or c[1]==0),
                           key=lambda v:np.square(v[2][:PREFIX+1]-past).mean())
            pred.append((label+' / '+str(k),ref[PREFIX:]))
        results.append(dict(id=row['id'],group=row['group'],truth=obs.round(6).tolist(),
            estimates=[dict(name=name,prototype=label,tail=a.round(6).tolist(),
                       errors=distance(obs[PREFIX:],a)) for name,(label,a) in zip(METHODS,pred)]))
    return results


def aggregate(rows):
    # Equal weight per original video group, not per clip, frame or augmentation.
    groups=sorted({r['group'] for r in rows})
    g=np.array([np.mean([[m['errors'] for m in r['estimates']] for r in rows
                         if r['group']==s],axis=0) for s in groups])
    return dict(groups=groups,group_scores=g.tolist(),mean=g.mean(0).tolist(),
                minimum=g.min(0).tolist(),maximum=g.max(0).tolist())


def knowledge(c):
    rows=[]
    for ix,phase in enumerate(c['phases']):
        v=phase['relative_speed']
        phrase='低于片段平均速度' if v<.9 else '高于片段平均速度' if v>1.1 else '接近片段平均速度'
        rows.append(dict(phase=phase['stage'],start=phase['phase_pct'][0],end=phase['phase_pct'][1],
            relative_speed=v,span=phase['transverse_span_pct'],evidence=phrase,
            interpretation=None,review='待焊工审核',origin='自动统计 · 片段边界不代表真实引弧或收弧'))
    return rows


def build_actions(data,clips):
    """Use the terminal simulation record for selection only. Never leak it into input."""
    dest=ACTION
    (dest/'images').mkdir(parents=True,exist_ok=True)
    from .weld_mix_service import MixedLab
    from .weld_skill import Skills
    mixed=MixedLab(base=WORK/'05_training'/'WLD-MIXED-ARS-v001')
    rows={'train':[],'val':[]};ledger=[]
    by_id={c['id']:c for c in clips}
    for result in data['results']:
        clip=by_id[result['clip']]
        joint=result['joint']
        knots=np.asarray(clip['path'])[::5].round(4).tolist()
        # Re-run the exact quantized argument on a fresh simulator.
        view=Skills.transfer({'knots':knots},joint,data['mix'],mixed)
        track=view['tracks'][-1]
        uid=clip['asset']+'-'+joint
        # Require all 32 paired simulations to pass for the trajectory teacher.
        passed=bool(track['success']==data['pairs'] and not track['stop'] and len(track['tcp'])==72)
        split='train' if clip['split']=='train' and joint=='diagonal' else 'val'
        # Hold out entire video sources. Never place a training clip in validation.
        if clip['split']=='train' and joint!='diagonal':
            split='geometry_only'
        ledger.append(dict(id=uid,clip=clip['id'],passed=passed,split=split,joint=joint,success=track['success'],
                           rmse=track['rmse'],steps=len(track['tcp'])))
        if not passed or split=='geometry_only':
            continue
        picture='images/'+clip['asset']+'.jpg'
        shutil.copyfile(PILOT/clip['sample'],dest/picture)
        # The interface consumes phase knots, never real torch poses or machine settings.
        k=knowledge(clip)
        text='沿%s的局部坐标执行二维节奏示范，使用仿真中的工件坐标系。'%JOINT[joint]
        cmd='print(robot.follow_projection('+repr(joint)+', '+line(knots)+'))'
        target='分段跟踪。'+'，'.join(r['phase']+'速度为均值的'+str(r['relative_speed'])+'倍' for r in k)+'。'
        messages=[dict(role='system',content='仅限离线焊缝仿真。使用 Python 调用 robot.follow_projection(joint, knots)，输入局部归一化二维轨迹。'),
                  dict(role='user',content=[dict(type='image',image=picture),dict(type='text',text=text)]),
                  dict(role='assistant',content=target,tool_calls=[dict(type='function',id='call_0',
                       function=dict(name='python',arguments=dict(code=cmd)))])]
        rows[split].append(dict(id=uid,images=[picture],messages=messages,tools=TOOL,
                                meta=dict(group=clip['group'],clip=clip['id'],teacher='offline-sim-reference',
                                knowledge='phase-observations-only',approximation='normalized knots',simulation_only=True)))
    if set(r['meta']['group'] for r in rows['train']) & set(r['meta']['group'] for r in rows['val']):
        raise ValueError('视频来源泄漏')
    for name,batch in rows.items():
        (dest/(name+'.jsonl')).write_bytes(''.join(line(r)+'\n' for r in batch).encode())
    summary=dict(protocol=PIN,method='simulation-derived candidates',counts={k:len(v) for k,v in rows.items()},
                 ledger=ledger,teacher='仿真参考 · 21 点参数复算，32/32 通过后纳入',vqa=0,
                 hashes={s:digest(dest/(s+'.jsonl')) for s in rows})
    write(dest/'manifest.json',summary)
    return summary


def build():
    for dest in [TRACKS,NOTES,EVAL,WORK/'07_figures',WORK/'08_logs']:
        dest.mkdir(parents=True,exist_ok=True)
    src=read(RAW/'index.json')
    ids={r['id']:r for r in src}
    corpus=read(PILOT/'corpus.json')
    tracks=[]
    for j,c in enumerate(corpus['clips'],1):
        item=ids[c['source']]
        if c['sha256']!=item['sha256'] or item['state']!='verified':
            raise ValueError('素材尚未核验 '+c['source'])
        code=f'WLD-TRK-{j:04d}'
        c.update(asset=code,video=item['asset'],knowledge=knowledge(c),fixed=item.get('static',False))
        # Track pixel coordinates use a resized analysis frame (max dimension 800).
        with (TRACKS/(code+'.csv')).open('w',encoding='utf-8',newline='') as out:
            table=csv.writer(out)
            table.writerow(['time_s','stabilized_x_px','stabilized_y_px','observed_x_px','observed_y_px'])
            table.writerows(c['points'])
        write(TRACKS/(code+'.json'),c)
        write(NOTES/(code+'-observations.json'),c['knowledge'])
        tracks.append(c)
    transfer=read(PILOT/'transfer.json')
    actions=build_actions(transfer,tracks)
    predicted=trajectories(tracks)
    train=read(TRAIN/'status.json')
    metrics=[json.loads(s) for s in (TRAIN/'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    tests=[r for r in metrics if 'predictions' in r]
    bygroup=[]
    for group in train['validation_groups']:
        samples=[[v for v in r['predictions'] if v['group']==group] for r in tests]
        bygroup.append(dict(group=group,n=len(samples[0]),correct=[sum(v['correct'] for v in b) for b in samples]))
    pilot=dict(run=train,groups=bygroup,accuracy=[m['accuracy'] for m in tests],
               nll=[m['val_loss'] for m in tests],constant=tests[0]['persistence'],
               loss=[m['loss'] for m in metrics if 'loss' in m])
    output=dict(id='WELD-001',stats=corpus['stats'],rejects=corpus['rejects'],events=corpus['events'],
                clips=[{k:v for k,v in c.items() if k not in ('weights','points')} for c in tracks],
                transfer=transfer,pilot=pilot,trajectories=predicted,methods=METHODS,
                scores=aggregate(predicted),actions=actions)
    write(STUDY,output)
    with (EVAL/'WLD-EVAL-v001.csv').open('w',encoding='utf-8-sig',newline='') as f:
        table=csv.writer(f)
        table.writerow(['clip','group','method','prototype','ADE','FDE','DTW_per_step','step_MAE'])
        for r in predicted:
            for m in r['estimates']:
                table.writerow([r['id'],r['group'],m['name'],m['prototype'],*m['errors']])
    print('Action candidates',actions['counts'],'held-out segments',len(predicted),flush=True)
    print('ADE/FDE/DTW/MAE',np.round(output['scores']['mean'],4))
    return output


if __name__=='__main__':
    build()
