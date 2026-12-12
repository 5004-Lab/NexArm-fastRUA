"""Versioned task-language and LIBERO decision datasets. No robot RPC."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import runpy
import time
from zipfile import ZipFile, ZIP_DEFLATED

from . import ROOT, UPSTREAM
from .task_catalog import TASKS
from .task_plans import PROMPT, checked_plan, normalized

LAB=ROOT/'.runs'/'learning'
SETS=LAB/'datasets'
JOBS=LAB/'training'
SIM=ROOT/'.runs'/'simulation'


def line(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def write(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(line(obj),encoding='utf-8')
    for attempt in range(5):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==4:
                raise
            time.sleep(.01*(attempt+1))


def read(path):
    for attempt in range(3):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (FileNotFoundError,PermissionError):
            if attempt==2:
                raise
            time.sleep(.005)


def seeds(selected):
    for item in TASKS:
        if item['id'] in selected:
            for task in item['examples']:
                yield dict(task=task,chosen=item['plan'],rejected=item['negative'],
                           origin='template/'+item['id'],family=item['family'])


def language_samples(rows,stats,report):
    by_text={}
    for i,row in enumerate(rows,1):
        task=row['task'].strip()
        key=normalized(task)
        chosen=checked_plan(row['chosen'])
        rejected=checked_plan(row['rejected']) if row.get('rejected') else None
        if chosen['kind']=='park' or (rejected and rejected['kind']=='park'):
            raise ValueError('复位指令由控制台处理，不作为模型训练标签')
        if rejected==chosen:
            raise ValueError(f'第 {i} 条偏好样本的两个答案相同')
        if key in by_text:
            if by_text[key]!=(chosen,rejected):
                raise ValueError(f'相同指令存在冲突标注，请复核第 {i} 条')
            stats['duplicates']+=1
            continue
        by_text[key]=(chosen,rejected)
        # Equivalent plans (including paraphrases) may never span both splits.
        group=sha256(line(chosen).encode()).hexdigest()
        messages=[{'role':'system','content':PROMPT},{'role':'user','content':task},
                  {'role':'assistant','content':line(chosen)}]
        yield group,dict(id=f'plan-{i}',messages=messages,images=[],tools=None,rejected=line(rejected) if rejected else None,
                         meta={'source':row['origin'],'family':row.get('family','人工标注'),'group':group})
        stats['preferences']+=int(bool(rejected))
        report('审核与去重',i,len(rows),stats)


def simulation_samples(folder,suite,stats,report):
    exporter=runpy.run_path(str(UPSTREAM/'sft/scripts/export_episodes_to_sft.py'))
    store=exporter['ImageStore'](folder)
    files=sorted(SIM.glob('*/job.json'))
    seen=set()
    for i,path in enumerate(files,1):
        report('筛选仿真轨迹',i,len(files),stats)
        try:
            job=read(path)
            if job.get('mode')!='agent' or (suite and not job.get('task','').startswith(suite+'_t')):
                continue
            stats['episodes']+=1
            result=next(path.parent.glob('episode/**/result.json'),None)
            if job.get('state')!='completed' or not result:
                stats['incomplete']+=1
                continue
            raw=read(result)
            verdict=raw.get('verdict') or {}
            if (verdict.get('success',raw.get('success')) is not True
                    or raw.get('success',True) is not True or raw.get('infrastructure_valid') is False
                    or raw.get('end') in ('gateway_error','exception','error','interrupted')):
                stats['not_successful']+=1
                continue
            key=(job['task'],job['seed'])
            if key in seen:
                stats['duplicates']+=1
                continue
            # Reject path escapes before the upstream exporter reads pictures.
            transcript=read(result.parent/'transcript.json')
            for message in transcript:
                if isinstance(message.get('content'),list):
                    for part in message['content']:
                        if part.get('type') in ('picture','image'):
                            image=(result.parent/part['file' if part['type']=='picture' else 'image']).resolve()
                            if not image.is_relative_to(result.parent.resolve()) or image.suffix.lower() not in {'.jpg','.png','.jpeg','.webp'}:
                                raise ValueError('invalid episode image path')
            # Older harnesses only wrote verdict.success. Both variants are checked above.
            _,rows=exporter['export_episode'](result.parent,i,store,include_failed='success' not in raw,
                keep_action_errors=False,images_max=4,images_low=2,stats=stats)
            if rows:
                seen.add(key)
                for row in rows:
                    row['meta'].update(run=job['id'],group=job['task'],episode_success=True)
                    yield job['task'],row
        except (ValueError,TypeError,OSError,KeyError,IndexError,AttributeError):
            stats['invalid']+=1
    stats['images']=len(store.seen)


def build(folder,options):
    source=options['source']
    stats=Counter()
    meta=dict(id=folder.name,source=source,state='building',started=time.time(),
              name=options['name'],validation=options['validation'],suite=options.get('suite',''),
              format={'simulation':'actions','welding':'welding'}.get(source,'planner'),seed=42)
    last=0
    def report(phase,index,total,counts):
        nonlocal last
        meta.update(phase=phase,current=index,total=total,stats=dict(counts))
        if index==total or time.monotonic()-last>.25:
            last=time.monotonic()
            write(folder/'manifest.json',meta)
    try:
        report('读取来源',0,0,stats)
        if source=='simulation':
            samples=simulation_samples(folder,options.get('suite'),stats,report)
        elif source=='welding':
            from .weld_skill import skill_samples
            samples=skill_samples(options,stats,report,folder)
        else:
            rows=list(seeds(options['tasks'])) if source=='templates' else options['rows']
            stats['input']=len(rows)
            samples=language_samples(rows,stats,report)
        groups=defaultdict(list)
        for group,sample in samples:
            groups[group].append(sample)
        if not groups:
            raise ValueError('无可用样本。请检查筛选范围、人工标注或 LIBERO 成功轨迹。')
        names=sorted(groups)
        random.Random(meta['seed']).shuffle(names)
        n=min(len(names)-1,max(1,round(len(names)*meta['validation']/100))) if meta['validation'] else 0
        stats['groups']=len(names)
        stats['val_groups']=n
        stats['train_pairs']=0
        report('按任务分组切分',len(names),len(names),stats)
        examples=[]
        hashes={}
        for part,subset in [('train',names[n:]),('val',names[:n])]:
            path=folder/(part+'.jsonl')
            digest=sha256()
            stats[part]=0
            with path.open('wb') as out:
                for group in subset:
                    for row in groups[group]:
                        data=(line(row)+'\n').encode()
                        out.write(data)
                        digest.update(data)
                        stats[part]+=1
                        if row.get('rejected'):
                            stats[part+'_pairs']+=1
                        if sum(e['split']==part for e in examples)<3:
                            examples.append({'split':part,'id':row['id'],'source':row['meta'],
                                'prompt':str(row['messages'][1].get('content',''))[:450],
                                'answer':line(row['messages'][-1])[:600]})
            hashes[part]=digest.hexdigest()
        meta.update(stats=dict(stats),hashes=hashes,preview=examples,finished=time.time(),
                    phase='数据集已生成',current=1,total=1,state='ready')
        with ZipFile(folder/'dataset.zip','w',compression=ZIP_DEFLATED) as archive:
            for f in [folder/'train.jsonl',folder/'val.jsonl',*sorted((folder/'images').glob('*'))]:
                archive.write(f,f.relative_to(folder))
            archive.writestr('manifest.json',line(meta))
    except Exception as error:
        meta.update(state='failed',phase='构建中断',error=str(error)[:550],finished=time.time(),stats=dict(stats))
    write(folder/'manifest.json',meta)
