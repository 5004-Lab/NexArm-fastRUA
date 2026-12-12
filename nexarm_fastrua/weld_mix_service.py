"""Background experiments, frozen-policy evaluation and on-demand deterministic replays."""
from __future__ import annotations

import csv
import json
from zipfile import ZipFile, ZIP_DEFLATED

from .lab_data import read, write
from .weld_service import BASE, DEFAULT, WeldLab


def table(folder,name,rows):
    with (folder/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_case(seed,kind,level,weights,stop=lambda:None):
    from .weld_mixed import Fixture,JOINTS,measure,TEST_COUNT
    f=Fixture(dict(DEFAULT,seed=seed,joint=kind,noise=level,smoothness=.5))
    stats,trace=measure(f,weights,'test',7300+list(JOINTS).index(kind),TEST_COUNT,stop=stop)
    return f,stats,trace


def summarize(rows):
    import numpy as np
    from .weld_mixed import METHODS
    records=[]
    for kind in dict.fromkeys(r['joint'] for r in rows):
        for level in dict.fromkeys(r['noise'] for r in rows):
            for method in METHODS:
                data=[r for r in rows if r['joint']==kind and r['noise']==level and r['method']==method]
                info=dict(joint=kind,noise=level,method=method,split=data[0]['split'],count=len(data),
                          qualified=sum(r['passed'] for r in data),contacts=sum(r['contact'] for r in data))
                for k in ('rmse','entry','entry_jitter','jitter','smooth','angle95','p95','coverage','reward'):
                    info[k]=round(float(np.mean([r[k] for r in data])),7)
                records.append(info)
    return records


class MixedLab(WeldLab):
    def __init__(self,base=None):
        super().__init__(base or BASE.parent/'weld_mixed')

    def start(self,options):
        from .weld_mixed import TRAIN,JOINTS,NOISE,RECIPE,TEST_COUNT
        if not isinstance(options,dict) or set(options)-{'train','epochs','seed','repeat'}:
            raise ValueError('混合仿真配置无效')
        joints=options.get('train',list(TRAIN))
        if (not isinstance(joints,list) or not 2<=len(joints)<len(JOINTS)
            or not all(isinstance(j,str) and j in JOINTS for j in joints) or len(set(joints))!=len(joints)):
            raise ValueError('选择 2–6 种不同的训练接头，其余留作泛化评估')
        seed=options.get('seed',2601)
        count=options.get('repeat',5)
        epochs=options.get('epochs',8)
        if any(type(v)!=int or not a<=v<=b for v,a,b in
               [(seed,0,9999900),(count,1,8),(epochs,1,30)]):
            raise ValueError('种子、重复次数或轮次超出实验范围')
        cfg=dict(train=joints,held=[j for j in JOINTS if j not in joints],seed=seed,
                 seeds=list(range(seed,seed+count)),epochs=epochs,noise=NOISE,episodes=TEST_COUNT,
                 protocol=RECIPE,nominal=dict(DEFAULT,smoothness=.5,seed=seed,joint=joints[0]))
        return self.launch(cfg,'mix')

    def execute(self,folder,record,update,stop):
        from .weld_mixed import (train,Fixture,JOINTS,METHODS,TEST_COUNT,ENTRY,DIRECTIONS,BATCH)
        cfg=record['config']
        seeds=cfg['seeds']
        epochs=cfg['epochs']
        joints=cfg['train']
        learned={}
        logs=[]
        schedule=[]
        metrics=[]
        curves=[]
        for i,seed in enumerate(seeds):
            def progress(history,order):
                epoch=len(history)-1
                done=(i+epoch/epochs)/len(seeds)
                update(f'训练 {i+1}/{len(seeds)} · 第 {epoch}/{epochs} 轮',int(done*74),
                       curve=curves+history,explored=(len(schedule)+len(order))*DIRECTIONS*2*BATCH*3,
                       recent=[item['joint'] for item in order[-len(joints):]])
            weights,best,history,order=train(dict(cfg['nominal'],seed=seed),joints,epochs,progress,stop)
            learned[str(seed)]={m:dict(weights=w.tolist(),best=int(b)) for m,w,b in zip(METHODS,weights,best)}
            curves.extend(history)
            schedule.extend(order)
            for h in history:
                for m,r in h['methods'].items():
                    logs.append(dict(seed=seed,epoch=h['epoch'],step=h['step'],method=m,**r))
        # Nothing in the evaluation loop feeds back into training or checkpoint selection.
        write(folder/'policy.json',dict(config=cfg,simulation_only=True,models=learned))
        table(folder,'learning.csv',logs)
        table(folder,'schedule.csv',schedule)
        progress_total=len(JOINTS)*len(seeds)*len(cfg['noise'])
        completed=0
        for kind in JOINTS:
            (folder/(kind+'.obj')).write_text(Fixture(dict(cfg['nominal'],joint=kind)).obj(),encoding='ascii')
            for level in cfg['noise']:
                for seed in seeds:
                    stop()
                    import numpy as np
                    weights=np.array([learned[str(seed)][m]['weights'] for m in METHODS])
                    _,stats,_=test_case(seed,kind,level,weights,stop)
                    for p,m in enumerate(METHODS):
                        for e in range(TEST_COUNT):
                            metrics.append(dict(joint=kind,split='held' if kind in cfg['held'] else 'seen',
                                noise=level,seed=seed,episode=e,method=m,
                                **{k:v[p,e].item() for k,v in stats.items()}))
                    completed+=1
                    update(f'冻结策略评估 · {JOINTS[kind][0]} · {completed}/{progress_total}',
                           74+int(24*completed/progress_total),tested=len(metrics))
        result=summarize(metrics)
        table(folder,'scores.csv',metrics)
        table(folder,'summary.csv',result)
        update('整理配对评估记录',99,summary=result,entry_mm=ENTRY)
        with ZipFile(folder/'experiment.zip','w',ZIP_DEFLATED) as archive:
            for p in sorted(folder.iterdir()):
                if p.suffix in ('.csv','.obj') or p.name=='policy.json':
                    archive.write(p,p.name)
            archive.writestr('manifest.json',json.dumps(dict(record,state='completed',progress=100,phase='已完成'),
                                                        ensure_ascii=False,allow_nan=False))
        update('已完成',100,state='completed')

    def replay(self,id,kind,level,seed,episode):
        import numpy as np
        from .weld_mixed import METHODS,RECIPE
        folder,rec=self.completed(id)
        cfg=rec['config']
        if (cfg['protocol']!=RECIPE or kind not in cfg['train']+cfg['held'] or level not in cfg['noise']
            or seed not in cfg['seeds'] or not 0<=episode<cfg['episodes']):
            raise ValueError('回放条件与实验不匹配')
        model=read(folder/'policy.json')['models'][str(seed)]
        f,stats,t=test_case(seed,kind,level,np.array([model[m]['weights'] for m in METHODS]))
        tracks={}
        for p,m in enumerate(METHODS):
            n=int(t['valid'][:,p,episode].sum())
            tracks[m]={k:t[k][:n,p,episode].round(7).tolist() for k in ('mm','deg','tcp','axis','action','jitter')}
            tracks[m]['score']={k:v[p,episode].item() for k,v in stats.items()}
        return dict(scene=f.scene(),tracks=tracks)
