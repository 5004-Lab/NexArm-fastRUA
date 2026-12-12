"""Paired virtual welding benchmark. All computation stays on CPU."""
import argparse
import csv
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua.weld_geometry import Fixture, JOINTS
from nexarm_fastrua.weld_service import DEFAULT, ENGINE
from nexarm_fastrua.weld_policy import TEST_SIZE, ZERO, TEACHER, imitate, learn, rollout, summary

SEEDS=[101,202,303,404,505]
POLICIES=['Open','PD','BC','ARS','BC+ARS']


def csv_file(path,records):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--updates',type=int,default=32)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    if (out/'report.json').exists():
        raise SystemExit('Select a new output directory to keep past results')
    runs=[]
    samples=[]
    curves=[]
    policies=[]
    for seed in SEEDS:
        cfg=dict(DEFAULT,seed=seed)
        fixture=Fixture(cfg)
        stats,trace=rollout(fixture,[TEACHER],'demo',0,24,record=True)
        keep=trace['valid']&stats['passed'][None,:,:]
        bc=imitate(trace['obs'][keep],trace['action'][keep])
        weights=[ZERO,TEACHER,bc]
        for label,initial in [('ARS',ZERO),('BC+ARS',bc)]:
            w,history=learn(fixture,initial,args.updates,lambda _:None,lambda:None)
            weights.append(w)
            curves.extend(dict(seed=seed,method=label,**r) for r in history)
            policies.append(dict(seed=seed,method=label,weights=w.tolist(),best=history[-1]['best']))
        for noise in [DEFAULT['noise'],2.25]:
            for kind in JOINTS:
                test=Fixture(dict(cfg,joint=kind,noise=noise))
                stats=rollout(test,weights,'test',0,TEST_SIZE)
                for i,name in enumerate(POLICIES):
                    meta=dict(joint=kind,noise=noise,seed=seed,method=name)
                    runs.append(dict(**meta,**summary(stats,i)))
                    for e in range(TEST_SIZE):
                        samples.append(dict(**meta,episode=e,**{k:v[i,e].item() for k,v in stats.items()}))
        print('completed seed',seed,flush=True)
    csv_file(out/'paired_episodes.csv',samples)
    csv_file(out/'seed_means.csv',runs)
    csv_file(out/'validation.csv',curves)
    aggregate=[]
    for kind in JOINTS:
        for noise in [DEFAULT['noise'],2.25]:
            for name in POLICIES:
                rows=[r for r in runs if r['joint']==kind and r['method']==name and r['noise']==noise]
                result=dict(joint=kind,noise=noise,method=name,episodes=len(rows)*TEST_SIZE,
                            qualified=sum(r['passed_count'] for r in rows),contacts=sum(r['collisions'] for r in rows))
                for key in ['rmse','p95','angle95','smooth','reward','coverage']:
                    values=[r[key] for r in rows]
                    result[key]=round(float(np.mean(values)),6)
                    result[key+'_seed_sd']=round(float(np.std(values,ddof=1)),6)
                aggregate.append(result)
    csv_file(out/'summary.csv',aggregate)
    report=dict(engine=ENGINE,simulation_only=True,config=DEFAULT,seeds=SEEDS,teacher_trials=24,
                iterations=args.updates,training_fixture='diagonal',policies=policies,results=aggregate)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
