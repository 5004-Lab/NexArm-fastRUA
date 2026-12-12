"""Diagnose entry transients and compare smoothing on a fresh set of seeds."""
from pathlib import Path
import argparse
import json

import numpy as np

from benchmark_welding import (ENGINE, Fixture, TEACHER, TEST_SIZE, csv_file, imitate,
                               learn, rollout, summary)
from nexarm_fastrua.weld_policy import LIMIT_MM


def entry_profile(study):
    report=json.loads((study/'report.json').read_bytes())
    if report['engine']!=ENGINE:
        raise ValueError('Simulation engine mismatch')
    frames=[]
    for item in report['policies']:
        if item['method']!='BC+ARS':
            continue
        seed=item['seed']
        f=Fixture(dict(report['config'],seed=seed,noise=2.25))
        _,t=rollout(f,[TEACHER,item['weights']],'test',0,TEST_SIZE,record=True)
        for p,method in enumerate(['PD','BC+ARS']):
            for k,arc in enumerate(f.s[1:]):
                x=t['mm'][k,p]
                valid=t['valid'][k,p]
                frames.append(dict(seed=seed,method=method,arc_mm=float(arc),
                                   n=int(valid.sum()),over_1_5_mm=int((x>LIMIT_MM).sum()),
                                   sum_squared_mm=float(np.nansum(x*x))))
    csv_file(study/'entry.csv',frames)


def sweep(study):
    base=json.loads((study/'report.json').read_bytes())
    seeds=[611,722,833,944,1055]
    if set(base['seeds'])&set(seeds):
        raise ValueError('The smoothing study requires separate seeds')
    rows=[]
    policies=[]
    for seed in seeds:
        cfg=dict(base['config'],seed=seed)
        stats,t=rollout(Fixture(cfg),[TEACHER],'demo',0,base['teacher_trials'],record=True)
        keep=t['valid']&stats['passed'][None,:,:]
        initial=imitate(t['obs'][keep],t['action'][keep])
        weights=[TEACHER]
        labels=['PD']
        for value in [0.,.5,2.]:
            f=Fixture(dict(cfg,smoothness=value))
            w,history=learn(f,initial,base['iterations'],lambda _:None,lambda:None)
            weights.append(w)
            labels.append('BC+ARS_'+str(value))
            policies.append(dict(seed=seed,smoothness=value,weights=w.tolist(),best=history[-1]['best']))
        for noise in [cfg['noise'],2.25]:
            # Common evaluation reward for all policies, regardless of training penalty.
            f=Fixture(dict(cfg,noise=noise))
            stats,t=rollout(f,weights,'test',0,TEST_SIZE,record=True)
            for p,method in enumerate(labels):
                x=t['mm'][:,p]
                entry=f.s[1:]<=16
                rows.append(dict(seed=seed,method=method,noise=noise,
                                 entry_over=int((x[entry]>LIMIT_MM).sum()),
                                 later_over=int((x[~entry]>LIMIT_MM).sum()),**summary(stats,p)))
        print('smoothing study',seed,flush=True)
    csv_file(study/'smoothing.csv',rows)
    (study/'smoothing_policies.json').write_text(json.dumps(policies,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('study',type=Path)
    args=parser.parse_args()
    entry_profile(args.study)
    sweep(args.study)
