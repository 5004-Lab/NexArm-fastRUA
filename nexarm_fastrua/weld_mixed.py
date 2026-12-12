"""Simulation-only multi-joint policy search and paired, held-out evaluation."""
from __future__ import annotations

import numpy as np

from .weld_geometry import Fixture, JOINTS
from .weld_policy import TEACHER, rollout, rng

TRAIN=('diagonal','butt','fillet','incline','lap')
METHODS=('pd','single','mixed','damped')
NOISE=(1.5,2.25)
ENTRY=16.
DIRECTIONS=10
BATCH=4
SELECTION_SIZE=8
TEST_COUNT=32
RECIPE='mixed-ars-v1'


def damped(f,k,obs,z,last):
    """Nominal velocity feedforward, early velocity damping and a causal command filter."""
    z=z.copy()
    # Known nominal feed and vertical bias only. No test drift, lag or future error.
    z[...,:3]+=.33*f.cfg['noise']*f.frame[k,:,2]/5
    z[...,0]+=.045*f.cfg['speed']/5
    phase=np.clip(1-f.s[k]/ENTRY,0.,1.)
    z-=phase*(.50*obs[...,1]-.14*obs[...,0])
    raw=np.tanh(z)
    ratio=0. if not k else .18+.035*phase
    return ratio*last+(1-ratio)*raw


def measure(f,weights,domain,index,count,enhanced=1,stop=lambda:None):
    """All candidates see the same disturbance sequence. Last enhanced rows use damping."""
    previous=None
    def act(f,k,obs,z,last):
        nonlocal previous
        u=np.tanh(z)
        # Fuse the current measurement with the previous estimate transported by
        # measured velocity. Only the command inputs of the adaptive policy are filtered.
        obs=obs.copy()
        z=z.copy()
        if previous is not None:
            previous[...,:3]=previous[...,:3]@(f.frame[k-1]@f.frame[k].T)
            predicted=previous+obs[-enhanced:,...,1]*(5*f.dt)
            delta=.64*(predicted-obs[-enhanced:,...,0])
            obs[-enhanced:,...,0]+=delta
            z[-enhanced:]+=delta*weights[-enhanced:,None,:,0]
        previous=obs[-enhanced:,...,0].copy()
        u[-enhanced:]=damped(f,k,obs[-enhanced:],z[-enhanced:],last[-enhanced:])
        return u
    stats,t=rollout(f,weights,domain,index,count,controller=act if enhanced else None,
                    record=True,stop=stop)
    start=f.s[1:]<=ENTRY
    u=t['action']
    du=np.diff(u,axis=0,prepend=np.zeros_like(u[:1]))
    # Command second differences. Step 2 uses the initial resting command u0 = 0.
    ddu=np.diff(du,axis=0)
    sq=np.where(t['valid'][1:],np.mean(ddu*ddu,axis=-1),0)
    def rms(mask):
        n=t['valid'][1:][mask].sum(axis=0)
        return np.sqrt(sq[mask].sum(axis=0)/np.maximum(n,1))
    stats['entry']=np.sqrt(np.nanmean(t['mm'][start]**2,axis=0))
    stats['entry_jitter']=rms(start[1:])
    stats['jitter']=rms(slice(None))
    t['jitter']=np.concatenate((np.zeros_like(sq[:1]),np.sqrt(sq)))
    return stats,t


def score(stats):
    """Balance accuracy over the full seam with entry accuracy and command curvature."""
    return (stats['reward']-.38*stats['entry']-.023*stats['angle95']-.70*stats['entry_jitter']
            -.48*stats['jitter']-stats['contact'].astype(float))


def search_step(weights,perturb,returns):
    plus,minus=np.split(returns,2)
    elite=np.argsort(np.maximum(plus,minus))[-DIRECTIONS//2:]
    delta=np.einsum('i,ijk->jk',(plus-minus)[elite],perturb[elite])
    scale=max(float(np.std(np.r_[plus[elite],minus[elite]])),.002)
    return np.clip(weights+.044*delta/(len(elite)*scale),-2.,2.)


def validate(config,joints,weights,stop):
    """Select only from the training partition, using a fixed independent stream."""
    vals=[]
    for j,kind in enumerate(joints):
        stop()
        f=Fixture(dict(config,joint=kind))
        stats,_=measure(f,weights,'validation',j,SELECTION_SIZE,stop=stop)
        stats['objective']=score(stats)
        vals.append({key:v.mean(axis=1) for key,v in stats.items()})
    rows=[]
    for k in range(len(weights)):
        # Single-joint learner uses its own joint for checkpoint selection.
        subset=vals[:1] if k==1 else vals
        row={key:float(np.mean([r[key][k] for r in subset])) for key in vals[0]}
        row['selection']=row['objective'] if k==3 else row['reward']
        rows.append(row)
    return rows


def train(config,joints,epochs,progress,stop):
    """A shuffled cycle visits each training joint once. All three searches get equal budgets."""
    seed=config['seed']
    random=rng(seed,'policy',1)
    scenes=rng(seed,'policy',2)
    weights=np.stack([TEACHER]*len(METHODS))
    best=weights.copy()
    chosen=[0]*len(weights)
    peak=np.full(len(weights),-np.inf)
    schedule=[]
    history=[]
    steps=len(joints)*epochs
    def checkpoint(epoch):
        rows=validate(config,joints,weights,stop)
        for m,row in enumerate(rows):
            if row['selection']>peak[m]:
                peak[m]=row['selection']
                best[m]=weights[m]
                chosen[m]=epoch
            row['best']=chosen[m]
        history.append(dict(seed=seed,epoch=epoch,step=len(schedule),methods=dict(zip(METHODS,rows))))
        progress(history,schedule)
    checkpoint(0)
    for epoch in range(1,epochs+1):
        for slot in scenes.permutation(len(joints)):
            stop()
            i=len(schedule)+1
            shared=dict(config,speed=float(scenes.uniform(8,12)),noise=float(scenes.uniform(1.,2.4)),
                        gap=float(scenes.uniform(8,11)))
            kind=joints[slot]
            schedule.append(dict(seed=seed,epoch=epoch,step=i,joint=kind,
                                 **{k:shared[k] for k in ('speed','gap','noise')}))
            direction=random.standard_normal((DIRECTIONS,5,3))
            perturb=.095*(1-.6*i/steps)*np.concatenate([direction,-direction])
            single=Fixture(dict(shared,joint=joints[0]))
            mixed=Fixture(dict(shared,joint=kind))
            # Same directions, amount of exploration, physical parameters and noise.
            s=rollout(single,weights[1]+perturb,'train',i,BATCH,stop=stop)
            both=np.concatenate([weights[m]+perturb for m in (2,3)])
            v,_=measure(mixed,both,'train',i,BATCH,len(perturb),stop)
            scores=[s['reward'],v['reward'][:len(perturb)],score(v)[len(perturb):]]
            for m,returns in enumerate(scores,1):
                weights[m]=search_step(weights[m],direction,returns.mean(axis=1))
        checkpoint(epoch)
    return best,chosen,history,schedule
