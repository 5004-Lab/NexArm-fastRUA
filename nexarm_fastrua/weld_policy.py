"""Vectorized five-coordinate seam tracking and antithetic random-search policy learning."""
from __future__ import annotations

import numpy as np

from .weld_geometry import unit

COORDS=('along_mm','cross_mm','gap_error_mm','tilt_t_deg','tilt_b_deg')
SCALE=np.array([1.,1.,1.,2.,2.])
ZERO=np.zeros((5,3))
TEACHER=np.tile([-.58,-.31,0.],(5,1))
# Distinct random streams for demonstration, exploration, selection and reporting.
SPLIT={'demo':1,'train':2,'validation':3,'test':4,'policy':5}
TEST_SIZE=32
LIMIT_MM=1.5
LIMIT_DEG=4.


def rng(seed,domain,index):
    return np.random.default_rng(np.random.SeedSequence([seed,SPLIT[domain],index]))


def disturbances(fixture,domain,index,count):
    """All policies in a batch see identical initial states, delays, drift and sensors."""
    g=rng(fixture.cfg['seed'],domain,index)
    noise=fixture.cfg['noise']
    initial=g.uniform(-1.6,1.6,(count,5))*SCALE
    lag=g.uniform(.09,.22,(count,1))
    response=g.uniform(.83,1.13,(count,5))
    bias=g.normal(0,.54,(count,5))
    wave=g.uniform(0,2*np.pi,(count,5))
    shape=(fixture.n,count,5)
    sensor=g.normal(0,.055,shape)
    drift=bias[None,:,:]+.37*np.sin(fixture.s[:-1,None,None]/16+wave)+g.normal(0,.12,shape)
    # World-fixed disturbances have different projections on tilted and curved joints.
    drift[:,:,:3]=np.einsum('tni,tji->tnj',drift[:,:,:3],fixture.frame[:-1])
    drift[:,:,:3]-=.33*fixture.frame[:-1,None,:,2]
    return initial*noise,lag,response,drift*noise*SCALE,sensor*noise


def rollout(f,weights,domain,index,count,*,record=False,stop=lambda:None,controller=None):
    """Batched policies x scenarios. Observation precedes correction and recorded pose follows it."""
    weights=np.asarray(weights,dtype=float).reshape(-1,5,3)
    if not np.isfinite(weights).all():
        raise ValueError('策略含有无效参数')
    p=len(weights)
    initial,lag,response,drift,sensor=disturbances(f,domain,index,count)
    alpha=1-np.exp(-f.dt/lag)
    err=np.broadcast_to(initial,(p,count,5)).copy()
    vel=np.zeros_like(err)
    integral=np.zeros_like(err)
    last=np.zeros_like(err)
    alive=np.ones((p,count),bool)
    # Nominal tool path with speed-dependent tracking lag and global gravitational sag.
    total=np.zeros_like(alive,dtype=float)
    trace=[]
    errors=[]
    angles=[]
    length=np.zeros_like(alive,dtype=int)
    actions=[]
    poses=[]
    velocity_limit=SCALE*5
    for k in range(f.n):
        if k%8==0:
            stop()
        observed=err/SCALE+sensor[k]
        integral=np.clip(integral*.985+observed*f.dt,-2.,2.)
        obs=np.stack((observed,vel/velocity_limit,integral),axis=-1)
        logits=(obs*weights[:,None,:,:]).sum(axis=-1)
        action=np.tanh(logits) if controller is None else controller(f,k,obs,logits,last)
        delta=action-last
        force=action*velocity_limit*response+drift[k]
        force[:,:,0]-=f.cfg['speed']*.045
        if f.kind=='ring':
            force[:,:,1]+=f.cfg['speed']**2*.12/(f.cfg['length']/(2*np.pi))
        vel+=alpha*(force-vel)
        # Transport position errors to the new seam frame, then integrate residual velocity.
        err[:,:,:3]=err[:,:,:3]@(f.frame[k]@f.frame[k+1].T)
        err+=f.dt*vel
        err[:,:,3:]=np.clip(err[:,:,3:],-75.,75.)
        tcp=f.tip[k+1]+err[:,:,:3]@f.frame[k+1]
        axis=unit(f.normal[k+1]+np.tan(np.deg2rad(err[:,:,3:]))@f.frame[k+1,:2])
        contact=f.touches(tcp.reshape(-1,3),axis.reshape(-1,3)).reshape(p,count)
        pos=np.linalg.norm(err[:,:,:3],axis=-1)
        deg=np.rad2deg(np.arccos(np.clip(axis@f.normal[k+1],-1.,1.)))
        ripple=(delta**2).mean(axis=-1)
        # Bounded dense reward. Collision gets a negative return and terminates this path.
        reward=np.exp(-.5*(pos/LIMIT_MM)**2-.5*(deg/LIMIT_DEG)**2)-f.cfg.get('smoothness',.045)*ripple
        reward=np.where(contact,-2.,reward)
        total+=np.where(alive,reward,0)
        length+=alive
        if record:
            trace.append((obs.copy(),action.copy(),reward.copy(),alive.copy(),contact.copy()))
            poses.append((tcp.copy(),axis.copy(),err.copy()))
        errors.append(np.where(alive,pos,np.nan))
        angles.append(np.where(alive,deg,np.nan))
        actions.append(np.where(alive,ripple,np.nan))
        alive&=~contact
        last=action
    position=np.stack(errors)
    tilt=np.stack(angles)
    p95=np.nanpercentile(position,95,axis=0)
    angle95=np.nanpercentile(tilt,95,axis=0)
    passed=alive&(p95<=LIMIT_MM)&(angle95<=LIMIT_DEG)
    stats=dict(reward=total/f.n,rmse=np.sqrt(np.nanmean(position**2,axis=0)),p95=p95,
               angle95=angle95,smooth=np.sqrt(np.nanmean(actions,axis=0)),contact=~alive,
               coverage=length/f.n,passed=passed)
    if not record:
        return stats
    obs,u,r,valid,hit=(np.stack(items) for items in zip(*trace))
    tcp,axis,offset=(np.stack(items) for items in zip(*poses))
    return stats,dict(obs=obs,action=u,reward=r,valid=valid,contact=hit,tcp=tcp,axis=axis,
                      error=offset,mm=position,deg=tilt)


def summary(stats,k):
    result={key:round(float(value[k].mean()),6) for key,value in stats.items()}
    result.update(count=len(stats['passed'][k]),passed_count=int(stats['passed'][k].sum()),
                  collisions=int(stats['contact'][k].sum()))
    return result


def imitate(observations,actions):
    """Separate, regularized linear fit per axis under an inverse tanh link."""
    if observations.ndim!=3 or observations.shape[1:]!=(5,3) or actions.shape!=observations.shape[:2]:
        raise ValueError('示范数据维度不匹配')
    if not len(actions) or not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError('缺少有效示范数据')
    target=np.arctanh(np.clip(actions,-.99999,.99999))
    result=[]
    for i in range(5):
        x=observations[:,i,:]
        result.append(np.linalg.solve(x.T@x+.05*np.eye(3),x.T@target[:,i]))
    return np.array(result)


def learn(f,initial,iterations,report,stop):
    """ARS top-b update using matched perturbations on fresh rollouts; no test-set selection."""
    current=initial.copy()
    best=current.copy()
    best_score=-np.inf
    directions=10
    elite=5
    random=rng(f.cfg['seed'],'policy',0)
    history=[]
    for i in range(iterations+1):
        stop()
        if i:
            perturb=random.standard_normal((directions,5,3))
            radius=.075*(1-.6*i/iterations)
            candidates=current+radius*np.concatenate([perturb,-perturb])
            scores=rollout(f,candidates,'train',i,4,stop=stop)['reward'].mean(axis=1)
            plus,minus=np.split(scores,2)
            chosen=np.argsort(np.maximum(plus,minus))[-elite:]
            spread=np.std(np.r_[plus[chosen],minus[chosen]])
            direction=np.einsum('i,ijk->jk',(plus-minus)[chosen],perturb[chosen])
            current+=.035*direction/(elite*max(spread,.002))
            current=np.clip(current,-2.,2.)
        val=summary(rollout(f,[current],'validation',0,8,stop=stop),0)
        if val['reward']>best_score:
            best_score=val['reward']
            best=current.copy()
            best_index=i
        history.append(dict(iteration=i,**val,best=best_index,train_episodes=2*directions*4*i))
        report(history)
    return best,history
