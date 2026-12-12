"""Learn a 2-D, phase-indexed reference from a video proxy. No robot connection."""
from __future__ import annotations

import time
from . import ROOT
from .lab_data import read,write,line
from .lab_service import at

BASE=ROOT/'.runs/weld_skills'
DEMO=ROOT/'nexarm_fastrua/web/mig-track.json'
STAGES=('起始段','跟踪段','结束段')
RECIPE='video-reference-v1'


def basis(t):
    import numpy as np
    # Endpoint-constrained Gaussian basis. Free progress changes include pauses/backtracking.
    return (1-np.exp(-40*t[:,None]))*(1-np.exp(-40*(1-t[:,None])))*np.exp(
        -.5*((t[:,None]-np.linspace(0,1,37))/.032)**2)


def curve(t,weights):
    import numpy as np
    return np.column_stack([t,np.zeros_like(t)])+basis(t)@weights


def canonical(xy):
    import numpy as np
    direction=xy[-1]-xy[0]
    scale=np.linalg.norm(direction)
    if scale<1e-8:
        raise ValueError('示范起终点重合，请截取连续行进的片段')
    a,b=direction/scale
    return (xy-xy[0])@np.array([[a,-b],[b,a]])/scale


def clean(points):
    import numpy as np
    pts=np.asarray(points,dtype=float)
    if (pts.ndim!=2 or pts.shape[1]!=3 or not 15<=len(pts)<=2400 or not np.isfinite(pts).all()
        or pts.min()<0 or pts.max()>100000 or np.any(np.diff(pts[:,0])<=0)):
        raise ValueError('需要 15–2400 个按时间递增的有效观测点')
    t=pts[:,0]
    duration=t[-1]-t[0]
    if duration<.5 or np.max(np.diff(t))>max(.3,duration*.045):
        raise ValueError('片段过短或有长时间遮挡，请缩小时间范围')
    xy=pts[:,1:]
    if np.linalg.norm(xy[-1]-xy[0])<20:
        raise ValueError('投影位移不足 20 px，请换用更完整的行进片段')
    phase=(t-t[0])/duration
    sample=np.linspace(0,1,201)
    q=np.column_stack([np.interp(sample,phase,x) for x in xy.T])
    # Remove isolated centroid jumps before estimating endpoints.
    q=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(q,((2,2),(0,0)),mode='edge'),5,axis=0),axis=-1)
    xy=canonical(q)
    if np.max(np.abs(xy[:,1]))>.4 or np.max(np.linalg.norm(np.diff(xy,axis=0),axis=1))>.16:
        raise ValueError('轨迹存在跳点或弯曲过大，请检查跟踪点并按直线段截取')
    return sample,xy,duration


def fit(t,xy,seed,count,initial):
    import numpy as np
    rng=np.random.default_rng(seed)
    features=basis(t)
    baseline=np.column_stack([t,np.zeros_like(t)])
    acc=np.zeros((features.shape[1],2))
    aug=[]
    for i in range(count+1):
        if i==0:
            sample=xy
        else:
            rate=rng.uniform(-.22,.22)
            phase=t+rate*np.sin(t*2*np.pi)/(2*np.pi)
            data=np.column_stack([np.interp(phase,t,v) for v in xy.T])
            a=rng.uniform(-np.pi,np.pi)
            factor=rng.uniform(.8,1.2)
            lateral=rng.uniform(.8,1.2)
            data[:,1]*=lateral
            projected=data@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])*factor
            projected+=rng.uniform(-.3,.3,2)
            projected+=rng.normal(0,.0015,projected.shape)*np.sin(np.pi*t[:,None])
            sample=canonical(projected)
            aug.append(dict(rotation_rad=a,scale=factor,lateral=lateral,tempo=rate,
                            trace=sample.round(6).tolist()))
        acc+=features.T@(sample-baseline)
    penalty=np.diff(np.eye(features.shape[1]),n=2,axis=0)
    mat=features.T@features+.013*np.eye(features.shape[1])+.9*penalty.T@penalty
    rhs=acc/(count+1)
    if initial is not None:
        # Keep the previous skill as a function-space prior on the same phase grid.
        mat+=.45*features.T@features
        rhs+=.45*features.T@features@initial
    return np.linalg.solve(mat,rhs),aug


def describe(t,path,duration,breaks,notes):
    import numpy as np
    rows=[]
    for i,(lo,hi) in enumerate(zip([0,*breaks],[*breaks,100])):
        a,b=lo*2,hi*2
        x=path[a:b+1]
        rows.append(dict(stage=STAGES[i],phase_pct=[lo,hi],seconds=round(duration*(hi-lo)/100,3),
            progress_pct=round(float(x[-1,0]-x[0,0])*100,2),
            relative_speed=round(float(x[-1,0]-x[0,0])*100/(hi-lo),3),
            transverse_span_pct=round(float(np.ptp(x[:,1]))*100,3),annotation=notes[i].strip()))
    return rows


class Skills:
    def __init__(self,base=BASE):
        self.base=base

    def get(self,key):
        return read(at(self.base,key)/'skill.json')

    def list(self):
        items=[]
        for p in sorted(self.base.glob('*/skill.json'),reverse=True):
            r=read(p)
            items.append({k:r[k] for k in ('id','name','parent','source','joint','count')})
        return items

    def learn(self,body):
        import numpy as np
        from .weld_geometry import JOINTS
        if not isinstance(body,dict):
            raise ValueError('示范配置无效')
        demo=body.get('source')=='commons'
        if demo:
            meta=read(DEMO)
            points=[r[:3] for r in meta.pop('points')]
            group=meta['sha256']
        else:
            points=body.get('points')
            group=body.get('sha256','')
            if (not isinstance(group,str) or len(group)!=64 or any(x not in '0123456789abcdef' for x in group)
                or not isinstance(points,list)):
                raise ValueError('本地视频缺少内容指纹或轨迹')
            meta=dict(sha256=group,observation='tracked_feature_px',depth=None,torch_orientation=None)
        name=body.get('name','MIG 公开示范')
        parent=body.get('parent') or None
        joint=body.get('joint','butt')
        count=body.get('count',24)
        seed=body.get('seed',91)
        notes=body.get('notes',['']*3)
        breaks=body.get('breaks',[15,85])
        if (not isinstance(name,str) or not 1<=len(name.strip())<=64 or not isinstance(joint,str) or joint not in JOINTS
            or type(count)!=int or not 0<=count<=64 or type(seed)!=int or not 0<=seed<=999999
            or not isinstance(notes,list) or len(notes)!=3 or not all(isinstance(s,str) and len(s)<=320 for s in notes)
            or not isinstance(breaks,list) or len(breaks)!=2 or not all(type(v)==int for v in breaks)
            or not 2<=breaks[0]<breaks[1]<=98):
            raise ValueError('请检查名称、增强数、阶段分界及标注')
        limits=body.get('range',[0,100000])
        if not isinstance(limits,list) or len(limits)!=2:
            raise ValueError('无效的示范时间范围')
        lo,hi=limits
        if not (isinstance(lo,(float,int)) and isinstance(hi,(float,int)) and 0<=lo<hi<=100000):
            raise ValueError('无效的示范时间范围')
        if not all(isinstance(r,list) and len(r)==3 and all(type(x) in (int,float) for x in r) for r in points):
            raise ValueError('轨迹各行应为时间与像素坐标')
        points=[r for r in points if lo<=r[0]<=hi]
        t,xy,duration=clean(points)
        prior=self.get(parent) if parent else None
        if prior and (prior['recipe']!=RECIPE or prior['joint']!=joint):
            raise ValueError('续训需要选择同一接头的基础技能')
        w,aug=fit(t,xy,seed,count,None if not prior else np.array(prior['weights']))
        path=curve(t,w)
        error=np.linalg.norm(path-xy,axis=1)
        no_aug=curve(t,fit(t,xy,seed,0,None if not prior else np.array(prior['weights']))[0])
        baseline=np.column_stack([t,np.zeros_like(t)])
        comparison=[]
        for label,pred in [('匀速直线',baseline),('无增强',no_aug),('当前技能',path)]:
            comparison.append(dict(name=label,
                rmse_pct=float(np.sqrt(np.mean(np.sum((pred-xy)**2,axis=1)))*100),
                roughness_pct=float(np.sqrt(np.mean(np.sum(np.diff(pred,n=2,axis=0)**2,axis=1)))*100)))
        key=str(time.time_ns())
        record=dict(id=key,name=name.strip(),recipe=RECIPE,parent=parent,source=meta,joint=joint,
                    simulation_only=True,count=count,seed=seed,points=points,weights=w.tolist(),
                    raw=xy.round(7).tolist(),path=path.round(7).tolist(),augmentations=aug,comparison=comparison,
                    fit_rmse_pct=round(float(np.sqrt(np.mean(error**2))*100),4),
                    phases=describe(t,path,duration,breaks,notes))
        folder=self.base/key
        folder.mkdir(parents=True)
        write(folder/'skill.json',record)
        return record

    def simulate(self,key,joint,mix,mixed):
        return self.transfer(self.get(key),joint,mix,mixed)

    @staticmethod
    def transfer(record,joint,mix,mixed):
        import numpy as np
        from .weld_mixed import Fixture,JOINTS,measure,RECIPE as MIX
        from .weld_service import DEFAULT
        from .weld_policy import TEACHER
        from .weld_geometry import unit
        if joint not in JOINTS:
            raise ValueError('无效接头')
        f=Fixture(dict(DEFAULT,joint=joint))
        x=np.linspace(0,1,f.n+1)
        if 'knots' in record:
            samples=np.asarray(record['knots'],dtype=float)
            if samples.shape!=(21,2) or not np.isfinite(samples).all():
                raise ValueError('需要 21 个归一化轨迹点')
            progress,side=[np.interp(x,np.linspace(0,1,len(v)),v) for v in samples.T]
        else:
            progress,side=curve(x,np.asarray(record['weights'])).T
        if np.max(np.abs(side))>.4 or np.min(progress)<-.08 or np.max(progress)>1.08:
            raise ValueError('示范超出当前模拟工件范围')
        p=np.clip(progress,0.,1.)
        def warp(a):
            return np.column_stack([np.interp(p,x,col) for col in a.T])
        nominal=f.tip.copy()
        f.root=warp(f.root)
        f.normal=unit(warp(f.normal))
        f.tangent=unit(warp(f.tangent))
        f.side=np.cross(f.normal,f.tangent)
        f.frame=np.stack((f.tangent,f.side,f.normal),axis=1)
        f.tip=f.root+f.normal*f.cfg['gap']+f.side*side[:,None]*f.cfg['length']
        weights=[TEACHER]
        if mix:
            folder,r=mixed.completed(mix)
            cfg=r['config']
            if cfg['protocol']!=MIX:
                raise ValueError('混合策略版本不兼容')
            weights.append(read(folder/'policy.json')['models'][str(cfg['seed'])]['damped']['weights'])
        # Same 32 scenarios as a paired comparison, distinct from the held-out study.
        stats,t=measure(f,np.array(weights),'test',9971,32,len(weights)-1)
        paths=[]
        for i in range(len(weights)):
            n=int(t['valid'][:,i,0].sum())
            paths.append(dict(tcp=t['tcp'][:n,i,0].round(6).tolist(),axis=t['axis'][:n,i,0].round(6).tolist(),
                              mm=t['mm'][:n,i,0].round(6).tolist(),stop=bool(stats['contact'][i,0]),
                              success=int(stats['passed'][i].sum()),rmse=float(stats['rmse'][i].mean())))
        scene=f.scene()
        scene['root']=Fixture(f.cfg).scene()['root']
        return dict(scene=scene,nominal=nominal.round(5).tolist(),tracks=paths,
                    clipped=int(np.sum(p!=progress)))


def public_frames(folder,skill):
    """Export chronological keyframes only for the redistributable source. Never open user paths."""
    import cv2
    from hashlib import sha256
    source=DEMO.with_name('mig.webm')
    if sha256(source.read_bytes()).hexdigest()!=skill['source']['sha256']:
        raise ValueError('公开示范视频指纹与轨迹不一致')
    images=folder/'images'
    images.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(str(source))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        first,last=skill['points'][0][0],skill['points'][-1][0]
        indices=[]
        for phase in skill['phases']:
            a,b=phase['phase_pct']
            indices.extend(round((first+(last-first)*(a+(b-a)*u)/100)*fps) for u in (.1,.5,.9))
        files={}
        for frame in range(max(indices)+1):
            if not cap.grab():
                raise ValueError('示范视频缺帧')
            if frame not in indices:
                continue
            ok,pic=cap.retrieve()
            if not ok:
                raise ValueError('示范视频无法解码')
            # Anonymous internal file names, timestamp in seconds retained with the sample.
            name=f'images/{skill["id"]}-{frame}.jpg'
            ok,buffer=cv2.imencode('.jpg',cv2.resize(pic,(640,418),interpolation=cv2.INTER_AREA))
            if not ok:
                raise ValueError('关键帧编码失败')
            (folder/name).write_bytes(buffer.tobytes())
            files[frame]=(name,round(frame/fps,4))
        return [files[i] for i in indices]
    finally:
        cap.release()


def skill_samples(options,stats,report,folder):
    """Only reviewed stage summaries. A whole source video stays within a single split."""
    lab=Skills()
    components={}
    reviewed=set()
    # Connect every parent source before splitting, including shared ancestors.
    for key in options['skills']:
        item=lab.get(key)
        source=item['source']['sha256']
        if source in reviewed:
            raise ValueError('同一来源视频请只选择一个审核版本')
        reviewed.add(source)
        lineage=set()
        while True:
            digest=item['source']['sha256']
            lineage.update(components.get(digest,{digest}))
            if not item['parent']:
                break
            item=lab.get(item['parent'])
        for digest in lineage:
            components[digest]=lineage
    for i,key in enumerate(options['skills']):
        skill=lab.get(key)
        group=min(components[skill['source']['sha256']])
        frames=public_frames(folder,skill) if skill['source'].get('source')==read(DEMO)['source'] else []
        if frames:
            stats['images']+=len(set(f for f,_ in frames))
        for j,phase in enumerate(skill['phases']):
            instruction=dict(simulated_joint=skill['joint'],stage=phase['stage'],task='描述该示范阶段的相对运动特征与人工标注')
            answer=dict(phase,scope='simulation_only',depth=None,torch_orientation=None)
            if not answer['annotation']:
                answer['annotation']=None
            a,b=phase['phase_pct']
            indices=[round(2*(a+(b-a)*u/4)) for u in range(5)]
            # Raw phase evidence is available for user clips even without sharing RGB frames.
            instruction['observed_projection']=[skill['raw'][p] for p in indices]
            answer['smoothed_projection']=[skill['path'][p] for p in indices]
            shots=frames[j*3:j*3+3]
            instruction['frame_seconds']=[t for _,t in shots]
            instruction['projection_units']='沿线进度、横向偏移，单位为起终点投影距离'
            content=[dict(type='image',image=f) for f,_ in shots]+[dict(type='text',text=line(instruction))]
            messages=[dict(role='system',content='依据已审核的二维焊接示范描述节奏。未观测到的深度、姿态和意图保留为空。'),
                      dict(role='user',content=content if shots else line(instruction)),dict(role='assistant',content=line(answer))]
            yield group,dict(id=f'weld-{key}-{j}',messages=messages,images=[f for f,_ in shots],tools=None,rejected=None,
                             meta=dict(group=group,source=skill['source'],version=key,family='焊缝示范'))
        stats['input']+=1
        report('按视频来源分组',i+1,len(options['skills']),stats)
