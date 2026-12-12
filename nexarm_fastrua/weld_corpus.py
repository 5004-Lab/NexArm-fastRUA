"""Curated video → image-plane arc proxy → grouped forecast examples. No actuator interface."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from . import ROOT
from .lab_data import SETS, read, write, line
from .weld_skill import fit, curve, describe

CATALOG = ROOT/'configs/welding_sources.json'
CODES = 'ABCDEFGHI'
TASK = ('仅仿真。图为焊接视频过去三个时刻，给定过去五个等间隔弧光中心的相对投影。'
        '预测下一间隔的位移类别，只回答一个字母。以历史首尾方向为前方，平均步长为单位，图像右下为正。'
        '行按前向位移 <0.5、0.5至1.5、>1.5，列按垂向位移 <−0.35、±0.35内、>0.35。行优先 ABC/DEF/GHI。')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def acquire(item,folder):
    """Only download the fixed, public source manifest, never accept URLs from the browser."""
    import httpx
    path=folder/item['file']
    if not path.is_file():
        tmp=path.with_suffix('.part')
        archive=folder/'metal-industry.zip'
        if item.get('member') and archive.exists():
            with ZipFile(archive) as z:
                tmp.write_bytes(z.read(item['member']))
            if digest(tmp)!=item['sha256']:
                raise ValueError('压缩包内的视频已变化')
            tmp.replace(path)
            return path
        with httpx.stream('GET',item['url'],timeout=90,follow_redirects=True,
                headers={'User-Agent':'NexArm research dataset (https://github.com/5004-Lab/NexArm-fastRUA)'}) as response:
            response.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in response.iter_bytes(1024*256):
                    f.write(chunk)
        if item.get('member'):
            tmp.replace(archive)
            return acquire(item,folder)
        if digest(tmp)!=item['sha256']:
            raise ValueError('视频哈希变化，请重新审核 '+item['id'])
        tmp.replace(path)
    if digest(path)!=item['sha256']:
        raise ValueError('视频不匹配 '+item['id'])
    return path


def track(path,segment):
    """Return timestamps, stabilized 2-D coordinates, frames and support for one reviewed shot."""
    import cv2
    start,stop,roi,channel=segment
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:
        raise ValueError('解码失败 '+str(path))
    step=max(1,round(fps/15))
    first=round(start*fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    pts=[]; frames=[]; support=[]; missing=0
    last=None
    offset=np.zeros(2)
    try:
        for frame in range(first,round(stop*fps)):
            if not cap.grab():
                break
            if (frame-first)%step:
                continue
            ok,img=cap.retrieve()
            if not ok:
                break
            h,w=img.shape[:2]
            scale=min(1,800/max(h,w))
            im=cv2.resize(img,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            h,w=im.shape[:2]
            x,y,u,v=np.rint(np.array(roi)*[w,h,w,h]/100).astype(int)
            g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            inliers=0
            if last is not None:
                mask=np.full_like(g,255);mask[y:v,x:u]=0
                prev=cv2.goodFeaturesToTrack(last,100,.015,10,mask=mask)
                if prev is not None and len(prev)>=6:
                    cur,ok,err=cv2.calcOpticalFlowPyrLK(last,g,prev,None,winSize=(17,17),maxLevel=2)
                    delta=(cur-prev).reshape(-1,2)[(ok[:,0]>0)&(err[:,0]<22)]
                    if len(delta)>=6:
                        shift=np.median(delta,axis=0)
                        keep=np.linalg.norm(delta-shift,axis=1)<1.8
                        inliers=int(keep.sum())
                        if inliers>=max(6,.6*len(delta)):
                            offset+=np.median(delta[keep],axis=0)
                        else:
                            inliers=0
            last=g
            crop=im[y:v,x:u]
            light=crop[:,:,1] if channel=='green' else crop.min(axis=2)
            smooth=cv2.GaussianBlur(light,(7,7),1.4)
            _,peak,_,pos=cv2.minMaxLoc(smooth)
            if peak<(80 if channel=='green' else 145):
                missing+=1
                continue
            # Weight the whole saturated core. argmax alone jumps between sparks.
            a=b=0
            part=light
            weights=cv2.GaussianBlur(part,(5,5),1.1).astype(float)
            weights=np.maximum(weights-peak*.87,0)**2
            if channel=='white':
                weights*=1+np.maximum(0,crop[:,:,0].astype(float)-crop[:,:,2])/32
            if (weights>0).sum()<6:
                missing+=1
                continue
            my,mx=np.indices(weights.shape)
            raw=np.array([x+a+(mx*weights).sum()/weights.sum(),y+b+(my*weights).sum()/weights.sum()])
            pts.append([frame/fps,*(raw-offset),*raw])
            support.append(inliers)
            frames.append(cv2.resize(im,(288,round(288*h/w)),interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return np.array(pts),frames,support,missing


def quality(points,support,miss,static=False):
    if len(points)<16 or miss>.25*len(points):
        raise ValueError('可见点不足')
    if np.diff(points[:,0]).max()>.31:
        raise ValueError('遮挡时间过长')
    ratio=np.mean(np.asarray(support[1:])>=6)
    if ratio<.65 and not static:
        raise ValueError('背景运动估计不足')
    p=points[:,3:5] if static else points[:,1:3]
    med=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(p,((4,0),(0,0)),mode='edge'),5,axis=0),axis=-1)
    travel=np.linalg.norm(med[-1]-med[0])
    noise=np.median(np.linalg.norm(p[2:-2]-med[4:],axis=1))
    if travel<max(7,noise*6):
        raise ValueError('投影位移不足')
    if np.max(np.linalg.norm(np.diff(med,axis=0),axis=1))>max(5,travel*.27):
        raise ValueError('跳点或转场')
    if np.max(np.linalg.norm(p[2:-2]-med[4:],axis=1))>max(9,travel*.35):
        raise ValueError('瞬时反光或飞溅')
    t=(points[:,0]-points[0,0])/(points[-1,0]-points[0,0])
    return t,med,dict(travel=round(float(travel),2),support=round(float(ratio),3),
                      noise=round(float(noise),2),tracked=len(p),missing=miss)


def label(xy):
    """Express future displacement in the past frame only. No future endpoint normalization."""
    d=xy[4]-xy[0]
    norm=float(d@d)
    if norm<1e-8:
        raise ValueError('静止窗口')
    ahead,side=(xy[5]-xy[4])@np.array([[d[0],-d[1]],[d[1],d[0]]])*4/norm
    a=int(ahead>=.5)+int(ahead>1.5)
    b=int(side>=-.35)+int(side>.35)
    return CODES[3*a+b], [round(float(ahead),4),round(float(side),4)]


def select_window(points,frames,support,miss,static):
    # Use the longest valid portion of each shot. Never splice across a cut.
    reason='可见点不足'
    n=len(points)
    for length in sorted({n,int(n*.82),int(n*.65),int(n*.5),int(n*.36),24,18},reverse=True):
        if length<16 or length>n:
            continue
        for a in range(0,n-length+1,max(1,length//10)):
            b=a+length
            try:
                lost=round((points[b-1,0]-points[a,0])*15)-(length-1)
                t,xy,q=quality(points[a:b],support[a:b],max(0,lost) if length<n else miss,static)
                from .weld_skill import canonical
                if np.abs(canonical(xy)[:,1]).max()>.42:
                    raise ValueError('侧向漂移过大')
                return points[a:b],frames[a:b],t,xy,q
            except ValueError as exc:
                if length==n:
                    reason=str(exc)
    raise ValueError(reason)


def examples(frames,points,xy,clip,folder,seed,count):
    import cv2
    rng=np.random.default_rng(seed)
    n=len(xy)
    windows=[(.162,.46),(.27,.64),(0.,.82),(0.,1.)]
    duration=points[-1,0]-points[0,0]
    if duration>=4:
        windows.extend((x/duration,2.5/duration) for x in np.arange(0,duration-2.5,1.5))
    for j,(start,span) in enumerate(windows):
        has_original=False
        for k in range(count+1):
            if k and not has_original:
                break
            theta,scale,speed,dx,dy,noise=0.,1.,1.,0.,0.,0.
            if k:
                theta=rng.uniform(-9,9);scale=rng.uniform(.92,1.06)
                speed=rng.uniform(.83,1.17);dx,dy=rng.uniform(-.025,.025,2);noise=.35
            phase=start+span*np.linspace(0,1,6)**speed
            idx=np.rint(np.interp(phase,(points[:,0]-points[0,0])/(points[-1,0]-points[0,0]),np.arange(n))).astype(int)
            if len(set(idx))<6:
                continue
            a=np.deg2rad(theta)
            clean=(xy[idx]-xy[idx[0]])@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])*scale
            if np.linalg.norm(clean[4])<max(3,clip['noise']*4):
                continue
            has_original=True
            code,delta=label(clean)
            past=clean[:5]+rng.normal(0,noise,(5,2))
            past-=past[0]
            past=past/max(1.,np.linalg.norm(past[-1]))
            name=f"{clip['id']}-{j}-{k}"
            path=f'images/{name}.jpg'
            views=[]
            for q in idx[[0,2,4]]:
                im=frames[q];h,w=im.shape[:2]
                m=cv2.getRotationMatrix2D((w/2,h/2),theta,scale)
                m[:,2]+=[dx*w,dy*h]
                frame=cv2.warpAffine(im,m,(w,h),borderMode=cv2.BORDER_REPLICATE)
                # Preserve the aspect ratio within each tile.
                factor=min(160/w,128/h)
                tile=np.zeros((128,160,3),np.uint8)
                ww,hh=round(w*factor),round(h*factor)
                x,y=(160-ww)//2,(128-hh)//2
                tile[y:y+hh,x:x+ww]=cv2.resize(frame,(ww,hh),interpolation=cv2.INTER_AREA)
                views.append(tile)
            if not cv2.imwrite(str(folder/path),np.hstack(views)):
                raise OSError(path)
            times=points[idx,0]-points[idx[0],0]
            prompt=TASK+' 历史投影 '+line(past.round(3).tolist())
            content=[dict(type='image',image=path),dict(type='text',text=prompt)]
            messages=[dict(role='user',content=content),dict(role='assistant',content=code)]
            meta=dict(group=clip['group'],video=clip['source'],clip=clip['id'],family='焊接投影预测',
                      sha256=clip['sha256'],times=times.round(4).tolist(),offset=float(points[idx[0],0]),
                      delta=delta,aug=dict(rotation=theta,scale=scale,time_power=speed,shift=[dx,dy],noise=noise),
                      original=k==0,simulation_only=True)
            yield dict(id=name,messages=messages,images=[path],meta=meta,tools=None,rejected=None)


def build(raw,folder,catalog,aug=4,seed=42):
    from .weld_skill import canonical
    import cv2
    cv2.setNumThreads(2)
    started=time.time()
    report=dict(created=started,id=folder.name,seed=seed,augmentation=aug,sources=[],clips=[],rejects=[],events=[])
    (folder/'images').mkdir(parents=True)
    splits={}; hashes={};rows={'train':[],'val':[]}
    def event(stage):
        report['events'].append(dict(stage=stage,elapsed=round(time.time()-started,3)))
        write(folder/'corpus.json',report)
    for i,item in enumerate(catalog):
        key=item['id']; split=item['split'];group=item['group']
        if split!=splits.setdefault(group,split) or group!=hashes.setdefault(item['sha256'],group):
            raise ValueError('重复视频或来源组跨集合')
        path=acquire(item,raw)
        source=dict(item,accepted=0,rows=0)
        report['sources'].append(source)
        event('校验来源 '+key)
        for j,shot in enumerate(item['shots']):
            cache=raw/('track-'+hashlib.sha256(line([item['sha256'],shot,'centroid-v2']).encode()).hexdigest()+'.npz')
            if not cache.exists():
                points,frames,support,miss=track(path,shot)
                np.savez(cache,points=points,frames=frames,support=support,miss=miss)
            with np.load(cache,allow_pickle=False) as data:
                points,frames,support,miss=data['points'],data['frames'],data['support'],int(data['miss'])
            uid=f'{key}-{j}'
            try:
                if str(j) in item.get('excluded',{}):
                    raise ValueError(item['excluded'][str(j)])
                points,frames,t,xy,q=select_window(points,frames,support,miss,item.get('static',False))
                grid=np.linspace(0,1,201)
                observed=canonical(np.column_stack([np.interp(grid,t,col) for col in xy.T]))
                if np.abs(observed[:,1]).max()>.42:
                    raise ValueError('侧向漂移过大')
                # Descriptive fit is never fed to the prediction examples.
                w,_=fit(grid,observed,seed+100*i+j,aug if split=='train' else 0,None)
                smooth=curve(grid,w)
                clip=dict(id=uid,source=key,group=group,sha256=item['sha256'],split=split,range=points[[0,-1],0].round(3).tolist(),
                          raw=observed[::2].round(5).tolist(),path=smooth[::2].round(5).tolist(),
                          points=points.round(4).tolist(),weights=w.tolist(),**q)
                clip['phases']=describe(grid,smooth,points[-1,0]-points[0,0],[15,85],['','',''])
                batch=list(examples(frames,points,xy,clip,folder,seed+100*i+j,aug if split=='train' else 0))
                if not batch:
                    raise ValueError('无可用预测窗口')
                clip.update(rows=len(batch),sample=batch[0]['images'][0])
                source['accepted']+=1;source['rows']+=len(batch)
                report['clips'].append(clip);rows[split].extend(batch)
                print(uid,split,len(batch),q,flush=True)
            except ValueError as exc:
                report['rejects'].append(dict(id=uid,reason=str(exc)))
                print(uid,str(exc),flush=True)
        event('提取与增强 '+key)
    if not all(rows.values()):
        raise ValueError('需要独立来源的训练与留出数据')
    stats=dict(input=len(catalog),images=sum(map(len,rows.values())),groups=len(set(c['group'] for c in report['clips'])),
               val_groups=len(set(c['group'] for c in report['clips'] if c['split']=='val')),train_pairs=0,
               train=len(rows['train']),val=len(rows['val']),originals=sum(r['meta']['original'] for r in rows['train']))
    manifest=dict(id=folder.name,source='welding',format='arc-forecast-v1',seed=seed,
                  name='多源焊工示范 · 下一步投影',started=started,finished=time.time(),stats=stats,
                  state='ready',current=len(catalog),total=len(catalog),suite='',phase='已按来源分组',
                  validation=round(100*stats['val']/stats['images']),hashes={},preview=[])
    for part,batch in rows.items():
        file=folder/(part+'.jsonl')
        file.write_bytes(''.join(line(row)+'\n' for row in batch).encode())
        manifest['hashes'][part]=digest(file)
        for r in batch[:3]:
            manifest['preview'].append(dict(id=r['id'],split=part,source=r['meta'],
                prompt=r['messages'][0]['content'][1]['text'],answer=r['messages'][1]['content']))
    report['image_hashes']={r['images'][0]:digest(folder/r['images'][0]) for r in rows['train']+rows['val']}
    report['stats']=stats
    report['classes']={k:Counter(r['messages'][1]['content'] for r in batch) for k,batch in rows.items()}
    event('按来源封存训练与留出集')
    write(folder/'manifest.json',manifest)
    with ZipFile(folder/'dataset.zip','w',compression=ZIP_DEFLATED) as z:
        for name in ('manifest.json','corpus.json','train.jsonl','val.jsonl'):
            z.write(folder/name,name)
        for r in rows['train']+rows['val']:
            z.write(folder/r['images'][0],r['images'][0])
    print(folder.name,stats,report['classes'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,default=ROOT/'output/raw')
    p.add_argument('--aug',type=int,default=4,choices=range(0,33))
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    args.raw.mkdir(parents=True,exist_ok=True)
    build(args.raw,SETS/str(time.time_ns()),read(CATALOG),args.aug,args.seed)
