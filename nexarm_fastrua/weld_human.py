"""Manual evidence boundaries, timestamped observations and conservative 2-D tracks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import csv
import json
import hashlib
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from .lab_data import read,write,line
from .weld_corpus import digest
from .weld_windows import WORK,DATA,RAW,ROOT,TEXT,SEG,encode

PUBLIC=WORK/'04_dataset/WLD-HUMAN-v002'
APPROVAL=ROOT/'configs/weld_human_intervals.json'


def extract(src,a,b):
    import av,cv2
    frames=[]
    with av.open(str(RAW/'preview'/(src['asset']+'.mp4'))) as cap:
        st=cap.streams.video[0];st.thread_count=1
        cap.seek(int(a/st.time_base),stream=st,backward=True)
        for frame in cap.decode(st):
            t=frame.time
            if t is None or t<a:continue
            if t>=b:break
            factor=min(1,480/max(frame.width,frame.height))
            size=tuple(2*round(d*factor/2) for d in (frame.width,frame.height))
            frames.append((t,cv2.resize(frame.to_ndarray(format='bgr24'),size,interpolation=cv2.INTER_AREA)))
    return frames


def luminous_core(im,roi):
    import cv2
    h,w=im.shape[:2]
    x0,y0,x1,y1=np.rint(np.array(roi)*[w,h,w,h]).astype(int)
    crop=im[y0:y1,x0:x1]
    # Bright compact core in visible light, including a filtered blue/green arc.
    B,G,R=cv2.split(crop)
    score=cv2.max(cv2.min(cv2.min(B,G),R),cv2.min(G,B))
    score=cv2.max(score,(G.astype(float)*.81).astype('uint8'))
    score=cv2.GaussianBlur(score,(5,5),1.1)
    peak=float(score.max())
    mask=(score>max(.85*peak,100)).astype('uint8')
    if peak<112 or peak-float(np.median(score))<55:
        mask.fill(0)
    return score,mask,(x0,y0,x1,y1)


def locate(im,prev,roi):
    import cv2
    h,w=im.shape[:2]
    score,mask,(x0,y0,_,_)=luminous_core(im,roi)
    if not mask.any():
        return None
    n,labels,areas,centers=cv2.connectedComponentsWithStats(mask)
    choices=[]
    for k in np.argsort(areas[1:,-1])[-14:]+1:
        x,y,sx,sy,size=areas[k]
        if not 5<=size<=.09*w*h:continue
        pt=centers[k]+[x0,y0]
        jitter=np.linalg.norm(prev-pt)/w if prev is not None else 0
        if jitter>.12:continue
        strength=score[y:y+sy,x:x+sx].max()/255.
        choices.append((strength*np.log1p(size)*np.exp(-30*jitter),pt))
    return max(choices,key=lambda x:x[0])[1] if choices else None


def follow(frames,src,roi=None,progress=None):
    import cv2
    pts=[];support=[];start=None;prev=None;offset=np.zeros(2);last=None
    h,w=frames[0][1].shape[:2]
    if roi is None:
        roi=[.51,.51,.99,.97] if src['id']=='h1' else [.04,.04,.96,.93]
    if not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
        raise ValueError('invalid observation area')
    for index,(t,img) in enumerate(frames):
        if progress and index % 8 == 0:
            progress(index, len(frames))
        g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        pt=locate(img,prev,roi)
        if last is not None:
            mask=np.full_like(last,255)
            if prev is not None:
                cv2.circle(mask,tuple(np.rint(prev).astype(int)),round(w*.13),0,-1)
            if src['id']=='h1':mask[:h//2,:]=0;mask[:,:w//2]=0
            p=cv2.goodFeaturesToTrack(last,60,.018,9,mask=mask)
            ok=False
            if p is not None and len(p)>=7:
                q,found,err=cv2.calcOpticalFlowPyrLK(last,g,p,None,winSize=(15,15),maxLevel=2)
                d=(q-p).reshape(-1,2)[(found[:,0]>0)&(err[:,0]<18)]
                if len(d)>=6:
                    m=np.median(d,axis=0)
                    inliers=d[np.linalg.norm(d-m,axis=1)<1.6]
                    if len(inliers)>=max(6,.6*len(d)):
                        offset+=np.median(inliers,axis=0)
                        ok=True
            support.append(ok)
        if pt is not None:
            pts.append([t,*pt,*(pt-offset)])
        prev=pt
        last=g
    arr=np.asarray(pts)
    n=len(pts)
    record=dict(samples=n,coverage=round(n/len(frames),4),background=round(float(np.mean(support)),4),
                width=w,height=h,usable=False,points=arr.round(4).tolist())
    if n<12 or record['coverage']<.65:
        return dict(record,reason='高亮核心间歇缺失')
    if np.diff(arr[:,0]).max()>.42:
        return dict(record,reason='遮挡或跟踪中断')
    if record['background']<.6 and not src.get('static'):
        return dict(record,reason='背景不足以确认相机平移')
    xy=arr[:,1:3] if src.get('static') else arr[:,3:5]
    smooth=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(xy,((2,2),(0,0)),mode='edge'),5,axis=0),axis=-1)
    net=float(np.linalg.norm(smooth[-1]-smooth[0]))
    step=np.linalg.norm(np.diff(smooth,axis=0),axis=1)
    noise=float(np.median(np.linalg.norm(xy-smooth,axis=1)))
    if step.max()>max(4,min(w*.045,.22*net)):
        return dict(record,reason='转场、反光或位置跳变')
    if net<max(6,noise*6):
        return dict(record,reason='位移小于可分辨范围')
    if step.sum()>4*net:
        return dict(record,reason='高频摆动与噪声无法分离')
    u=(smooth[-1]-smooth[0])/net
    uv=(smooth-smooth[0])@np.array([[u[0],-u[1]],[u[1],u[0]]])/net
    t=(arr[:,0]-arr[0,0])/(arr[-1,0]-arr[0,0])
    path=np.column_stack([np.interp(np.linspace(0,1,101),t,v) for v in uv.T])
    phases=[]
    for lo,hi in [(0,15),(15,85),(85,100)]:
        phases.append(dict(speed=round(float((path[hi,0]-path[lo,0])*100/(hi-lo)),3),
                        span=round(float(np.ptp(path[lo:hi+1,1])*100),2)))
    return dict(record,usable=True,reason='通过二维筛选，待焊工审核',travel=round(net,2),
                curve=path.round(5).tolist(),phases=phases)


def make(args):
    src,a,b,note,observations=args
    key='WLD-HMN-'+src['asset'][-4:]+'-'+str(round(1000*a)).zfill(8)
    path=PUBLIC/'videos'/(key+'.mp4')
    frames=extract(src,a,b)
    if len(frames)<12 or b-a-(frames[-1][0]-frames[0][0])>.6:
        raise ValueError('missing frames '+key)
    encode(path,frames)
    obs=[v for v in observations if v['start']>=a and v['end']<=b]
    rec=dict(id=key,video='videos/'+path.name,sha256=digest(path),source_sha256=src['sha256'],
            source_id=src['id'],group=src['group'],asset=src['asset'],split=src['split'],
            title=src['title'],author=src['author'],url=src['source'],license=src['license'],
            start=a,end=b,caption=note,method='代表帧分段观察与亮度统计',review='待专业复核',
            evidence=[v['id'] for v in obs],training=False,
            observation=' '.join(v['text'] for v in obs[:1]))
    # Description precedes positional measurement. No outcome is copied into inputs.
    write(TEXT/(key+'.json'),rec)
    projection=follow(frames,src)
    write(SEG/(key+'.json'),projection)
    rec.update({k:v for k,v in projection.items() if k!='points'})
    write(PUBLIC/'tracks'/(key+'.json'),projection)
    if rec['usable']:
        rec['skill']='起、中、末段纵向相对均速为 '+ ' / '.join(str(p['speed']) for p in rec['phases'])+' 倍，横摆跨度占弦长 '+ ' / '.join(str(p['span'])+'%' for p in rec['phases'])+'。'
    return rec


def build(version='v003'):
    """Keep v002 immutable when building a newer revision in a fresh process."""
    global PUBLIC, TEXT, SEG
    import re
    if not re.fullmatch(r'v[0-9]{3}',version):
        raise ValueError('invalid dataset revision')
    PUBLIC=WORK/('04_dataset/WLD-HUMAN-'+version)
    TEXT=WORK/('03_knowledge/WLD-TEXT-'+version)
    SEG=WORK/('02_tracks/WLD-TRACK-'+version)
    import cv2
    cv2.setNumThreads(1)
    if any(p.exists() for p in [PUBLIC,TEXT,SEG]):
        raise FileExistsError('该数据版本已存在，请创建新版本')
    for dest in [PUBLIC/'videos',PUBLIC/'tracks',TEXT,SEG]:
        dest.mkdir(parents=True,exist_ok=True)
    inventory={s['id']:s for s in read(RAW/'index.json')}
    with (DATA/'captions.jsonl').open(encoding='utf8') as f:
        captions=list(map(json.loads,f))
    todo=[]
    for key,spans in read(APPROVAL).items():
        src=inventory[key]
        if src['state']!='verified':raise ValueError('source integrity')
        obs=[r for r in captions if r['source']==key]
        end=0
        for a,b,description in sorted(spans):
            if a<end or a>=b or b>src['duration']+.1:raise ValueError((key,a,b))
            end=b
            todo.append((src,a,b,description,obs))
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(make,todo))
    if len(set(r['sha256'] for r in rows))!=len(rows):raise ValueError('duplicate clip')
    with (PUBLIC/'captions.jsonl').open('w',encoding='utf8') as f:
        for row in rows:f.write(line(row)+'\n')
    with (PUBLIC/'review.csv').open('w',encoding='utf-8-sig',newline='') as out:
        keys=['id','asset','group','start','end','caption','skill','usable','coverage','background','reason','license','url','review']
        writer=csv.DictWriter(out,fieldnames=keys,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    manifest=dict(id=PUBLIC.name,sources=len(set(r['asset'] for r in rows)),segments=len(rows),
                  seconds=round(sum(r['end']-r['start'] for r in rows),1),usable=sum(r['usable'] for r in rows),
                  counts=dict(Counter(r['reason'] for r in rows)),rows=rows)
    write(PUBLIC/'index.json',manifest)
    with ZipFile(PUBLIC/(PUBLIC.name+'.zip'),'w',ZIP_DEFLATED) as out:
        for name in ['index.json','captions.jsonl','review.csv']:out.write(PUBLIC/name,name)
        for row in rows:
            for path in [row['video'],'tracks/'+row['id']+'.json']:out.write(PUBLIC/path,path)
    print({k:v for k,v in manifest.items() if k!='rows'},flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--version',default='v003')
    build(parser.parse_args().version)
