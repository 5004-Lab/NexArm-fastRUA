"""Caption before fitting. No overlap, no random frame split, no actuation."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fractions import Fraction
import hashlib
import os
import time
import numpy as np
from . import ROOT
from .weld_archive import WORK, RAW
from .lab_data import line, read, write

CLIPS=RAW/'WLD-CLIP-v002'
TEXT=WORK/'03_knowledge/WLD-TEXT-v002'
SEG=WORK/'02_tracks/WLD-TRACK-v002'
DATA=WORK/'04_dataset/WLD-VIDEO-v002'
OBS=ROOT/'configs/weld_observations.json'
# Time boundaries are in source seconds, never frame offsets in slow motion.
DURATION=2.
UNKNOWN='其他'
LIVE='操作候选'


def interval(notes,t):
    return next(x for x in reversed(notes) if x[0]<=t)


def encode(path,frames):
    import av
    temp=path.with_suffix('.partial')
    h,w=frames[0][1].shape[:2]
    with av.open(str(temp),'w',format='mp4',options={'movflags':'+faststart'}) as f:
        st=f.add_stream('libx264',rate=12)
        st.width,st.height=w,h
        st.thread_count=1
        st.pix_fmt='yuv420p'
        st.options={'preset':'ultrafast','crf':'22','bf':'0'}
        for t,img in frames:
            x=av.VideoFrame.from_ndarray(img,format='bgr24')
            x.pts=round((t-frames[0][0])*12)
            x.time_base=Fraction(1,12)
            for packet in st.encode(x):
                f.mux(packet)
        for packet in st.encode():
            f.mux(packet)
    temp.replace(path)


def windows(src,notes):
    import av,cv2
    buf=[]
    with av.open(str(RAW/'preview'/(src['asset']+'.mp4'))) as stream:
        stream.streams.video[0].thread_count=1
        start=0
        for frame in stream.decode(video=0):
            if frame.time is None:
                continue
            t=float(frame.time)
            if t>=start+DURATION:
                if len(buf)>=12:
                    yield start,buf
                buf=[]
                start=DURATION*int(t/DURATION)
            s=interval(notes,t)
            if s[1]==UNKNOWN:
                continue
            ratio=min(1.,360/max(frame.width,frame.height))
            im=frame.to_ndarray(format='bgr24')
            buf.append((t,cv2.resize(im,(2*round(frame.width*ratio/2),2*round(frame.height*ratio/2)),
                                    interpolation=cv2.INTER_AREA)))
        if len(buf)>=12:
            yield start,buf


def caption(src,notes,slot,frames):
    import cv2
    a=round(frames[0][0],4);b=round(min(src['duration'],frames[-1][0]+1/12),4)
    s=interval(notes,(a+b)/2)
    key='WLD-CLP-'+src['asset'][-4:]+'-'+str(int(slot*1000)).zfill(8)
    # Describe the observed light distribution without estimating a trajectory.
    stack=np.stack([cv2.resize(im,(96,54),interpolation=cv2.INTER_AREA) for _,im in frames])
    grey=stack.mean(3)
    hi=stack.max(3)
    hot=((hi>210)&(grey>130))|((stack[:,:,:,1]>145)&(grey<115))
    mass=hot.mean((1,2))
    change=np.abs(np.diff(grey,axis=0)).mean((1,2))
    # Structure correlation reduces false cut detections from global exposure changes.
    base=grey.reshape(len(grey),-1)
    z=(base-base.mean(1,keepdims=True))/(base.std(1,keepdims=True)+1.)
    corr=(z[1:]*z[:-1]).mean(1)
    cuts=np.flatnonzero((corr<.29)&(change>22))
    blocks=hot.reshape(len(hot),3,18,3,32).mean((0,2,4))
    region=int(blocks.argmax())
    zone=['左上','中上','右上','左中','中央','右中','左下','中下','右下'][region]
    part=np.array_split(mass,3)
    ratios=[round(float(v.mean()*100),2) for v in part]
    exposure='偏暗' if grey.mean()<58 else '明亮' if grey.mean()>155 else '中等亮度'
    cue='强光主要集中在画面'+zone if hot.any() else '未观察到显著亮核'
    transition='疑似转场或强曝光突变' if len(cuts) else '未发现明显切换'
    text=f'在 {a:.2f}–{b:.2f} 秒，画面{exposure}，{cue}。前、中、后段高亮像素占比依次为 '+ '、'.join(str(x)+'%' for x in ratios)+'。'+transition+'。'
    small=cv2.resize(grey.mean(0),(16,9))
    code=hashlib.sha256(stack.tobytes()).hexdigest()
    return dict(id=key,asset=src['asset'],source=src['id'],group=src['group'],sha256=src['sha256'],
        start=a,end=b,phase=s[1],context=s[2],text=text,light=ratios,zone=zone,
        cuts=[round(frames[i+1][0],3) for i in cuts],frames=len(frames),digest=code,
        variation=round(float(change.mean()),3),role='description_only',height=frames[0][1].shape[0],
        width=frames[0][1].shape[1],split=src['split'],review='待复核')


def process(src):
    notes=read(OBS)[src['id']]
    asset=src['asset']
    doc=TEXT/(asset+'.json')
    if doc.exists() and read(doc).get('state')=='complete':
        return read(doc)
    record=dict(id=asset,sha256=src['sha256'],source=src['source'],title=src['title'],
                license=src['license'],author=src['author'],annotations=notes,
                interpretation='代表帧观察，阶段时间为近似标注。窗口亮度来自像素统计。无语音转写。')
    write(doc,dict(record,state='captioning'))
    seen=set();items=[]
    if any(s[1]!=UNKNOWN for s in notes):
        for slot,frames in windows(src,notes):
            obs=caption(src,notes,slot,frames)
            if obs['digest'] in seen or obs['variation']<.12:
                continue
            seen.add(obs['digest'])
            # Video, source text and time code exist before any positional fit.
            encode(CLIPS/(obs['id']+'.mp4'),frames)
            write(TEXT/(obs['id']+'.json'),obs)
            items.append(obs['id'])
    record.update(state='complete',ids=items)
    write(doc,record)
    print(asset,len(items),flush=True)
    return record


def build():
    import cv2
    cv2.setNumThreads(1)
    for dest in [CLIPS,TEXT,SEG,DATA]:
        dest.mkdir(parents=True,exist_ok=True)
    src=read(RAW/'index.json')
    if len(set(s['sha256'] for s in src))!=len(src):
        raise ValueError('重复源')
    with ThreadPoolExecutor(3) as p:
        docs=list(p.map(process,sorted(src,key=lambda s:-s['duration'])))
    docs.sort(key=lambda d:d['id'])
    ids=[];seen=set()
    with (DATA/'captions.jsonl').open('w',encoding='utf8') as out:
        for d in docs:
            for k in d['ids']:
                obs=read(TEXT/(k+'.json'))
                if obs['digest'] in seen:
                    continue
                seen.add(obs['digest'])
                ids.append(k)
                out.write(line(obs)+'\n')
    write(DATA/'sources.json',docs)
    write(DATA/'caption-index.json',dict(ids=ids,source_count=len(src),count=len(ids)))
    print(len(src),len(ids),flush=True)


if __name__=='__main__':
    build()
