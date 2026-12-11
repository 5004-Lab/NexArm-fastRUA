"""Actual real-robot events and camera/SAM3 frames for the live workbench."""
from __future__ import annotations
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

START=float(os.environ.get('NEXARM_REAL_STARTED_AT',time.time()))
DIRECTORY=Path(os.environ['NEXARM_REAL_RUN_DIR']) if os.environ.get('NEXARM_REAL_RUN_DIR') else None
SEQUENCE=0


def serializable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return repr(value)


def emit(**values):
    event={'at':time.time(),'t':round(time.time()-START,3),**values}
    line=json.dumps(event,ensure_ascii=False,default=serializable)
    print(line,flush=True)
    if DIRECTORY:
        DIRECTORY.mkdir(parents=True,exist_ok=True)
        with (DIRECTORY/'events.jsonl').open('a',encoding='utf-8') as stream:stream.write(line+'\n')


def picture(rgb,label,*,masks=None,camera='head'):
    global SEQUENCE
    if not DIRECTORY:return
    SEQUENCE+=1
    folder=DIRECTORY/'pictures';folder.mkdir(parents=True,exist_ok=True)
    out=np.asarray(rgb).copy()
    detections=[]
    for i,mask in enumerate(masks or []):
        contours,_=cv2.findContours(mask.mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        color=((80,235,150),(255,190,70),(100,190,255))[i%3]
        cv2.drawContours(out,contours,-1,color,2)
        x,y,_,_=map(int,mask.box)
        cv2.putText(out,f'{i+1} {mask.score:.3f}',(x,max(14,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
        detections.append({'score':float(mask.score),'box':list(map(int,mask.box)),'area':int(mask.mask.sum())})
    name=f'{SEQUENCE:04d}-{camera}-'+('sam3' if masks is not None else 'agent')+'.jpg'
    cv2.imwrite(str(folder/name),out[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
    emit(phase='sam3' if masks is not None else 'observation',camera=camera,label=label,path='pictures/'+name,detections=detections)
    return 'pictures/'+name
