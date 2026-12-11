"""Read-only, per-run recorder for the four Fast-RUA workbench views."""
from __future__ import annotations

import gzip
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
import time

if __name__ == '__main__':
    os.nice(8)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from nexarm_fastrua.cameras import depth_preview, ROUTES

WIDTH, HEIGHT, FPS = 640, 480, 5
VIEWS = ('external','depth','wrist','agent')
ROUTES_BY_VIEW = {'external':(ROUTES['external'],), 'depth':('/api/depth',),
                  'wrist':(ROUTES['wrist'],ROUTES['head'])}


def tile(image):
    """Fit the whole source, including non-4:3 USB cameras."""
    h,w=image.shape[:2]
    if (w,h)==(WIDTH,HEIGHT):
        return image
    scale=min(WIDTH/w,HEIGHT/h)
    w,h=max(1,round(w*scale)),max(1,round(h*scale))
    x,y=(WIDTH-w)//2,(HEIGHT-h)//2
    output=np.zeros((HEIGHT,WIDTH,3),np.uint8)
    output[y:y+h,x:x+w]=cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
    return output


def snapshot(route):
    connection=HTTPConnection('127.0.0.1',8765,timeout=.65)
    try:
        connection.request('GET',route)
        response=connection.getresponse()
        if response.status!=200:
            return None
        data=response.read()
        if response.getheader('Content-Encoding')=='gzip':
            data=gzip.decompress(data)
        if route=='/api/depth':
            return cv2.cvtColor(depth_preview(data),cv2.COLOR_RGB2BGR)
        return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    finally:
        connection.close()


def sample(view,latest,stop):
    # A slow or unplugged camera must not block the other views or the arm.
    while not stop.is_set():
        start=time.monotonic()
        for route in ROUTES_BY_VIEW[view]:
            try:
                image=snapshot(route)
                if image is not None:
                    latest[view]=(time.monotonic(),tile(image))
                    break
            except (OSError,HTTPException,ValueError,KeyError,EOFError,cv2.error):
                continue
        stop.wait(max(.01,start+1/FPS-time.monotonic()))


def agent_image(folder,offset,previous):
    """Hold the last actual model observation or SAM3 overlay until it changes."""
    journal=folder/'events.jsonl'
    if not journal.is_file():
        return offset,previous
    photo=None
    with journal.open('rb') as stream:
        stream.seek(offset)
        for line in stream:
            if not line.endswith(b'\n'):
                break
            offset+=len(line)
            try:
                path=json.loads(line).get('path')
            except ValueError:
                continue
            if path and Path(path).parent==Path('pictures') and path.endswith('.jpg'):
                photo=folder/path
    if photo:
        image=cv2.imread(str(photo))
        if image is not None:
            previous=tile(image)
    return offset,previous


def encoder(folder):
    # A single time base and one colour conversion for all five encodes.
    filters=['[0:v]format=yuv420p,split=5[all][a][b][c][d]']
    for i,(source,view) in enumerate(zip('abcd',VIEWS)):
        filters.append(f'[{source}]crop={WIDTH}:{HEIGHT}:{i%2*WIDTH}:{i//2*HEIGHT}[{view}]')
    args=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y',
          '-f','rawvideo','-pix_fmt','bgr24','-s:v',f'{2*WIDTH}x{2*HEIGHT}',
          '-r',str(FPS),'-i','pipe:0','-filter_complex_threads','1',
          '-filter_complex',';'.join(filters)]
    for key in ('all',*VIEWS):
        args.extend(['-map',f'[{key}]','-an','-c:v','libx264','-preset','ultrafast',
                     '-threads:v','1','-crf','23','-pix_fmt','yuv420p','-g',str(FPS*2),
                     '-movflags','+faststart',str(folder/f'{key}.part.mp4')])
    return subprocess.Popen(args,stdin=subprocess.PIPE)


def record(folder,started):
    cv2.setNumThreads(1)
    dest=folder/'video'
    dest.mkdir()
    interrupted=False
    latest={}
    stop=threading.Event()
    workers=[threading.Thread(target=sample,args=(v,latest,stop),daemon=True) for v in ROUTES_BY_VIEW]
    for worker in workers:
        worker.start()
    wall=np.empty((HEIGHT*2,WIDTH*2,3),np.uint8)
    cells=[wall[y:y+HEIGHT,x:x+WIDTH] for y in (0,HEIGHT) for x in (0,WIDTH)]
    seen=set()
    frame=offset=0
    agent=None
    process=encoder(dest)
    try:
        # Give all channels a chance to return before the first clock tick.
        deadline=time.monotonic()+1/FPS
        while len(latest)<len(workers) and time.monotonic()<deadline:
            time.sleep(.01)
        while True:
            # The gateway closes stdin on normal completion, stop or failure.
            delay=max(0,started+frame/FPS-time.monotonic())
            ending=bool(select.select([sys.stdin],[],[],delay)[0])
            now=time.monotonic()
            if frame%FPS==0 and shutil.disk_usage(dest).free < 2*1024**3:
                interrupted=True
                print('Recording ended to reserve storage for controller logs.')
                break
            offset,agent=agent_image(folder,offset,agent)
            for view,cell in zip(VIEWS,cells):
                stamp,image=latest.get(view,(0,None))
                if view=='agent':
                    image=agent
                elif now-stamp>1:
                    image=None
                if image is None:
                    cell[:]=(41,32,23)
                    text='Waiting for SAM3 / agent' if view=='agent' else view+' unavailable'
                    cv2.putText(cell,text,(46,HEIGHT//2),cv2.FONT_HERSHEY_SIMPLEX,.7,(202,194,181),1,cv2.LINE_AA)
                else:
                    seen.add(view)
                    cell[:]=image
            # Preserve elapsed time if a capture or encode misses a clock tick.
            due=max(1,int((now-started)*FPS)+(0 if ending else 1))
            while frame<due:
                process.stdin.write(memoryview(wall).cast('B'))
                frame+=1
            if ending:
                break
    finally:
        stop.set()
        try:
            process.stdin.close()
        finally:
            code=process.wait()
            for worker in workers:
                worker.join(timeout=1.5)
    if code or not seen:
        raise RuntimeError(f'No usable recording, ffmpeg exit {code}, views {seen}')
    for key in ('all',*VIEWS):
        temp=dest/f'{key}.part.mp4'
        if key=='all' or key in seen:
            temp.replace(dest/f'{key}.mp4')
        else:
            temp.unlink(missing_ok=True)
    return int(interrupted)


if __name__=='__main__':
    sys.exit(record(Path(sys.argv[1]),float(sys.argv[2])))
