"""Capture actual MuJoCo steps, live JPEG views and a complete timed video."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
import time

import cv2
import numpy as np


class Recorder:
    def __init__(self, directory):
        self.directory=Path(directory)
        self.record=os.environ.get('NEXARM_SIM_RECORD','0')=='1'
        self.directory.mkdir(parents=True,exist_ok=True)
        if self.record:(self.directory/'frames').mkdir(exist_ok=True)
        self.started=time.time()
        self.sequence=0
        self.latest=None
        self.finished=threading.Event()
        self.encoder=None
        self.thread=None

    def video(self):
        import imageio_ffmpeg
        self.encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y',
            '-f','rawvideo','-pix_fmt','rgb24','-s','1024x512','-r','10','-i','-',
            '-an','-c:v','libx264','-preset','ultrafast','-crf','23','-threads','2',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(self.directory/'process.mp4')],
            stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        deadline=time.monotonic()
        try:
            if self.latest is not None:self.encoder.stdin.write(self.latest)
            while not self.finished.is_set():
                if self.latest is not None:self.encoder.stdin.write(self.latest)
                deadline+=.1
                self.finished.wait(max(0,deadline-time.monotonic()))
        except BrokenPipeError:
            pass
        finally:
            if self.latest is not None and self.encoder.poll() is None:
                try:self.encoder.stdin.write(self.latest)
                except BrokenPipeError:pass
            self.encoder.stdin.close()
            self.encoder.wait(timeout=30)

    def publish(self, sim):
        self.sequence+=1
        images=[]
        for cam in ('agentview','wrist'):
            rgb=np.ascontiguousarray(sim.picture(cam)[::-1])
            images.append(rgb)
            ok,encoded=cv2.imencode('.jpg',rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,85])
            if not ok:raise RuntimeError('Simulator frame could not be encoded')
            temporary=self.directory/(cam+'.next.jpg')
            temporary.write_bytes(encoded.tobytes())
            temporary.replace(self.directory/(cam+'.jpg'))
            if self.record:(self.directory/'frames'/f'{self.sequence:06d}-{cam}.jpg').write_bytes(encoded.tobytes())
        if self.record:self.latest=np.concatenate(images,axis=1).tobytes()
        if self.record and self.thread is None:
            self.thread=threading.Thread(target=self.video,daemon=True)
            self.thread.start()
        state={'sequence':self.sequence,'step':sim.steps,'horizon':sim.horizon,
               'sim_seconds':round(sim.steps*.05,2),'wall_seconds':round(time.time()-self.started,3),
               'captured_at':time.time(),'success':bool(sim.success),'fps':10}
        temp=self.directory/'state.next.json';temp.write_text(json.dumps(state));temp.replace(self.directory/'state.json')
        if self.record:
            with (self.directory/'frames.jsonl').open('a') as output:output.write(json.dumps(state)+'\n')

    def close(self):
        self.finished.set()
        if self.thread:self.thread.join(timeout=35)
        if self.encoder and self.encoder.returncode==0:
            (self.directory/'video-ready').write_text('complete')


def install(directory):
    from rua_harness.benches.libero.sim import LiberoSim
    reset,step,close=LiberoSim.reset,LiberoSim.step,LiberoSim.close

    def live_reset(self,*args,**kwargs):
        result=reset(self,*args,**kwargs)
        self.live_recorder=Recorder(directory)
        self.live_recorder.publish(self)
        return result

    def live_step(self,*args,**kwargs):
        started=time.monotonic()
        result=step(self,*args,**kwargs)
        if self.steps%2==0 or self.over:self.live_recorder.publish(self)
        time.sleep(max(0,.05-(time.monotonic()-started)))
        return result

    def live_close(self):
        if hasattr(self,'live_recorder'):
            self.live_recorder.publish(self)
            self.live_recorder.close()
        return close(self)

    LiberoSim.reset,LiberoSim.step,LiberoSim.close=live_reset,live_step,live_close
