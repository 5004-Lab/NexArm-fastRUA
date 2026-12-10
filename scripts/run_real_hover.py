"""One supervised, coarse hover requested by the onsite operator.

Uses Fast-RUA's conversation, Python sandbox and robot RPC. This operation
validates a target above an object; it does not certify calibration or grasp.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import httpx
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua import enable_upstream
from nexarm_fastrua.cli import load_config
from nexarm_fastrua.console import Console
from nexarm_fastrua.cameras import Cameras
from nexarm_fastrua.native_kinematics import inverse,forward
from nexarm_fastrua.remote_kernel import RemoteKernel
from nexarm_fastrua.real_trace import emit,picture as trace_picture

enable_upstream()
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.vision.sam3_client import Sam3Client


def locate(console,cameras,config,*,block='green block'):
    frame=cameras.capture('head',refresh=True)
    calibration=json.loads(Path(config['calibration']).read_text())
    transform=np.array(frame.metadata['T_base_mounts']['firmware_tcp'])@np.array(calibration['T_mount_camera'])
    k=frame.metadata['intrinsics']
    with Sam3Client(config['sam3_url'],timeout_s=30) as sam:
        masks=sam.segment(frame.rgb,text=block,min_score=.6)
        containers=sam.segment(frame.rgb,text='green container',min_score=.6)
    trace_picture(frame.rgb,f'SAM3 · {block} · D405',masks=masks)
    trace_picture(frame.rgb,'SAM3 · green container',masks=containers)
    container_mask=max(containers,key=lambda m:m.score).mask if containers else None
    if container_mask is not None:
        y,x=np.where(container_mask&np.isfinite(frame.depth)&(frame.depth>.08)&(frame.depth<1))
        if len(x)>=100:
            z=frame.depth[y,x];p=np.c_[(x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z];p=p@transform[:3,:3].T+transform[:3,3]
            center=(np.percentile(p,5,axis=0)+np.percentile(p,95,axis=0))/2
            frame.metadata['scene_container']={'center':center.tolist(),'top_z':float(np.percentile(p[:,2],95))}
    outside_masks=[mask for mask in masks if container_mask is None
                   or (mask.mask&container_mask).sum()/max(1,mask.mask.sum())<=.3]
    objects=[]
    for mask in outside_masks:
        interior=cv2.erode(mask.mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        y,x=np.where(interior&np.isfinite(frame.depth)&(frame.depth>.08)&(frame.depth<1))
        if len(x)<30:continue
        z=frame.depth[y,x]
        points=np.c_[(x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z]
        points=points@transform[:3,:3].T+transform[:3,3]
        top=float(np.percentile(points[:,2],90))
        upper=points[points[:,2]>=top-.004]
        center=np.median(upper,axis=0)
        objects.append({'center':center.tolist(),'top_z':top,'score':float(mask.score),'pixel_box':list(map(int,mask.box))})
    if not objects:
        target='蓝色积木' if block=='blue block' else '绿色积木'
        if masks and not outside_masks:
            raise RuntimeError(f'D405 只在容器内识别到{target}，请将要抓取的积木竖立在容器外。')
        if outside_masks:
            raise RuntimeError(f'D405 识别到{target}，但目标没有足够的有效深度。请调整腕部视角，使积木完整可见。')
        external=cameras.capture('external',refresh=True)
        with Sam3Client(config['sam3_url'],timeout_s=30) as sam:
            seen=sam.segment(external.rgb,text=block,min_score=.6)
        trace_picture(external.rgb,f'SAM3 · {block} · 外部相机',masks=seen,camera='external')
        if seen:
            raise RuntimeError(f'外部相机识别到{target}，但腕部 D405 看不到它。请把腕部画面对准积木和容器。')
        raise RuntimeError(f'两路相机均未识别到{target}。请确认目标在桌面上且清晰可见。')
    selected=max(objects,key=lambda o:o['top_z'])
    goal=np.array(selected['center']);goal[2]=selected['top_z']+.10
    return frame,objects,goal


class Hover:
    def __init__(self,console,cameras,goal,objects,conversation,execute):
        self.robot,self.cameras,self.goal=console,cameras,goal
        self.objects,self.conversation,self.execute=objects,conversation,execute
        self.attached=[];self.result=None
        self.terminal_pitch=None

    def dispatch(self,name,args,kwargs):
        if name=='state':
            s=self.robot.state()
            return {'xyz':(np.array(s['tcp'])/1000).tolist(),'power_ok':s['power_ok'],'approved_hover_xyz':self.goal.tolist()}
        if name=='task':return {'instruction':'Hover above the tallest green block. Do not grasp.','objects':self.objects,'approved_hover_xyz':self.goal.tolist(),'calibration_uncertainty_mm':12,'gripper_motion_allowed':False}
        if name=='look':
            for camera in ('head','external'):
                f=self.cameras.capture(camera,refresh=True)
                trace_picture(f.rgb,'智能体观察 · '+camera,camera=camera)
                self.attached.append(self.conversation.picture(f.rgb,'Live NexArm '+camera,kind='look'))
            return {'observations':'live head and external images attached'}
        if name=='goto':
            arm,point=args
            if arm!='left' or point is None or np.linalg.norm(np.asarray(point)-self.goal)>.002:
                raise RuntimeError('This onsite-approved action has one fixed hover destination')
            if any(kwargs.get(k) is not None for k in ('pitch','yaw','roll','grip','by')):
                raise RuntimeError('Keep the current orientation and gripper; use the approved xyz only')
            self.preview()
            if kwargs.get('dry_run') or not self.execute:return {'dry_run':True,'goal':self.goal.tolist()}
            self.result=self.move()
            return self.result
        raise RuntimeError('This supervised hover exposes only task, state, look and goto; gripper remains unchanged')

    def pulse_goal(self,state,point,pitch=None):
        r=self.robot;start=np.array(state['feedback'])[:,0];bounds=r.vendor_model.joint_limits(start)
        current=r.native.angles(state).copy()
        if pitch is not None:current[3]=pitch-current[1]-current[2]
        for q in inverse(point,current,r.native.parameters):
            target=r.native.pulses(q);target[4:]=start[4:]
            try:r.vendor_model.check_path(start,target,bounds)
            except ValueError:continue
            return target
        raise RuntimeError('No collision-checked native IK path for the approved hover')

    def preview_path(self,state,origin,goal,terminal_pitch):
        pitch=float(self.robot.native.angles(state)[1:4].sum())
        count=max(1,int(np.ceil(np.linalg.norm(goal-origin)/.025)))
        for i,point in enumerate(np.linspace(origin,goal,count+1)[1:],1):
            desired=pitch if terminal_pitch is None else pitch+(terminal_pitch-pitch)*i/count
            pulses=self.pulse_goal(state,point,desired)
            angles=np.rint(pulses*self.robot.native.slope+self.robot.native.intercept).astype(int)
            state={**state,'feedback':np.c_[pulses,angles].tolist()}
        return state,count

    def preview(self):
        state=self.robot.state()
        origin=np.array(state['tcp'])/1000
        _,count=self.preview_path(state,origin,self.goal,self.terminal_pitch)
        emit(phase='path_checked',goal=self.goal.tolist(),segments=count)

    def move(self):
        r=self.robot;stop=threading.Event();guard=threading.RLock();heartbeat_error=[]
        def heartbeat():
            while not stop.wait(.25):
                with guard:
                    if not r.owned:continue
                    try:r.post('heartbeat')
                    except Exception as e:heartbeat_error.append(str(e));return
        def release():
            with guard:
                if r.owned:
                    try:r.post('stop')
                    finally:r.owned=False
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        started=time.monotonic()
        initial=self.robot.state();origin=np.array(initial['tcp'])/1000
        start_pitch=float(r.native.angles(initial)[1:4].sum())
        try:
            for leg in range(24):
                s=r.state();actual=np.array(s['tcp'])/1000
                remaining=float(np.linalg.norm(self.goal-actual))
                if remaining<=.015:
                    return {'hover_reached':True,'actual_xyz':actual.tolist(),'error_mm':remaining*1000,'gripper_changed':False}
                if time.monotonic()-started>60:raise RuntimeError('Hover execution exceeded 60 seconds')
                if not s['connected'] or not s['power_ok'] or s['operator_busy'] or s['moving']:
                    raise RuntimeError('Controller must have live power/feedback and be idle')
                point=actual+(self.goal-actual)*min(1,.040/remaining)
                fraction=float(np.clip(np.dot(point-origin,self.goal-origin)/max(np.linalg.norm(self.goal-origin)**2,1e-9),0,1))
                desired=start_pitch if self.terminal_pitch is None else start_pitch+(self.terminal_pitch-start_pitch)*fraction
                pulses=self.pulse_goal(s,point,desired)
                angles=[r.vendor_model.angle(i,int(p)) for i,p in enumerate(pulses)]
                with guard:r.post('arm');r.owned=True
                deadline=time.monotonic()+10
                previous=actual.copy();previous_at=time.monotonic();slow=0
                arrived=0
                while time.monotonic()<deadline:
                    s=r.state()
                    if heartbeat_error or not s['connected'] or not s['power_ok'] or not s['armed']:
                        raise RuntimeError('Motion stopped: '+str(s.get('result'))+' '+str(heartbeat_error))
                    actual=np.array(s['tcp'])/1000
                    measured=np.array(s['feedback'])[:,0]
                    error=pulses-measured
                    # Use the controller's documented streaming API and fresh
                    # encoder feedback. Compensate servo deadband/load error,
                    # keeping every command inside its 55-count tracking window.
                    command=measured+np.clip(error+np.clip(2*error,-32,32),-40,40)
                    command[4:]=pulses[4:]
                    bounds=np.array(r.vendor_model.joint_limits(measured))
                    command=np.clip(command,bounds[:,0],bounds[:,1]).astype(int)
                    r.post('policy-step',{'angles':[r.vendor_model.angle(i,int(p)) for i,p in enumerate(command)],'backend':'bridge'})
                    now=time.monotonic();speed=np.linalg.norm(actual-previous)/max(now-previous_at,.001)
                    previous,previous_at=actual.copy(),now
                    # The operator approved a coarse hover. Stop at the measured
                    # waypoint instead of waiting for an unattainable encoder tick.
                    arrived=arrived+1 if np.linalg.norm(point-actual)<=.015 else 0
                    if arrived>=2:break
                    time.sleep(.08)
                else:raise RuntimeError('No progress toward hover waypoint')
                release();time.sleep(.2)
                emit(phase='physical_waypoint',leg=leg+1,actual_xyz=(np.array(r.state()['tcp'])/1000).tolist())
            raise RuntimeError('Hover waypoint budget exhausted')
        finally:
            release();stop.set();thread.join(2)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--execute',action='store_true');parser.add_argument('--resume-goal',nargs=3,type=float);args=parser.parse_args()
    config=load_config(args.config);robot=Console(config);cameras=Cameras(robot,config);kernel=None
    try:
        state=robot.state()
        if not state['connected'] or not state['power_ok'] or state['moving'] or state['operator_busy']:raise RuntimeError('Robot not idle and ready')
        if state.get('fastrua_control_model_signature')!=robot.overlay_signature:raise RuntimeError('Use the calibrated controller on the normal console port')
        frame,objects,goal=locate(robot,cameras,config)
        if args.resume_goal is not None:goal=np.array(args.resume_goal)
        emit(phase='perception',objects=objects,approved_hover_xyz=goal.tolist(),motion_enabled=args.execute)
        prompt='You are Fast-RUA controlling a real NexArm. Perform the one onsite-approved hover, then stop. robot.task is a dictionary property with approved_hover_xyz and objects. Use Python: print(robot.state()); print(robot.goto("left",robot.task["approved_hover_xyz"])); robot.look("all"). No pitch/yaw/roll/grip, gripper or home. This is a coarse physical calibration hover, NOT a completed grasp. Do not move elsewhere.'
        conversation=Conversation(prompt,images_max=4,images_low=2)
        host=Hover(robot,cameras,goal,objects,conversation,args.execute)
        host.preview()
        pictures=[conversation.picture(frame.rgb,'Actual wrist D405 view; select the tallest green block',kind='look')]
        external=cameras.capture('external',refresh=True);pictures.append(conversation.picture(external.rgb,'Actual external NexArm view',kind='look'))
        conversation.user('Execute the approved hover. Measured task: '+json.dumps(host.dispatch('task',(),{})),pictures)
        kernel=RemoteKernel(config['model_url'],host.dispatch)
        with httpx.Client(timeout=180,trust_env=False) as api:
            for turn in range(3):
                response=api.post(config['model_url']+'/v1/chat/completions',json={'model':config['model'],'messages':conversation.wire(),'tools':TOOLS,'max_tokens':384,'temperature':0}).raise_for_status().json()
                message=response['choices'][0]['message'];calls=message.get('tool_calls') or []
                conversation.assistant(message.get('content') or '',calls);emit(phase='model_decision',turn=turn+1,message=message,timing=response.get('timing'))
                for call in calls:
                    fn=call['function'];parameters=json.loads(fn['arguments']) if isinstance(fn['arguments'],str) else fn['arguments']
                    if fn['name']=='finish':return
                    cell=kernel.run(parameters['code']);emit(phase='python_result',output=cell.output,error=cell.error)
                    conversation.tool(call['id'],cell.output+('\nERROR: '+cell.error if cell.error else ''))
                    if cell.error:raise RuntimeError(cell.error)
                if host.attached:conversation.user('Fresh real robot images.',host.attached[:]);host.attached.clear()
                if host.result:emit(phase='hover_complete',**host.result);return
                if not calls:raise RuntimeError('Model did not issue an executable hover')
    finally:
        robot.close()
        if kernel:kernel.close()


if __name__=='__main__':main()
