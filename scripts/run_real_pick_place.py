"""Continue the operator-aligned green-block grasp with real Fast-RUA tools."""
import json
from pathlib import Path
import sys
import time
import threading
import argparse

import cv2
import httpx
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_real_hover import (Hover,Console,Cameras,Sam3Client,Conversation,TOOLS,
                            RemoteKernel,load_config,locate,emit)
from nexarm_fastrua.real_trace import picture as trace_picture


class PickPlace(Hover):
    def __init__(self,robot,cameras,objects,grasp,lift,conversation):
        super().__init__(robot,cameras,grasp,objects,conversation,True)
        self.grasp,self.lift=grasp,lift
        self.clear=grasp.copy();self.clear[2]=.12
        self.hover=grasp.copy();self.hover[2]+=.115
        self.place=None;self.closed=False;self.released=False
        self.motion_started=False
        self.action_count=0
        self.cached_container=None
        self.container_reference=None
        self.container_reference_rgb=None
        self.place_only=False
        self.resume_place_goal=None
        self.release_only=False
        self.observe_only=False
        self.instruction='Pick the upright green block outside the container and place it in the green container.'

    def cached_container_pose(self):
        if self.cached_container is None or (self.container_reference is None and self.container_reference_rgb is None):raise RuntimeError('Container depth unavailable and no measured scene memory was supplied')
        from PIL import Image
        reference=self.container_reference_rgb if self.container_reference_rgb is not None else np.array(Image.open(self.container_reference).convert('RGB'))
        current=self.cameras.capture('external',refresh=True).rgb
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
            before=sam.segment(reference,text='green container',min_score=.6)
            after=sam.segment(current,text='green container',min_score=.6)
        if not before or not after:raise RuntimeError('Cannot match the remembered container in the external camera')
        a=np.array(max(before,key=lambda m:m.score).box);b=np.array(max(after,key=lambda m:m.score).box)
        lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);intersection=np.maximum(hi-lo,0).prod();union=(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection
        if intersection/union<.85:raise RuntimeError('The container moved since its depth measurement; scene memory cannot be used')
        self.place=np.array([*self.cached_container,.22])
        emit(phase='container_scene_memory',place_xyz=self.place.tolist(),external_match_iou=float(intersection/union))
        return {'place_xyz':self.place.tolist(),'source':'actual D405 measurement before pickup; container position matched in current external RGB','external_match_iou':float(intersection/union)}

    def container(self):
        if self.release_only:
            return {'container_center':self.cached_container,'place_xyz':self.place.tolist(),'source':'previous measured container and current visually inspected release pose; wrist depth is occluded by the held object'}
        if self.resume_place_goal is not None:
            self.place=np.array(self.resume_place_goal)
            return {'place_xyz':self.place.tolist(),'source':'resume the same previously measured and RGB-matched container destination'}
        f=self.cameras.capture('head',refresh=True)
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
            masks=sam.segment(f.rgb,text='green container',min_score=.6)
        trace_picture(f.rgb,'SAM3 · green container',masks=masks)
        if not masks:return self.cached_container_pose()
        mask=max(masks,key=lambda m:m.score)
        interior=cv2.erode(mask.mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        y,x=np.where(interior&np.isfinite(f.depth)&(f.depth>.08)&(f.depth<1))
        if len(x)<100:return self.cached_container_pose()
        z=f.depth[y,x];k=f.metadata['intrinsics'];p=np.c_[(x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z]
        cal=json.loads(Path(self.robot.config['calibration']).read_text());t=np.array(f.metadata['T_base_mounts']['firmware_tcp'])@np.array(cal['T_mount_camera'])
        p=p@t[:3,:3].T+t[:3,3]
        center=(np.percentile(p,5,axis=0)+np.percentile(p,95,axis=0))/2
        self.place=np.array([center[0],center[1],max(.22,float(np.percentile(p[:,2],95))+.14)])
        emit(phase='container_measured',place_xyz=self.place.tolist(),score=float(mask.score))
        return {'place_xyz':self.place.tolist(),'native_depth_points':len(p),'note':'Release above the container opening; do not insert into it'}

    def grip(self,opening):
        close=opening=='close'
        if opening not in ('open','close'):raise RuntimeError('Use open or close')
        actual=np.array(self.robot.state()['tcp'])/1000
        if close and np.linalg.norm(actual-self.grasp)>.03:raise RuntimeError('Reach the operator-aligned grasp pose before closing')
        if not close and (self.place is None or np.linalg.norm(actual-self.place)>.03):raise RuntimeError('Reach above the measured container before releasing')
        r=self.robot;goal=2350 if close else 1191
        r.post('arm');r.owned=True;done=threading.Event();errors=[]
        def heartbeat():
            while not done.wait(.25):
                try:r.post('heartbeat')
                except Exception as e:errors.append(str(e));return
        worker=threading.Thread(target=heartbeat,daemon=True);worker.start()
        try:
            r.post('move-joints',{'angles':[None]*5+[r.vendor_model.angle(5,goal)],'completion_tolerance_ticks':12})
            deadline=time.monotonic()+15
            while time.monotonic()<deadline:
                time.sleep(.1);s=r.state()
                if not s['connected'] or not s['power_ok']:raise RuntimeError('Gripper feedback or power lost')
                if not s['armed']:
                    # A held object may prevent the gripper reaching an empty-hand
                    # position. This is only a contact candidate, never a force reading.
                    if close and 'J6' in str(s.get('result')):break
                    raise RuntimeError('Gripper stopped: '+str(s.get('result')))
                if not s['moving']:break
            else:raise RuntimeError('Gripper move timed out')
            self.closed=close;self.released=not close
            return {'opening':opening,'actual_pulse':s['feedback'][5][0],'holding':None,'requires_visual_verification':True}
        finally:
            done.set();worker.join(2)
            if r.owned:
                try:r.post('stop')
                finally:r.owned=False

    def dispatch(self,name,args,kwargs):
        if self.observe_only and name in ('goto','gripper','home'):raise RuntimeError('Result inspection does not drive the robot')
        emit(phase='tool_start',name=name,args=args,kwargs=kwargs)
        try:result=self._dispatch(name,args,kwargs)
        except Exception as error:
            emit(phase='tool_end',name=name,error=f'{type(error).__name__}: {error}')
            raise
        emit(phase='tool_end',name=name,result=result)
        return result

    def _dispatch(self,name,args,kwargs):
        if name=='task':
            if self.observe_only:return {'instruction':'Inspect the finished real pick/place from current images. Gripper is open. Do not drive anything.','stage':'verification'}
            if self.place_only:return {'instruction':'The green block is held high. Measure the green container, move above its opening, inspect the real view, and release.','stage':'place','holding_sensor':False}
            return {'instruction':self.instruction,'hover_xyz':self.hover.tolist(),'grasp_xyz':self.grasp.tolist(),'clear_xyz':self.clear.tolist(),'lift_xyz':self.lift.tolist(),'position_uncertainty_mm':15,'holding_sensor':False}
        if name=='measure':
            if args[0]=='green container':return self.container()
            if args[0]=='green block':
                f=self.cameras.capture('external',refresh=True)
                with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
                    masks=sam.segment(f.rgb,text='green block',min_score=.6)
                    bins=sam.segment(f.rgb,text='green container',min_score=.6)
                trace_picture(f.rgb,'SAM3 · green block · external',masks=masks,camera='external')
                trace_picture(f.rgb,'SAM3 · container · external',masks=bins,camera='external')
                region=max(bins,key=lambda m:m.score).mask if bins else None
                return {'camera':'external','coordinate_frame':'pixels','gripper_open':self.robot.state()['feedback'][5][0]<1250,'objects':[{'box':list(map(int,m.box)),'score':float(m.score),'in_container_projection':float((m.mask&region).sum()/max(1,m.mask.sum())) if region is not None else None} for m in masks]}
            raise RuntimeError('This task measures green block or green container')
        if name=='gripper':
            self.motion_started=True
            self.action_count+=1
            return self.grip(args[1])
        if name=='goto':
            point=np.asarray(args[1],float)
            allowed=[self.hover,self.grasp,self.clear,self.lift]+([self.place] if self.place is not None else [])
            if not any(np.linalg.norm(point-p)<.002 for p in allowed):raise RuntimeError('Use one of the measured task waypoints')
            self.goal=point
            self.terminal_pitch=-40.0 if np.linalg.norm(point-self.lift)<.002 else -90.0 if np.linalg.norm(point-self.grasp)<.002 or np.linalg.norm(point-self.clear)<.002 else None
            self.motion_started=True
            self.action_count+=1
            return super().dispatch(name,args,kwargs)
        return super().dispatch(name,args,kwargs)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config');parser.add_argument('--task');parser.add_argument('--automatic',action='store_true');parser.add_argument('--verify-only',action='store_true');parser.add_argument('--resume-grasp',nargs=3,type=float);parser.add_argument('--continue-held',action='store_true');parser.add_argument('--continue-place',action='store_true');parser.add_argument('--continue-release',action='store_true');parser.add_argument('--container-center',nargs=2,type=float);parser.add_argument('--container-reference');parser.add_argument('--place-goal',nargs=3,type=float);args=parser.parse_args()
    if args.verify_only:args.continue_release=True
    if args.continue_release:args.continue_place=True
    if args.continue_place:args.continue_held=True
    config=load_config(args.config);robot=Console(config);cameras=Cameras(robot,config);kernel=None
    try:
        if args.resume_grasp or args.continue_held:
            frame=cameras.capture('head',refresh=True);objects=[]
        else:frame,objects,_=locate(robot,cameras,config)
        s=robot.state();current=np.array(s['tcp'])/1000
        # Onsite confirmation fixes the aligned XY. The tall block leaves ample
        # table clearance while the fingers engage its upper part.
        grasp=np.array(args.resume_grasp) if args.resume_grasp else current.copy()
        if not args.resume_grasp and not args.continue_held:grasp[2]=max(.030,max(o['top_z'] for o in objects)-.015)
        if args.automatic:
            selected=max(objects,key=lambda o:o['top_z']);grasp[:2]=selected['center'][:2]
        lift=grasp.copy();lift[2]=.30
        prompt='You are Fast-RUA operating a real NexArm. The onsite operator aligned the gripper above an upright green foam block and authorized the full pick/place. Robot tools: robot.task is a dict with grasp_xyz and lift_xyz; robot.state(); robot.goto("left",xyz); robot.gripper("left","close" or "open"); robot.look("all"); robot.measure("green container") returns a dict with place_xyz. Preserve orientation: NEVER pass pitch/yaw/roll/grip/by. First Python cell: move to grasp_xyz, close, move to lift_xyz, look all. Inspect fresh images to see if the block lifted. Then measure green container, move to its place_xyz, open, and look all. No force sensor exists. Stop and report a failure if the block was not lifted. Report actual visual evidence, not assumed success.'
        prompt+='\nUse this exact first-cell API pattern, with only two positional arguments to goto:\nt=robot.task\nprint(robot.goto("left",t["grasp_xyz"]))\nprint(robot.gripper("left","close"))\nprint(robot.goto("left",t["lift_xyz"]))\nrobot.look("all")\n'
        prompt+='\nBefore lift_xyz, go to clear_xyz to lift straight clear of the table. The backend then gradually changes native wrist pitch for a reachable lift; do not provide your own pitch/yaw/roll.\n'
        if args.continue_held:
            prompt+='\nThe grasp and close already executed. Continue holding: do NOT close or open again yet. First cell exactly: t=robot.task; print(robot.goto("left",t["clear_xyz"])); print(robot.goto("left",t["lift_xyz"])); robot.look("all"). Then inspect if the block lifted and continue placement.\n'
        if args.continue_place:
            prompt='You are Fast-RUA continuing a physical NexArm placement. The green block has ALREADY BEEN GRASPED AND LIFTED. Inspect the attached real camera images. Available tools: robot.measure("green container") returns a dict with place_xyz, robot.goto("left",xyz), robot.gripper("left","open"), robot.look("all"). Do NOT call lift, clear, grasp, home or close. First Python cell exactly: p=robot.measure("green container"); print(p); print(robot.goto("left",p["place_xyz"])); robot.look("all"). Inspect fresh real images to ensure the block is above the container opening. Then in the next Python cell open the gripper and look all. Finally inspect that the block is in the container. No pitch/yaw/roll/grip arguments to goto. Do not release until the view above the opening has been inspected.'
        if args.continue_release:
            prompt='You are Fast-RUA finishing a real NexArm pick/place. Grasp, lift and transfer already executed. Inspect BOTH attached CURRENT camera images. Determine whether the green block held by the gripper is above the green container opening. If it is above the opening, execute exactly: print(robot.gripper("left","open")); robot.look("all"). Inspect fresh images afterward and report whether the block is in the container. Do not move the arm or close again. If the placement is visibly unsafe, finish stuck. This is a real robot, not simulation.'
        if args.automatic:
            prompt='You are Fast-RUA controlling a REAL NexArm with wrist D405, external RGB, and SAM3. Complete the one approved task: pick the upright green foam block outside the green container and place it inside. robot.task is a dictionary with measured hover_xyz, grasp_xyz, clear_xyz, lift_xyz. All xyz are metres in NexArm base. Use ONLY robot.goto("left",xyz), robot.gripper("left","open" or "close"), robot.look("all"), robot.measure("green container"). goto has TWO positional arguments; NEVER pass pitch/yaw/roll/grip/by or a third positional argument. The NexArm backend handles native wrist pitch for the lift. First Python cell exactly:\nt=robot.task\nprint(robot.goto("left",t["hover_xyz"]))\nprint(robot.goto("left",t["grasp_xyz"]))\nprint(robot.gripper("left","close"))\nprint(robot.goto("left",t["clear_xyz"]))\nprint(robot.goto("left",t["lift_xyz"]))\nrobot.look("all")\nInspect fresh images for successful lifting. If held, next measure green container (returns dict with place_xyz), move there, and look all. Inspect above the opening before opening the gripper in the next cell. Then look all and inspect the actual result. Never assume success from motion alone. No confirmation questions; valid tool calls execute immediately.'
        if args.task and not args.verify_only:
            prompt=('You are Fast-RUA controlling a REAL NexArm. Follow the user task in robot.task.instruction. '
                    'Available tools: robot.task (dictionary), robot.state(), robot.look("all"), '
                    'robot.measure("green block" or "green container"), robot.goto("left",xyz), '
                    'robot.gripper("left","open" or "close"). The measured motion skill currently supports ONLY '
                    'the upright green block outside the green container and placing it in that container. '
                    'For an observation-only task, use look, measure and state without moving or gripping. '
                    'For another target or unsupported action, finish stuck with the actual limitation; never substitute a different task. '
                    'For the supported pick/place, use task.hover_xyz then task.grasp_xyz, close, task.clear_xyz, '
                    'task.lift_xyz and look. Inspect fresh images to verify lifting; measure green container for '
                    'place_xyz, go there, look, inspect above the opening, then open and look again. '
                    'goto has exactly TWO positional arguments and uses metres; no pitch/yaw/roll/grip/by. '
                    'Call valid tools directly without asking confirmation. Inspect actual visual evidence before '
                    'finish(status="success" or "failed" or "stuck",summary="actual result"). No force sensor exists.')
        if args.verify_only:
            prompt='You are Fast-RUA inspecting the actual result of a completed physical NexArm pick/place. The gripper already opened above the green container. Inspect BOTH current real images: determine whether the transferred green block is visible inside the green container and the gripper is empty. Do NOT move anything. Tools allowed: robot.look("all"), robot.measure("green block") returns external RGB pixel detections, robot.state(). Then call finish(status="success" or "failed" or "stuck", summary="what the real images show"). Never call goto or gripper during inspection. Do not assume success merely because commands completed.'
        conversation=Conversation(prompt,images_max=4,images_low=2);host=PickPlace(robot,cameras,objects,grasp,lift,conversation)
        if args.task:host.instruction=args.task
        host.closed=args.continue_held
        host.observe_only=args.verify_only
        host.place_only=args.continue_place
        host.resume_place_goal=args.place_goal
        if args.continue_release:host.place=current.copy();host.release_only=True
        host.cached_container=args.container_center
        host.container_reference=args.container_reference
        if frame.metadata.get('scene_container') and not args.container_center:host.cached_container=frame.metadata['scene_container']['center'][:2]
        if args.continue_held:host.clear[2]=max(.12,float(current[2]))
        host.goal=grasp
        pictures=[conversation.picture(frame.rgb,'Current real D405 view of aligned green block',kind='look')]
        trace_picture(frame.rgb,'智能体输入 · D405')
        external=cameras.capture('external',refresh=True);pictures.append(conversation.picture(external.rgb,'Current real external view',kind='look'))
        if frame.metadata.get('scene_container') and not args.container_reference:host.container_reference_rgb=external.rgb.copy()
        trace_picture(external.rgb,'智能体输入 · 外部相机',camera='external')
        conversation.user(json.dumps(host.dispatch('task',(),{})),pictures)
        emit(phase='pick_place_started',grasp_xyz=grasp.tolist(),lift_xyz=lift.tolist())
        kernel=RemoteKernel(config['model_url'],host.dispatch)
        with httpx.Client(timeout=180,trust_env=False) as api:
            for turn in range(6):
                emit(phase='model_request',turn=turn+1)
                conversation.trim();response=api.post(config['model_url']+'/v1/chat/completions',json={'model':config['model'],'messages':conversation.wire(),'tools':TOOLS,'max_tokens':512,'temperature':0}).raise_for_status().json()
                message=response['choices'][0]['message'];calls=message.get('tool_calls') or []
                emit(phase='model_decision',turn=turn+1,message=message,timing=response.get('timing'));conversation.assistant(message.get('content') or '',calls)
                for call in calls:
                    f=call['function'];a=json.loads(f['arguments']) if isinstance(f['arguments'],str) else f['arguments']
                    if f['name']=='finish':emit(phase='model_finish',verdict=a,released=host.released);return
                    before_actions=host.action_count
                    cell=kernel.run(a['code']);emit(phase='python_result',output=cell.output,error=cell.error);conversation.tool(call['id'],cell.output+('\nERROR: '+cell.error if cell.error else ''))
                    if cell.error:
                        if host.action_count>before_actions:raise RuntimeError(cell.error)
                        conversation.user('This cell did not perform any physical action. Correct the failed read or call signature using the error. goto signature is robot.goto("left",xyz), no pitch/yaw/roll or third positional argument. Do not repeat a physical grasp or release that already completed; inspect images to decide the next step.')
                if host.attached:conversation.user('Fresh physical execution images. Check the actual outcome.',host.attached[:]);host.attached.clear()
                if not calls:return
            emit(phase='model_finish',verdict={'status':'stuck','summary':'Model turn budget reached; inspect the actual execution record'},released=host.released)
    finally:
        robot.close()
        if kernel:kernel.close()


if __name__=='__main__':main()
