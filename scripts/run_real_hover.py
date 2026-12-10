"""One supervised, coarse hover requested by the onsite operator.

Uses Fast-RUA's conversation, Python sandbox and robot RPC. This operation
validates a target above an object; it does not certify calibration or grasp.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import httpx
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua import enable_upstream
from nexarm_fastrua.cli import load_config
from nexarm_fastrua.console import Console, MotionRefused
from nexarm_fastrua.cameras import Cameras
from nexarm_fastrua.native_kinematics import inverse,forward
from nexarm_fastrua.remote_kernel import RemoteKernel
from nexarm_fastrua.real_trace import emit,picture as trace_picture

enable_upstream()
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.vision.sam3_client import Sam3Client


class ScenePoseError(RuntimeError):
    """The detected tabletop object cannot be localized in the calibrated workspace."""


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
            raise ScenePoseError(f'D405 识别到{target}，但目标没有足够的有效深度')
        external=cameras.capture('external',refresh=True)
        with Sam3Client(config['sam3_url'],timeout_s=30) as sam:
            seen=sam.segment(external.rgb,text=block,min_score=.6)
        trace_picture(external.rgb,f'SAM3 · {block} · 外部相机',masks=seen,camera='external')
        if seen:
            raise ScenePoseError(f'外部相机识别到{target}，腕部 D405 当前未看到目标')
        raise RuntimeError(f'两路相机均未识别到{target}。请确认目标在桌面上且清晰可见。')
    table_z=config['table_z_m']
    on_table=[item for item in objects if table_z-.020<=item['top_z']<=table_z+.200]
    if not on_table:
        height=max(item['top_z'] for item in objects)-table_z
        raise ScenePoseError(f'D405 定位与桌面高度不一致（目标高出桌面约 {height*1000:.0f} mm）')
    objects=on_table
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
            if kwargs.get('dry_run') or not self.execute:
                self.preview()
                return {'dry_run':True,'goal':self.goal.tolist()}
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

    def check_joint_segment(self, start, target, origin=None, goal=None):
        """Check the smooth joint interpolation the installed controller executes."""
        robot=self.robot
        robot.vendor_model.check_path(start,target,robot.vendor_model.joint_limits(start))
        delta=target-start
        intervals=max(2,int(np.ceil(np.max(np.abs(delta))/8)))
        if origin is not None:
            direction=goal-origin
            distance_squared=max(float(direction@direction),1e-12)
        floor=robot.config['table_z_m']+robot.config.get('minimum_tcp_clearance_m',.01)
        for fraction in np.linspace(0,1,intervals+1):
            pulses=start+delta*fraction
            angles=(pulses*robot.native.slope+robot.native.intercept)/10
            tcp=forward(angles,robot.native.parameters)[:3,3]
            if tcp[2]<floor:
                raise ValueError('关节插补会低于桌面净空')
            if origin is not None:
                progress=np.clip((tcp-origin)@direction/distance_squared,0,1)
                if np.linalg.norm(tcp-origin-progress*direction)>.008:
                    raise ValueError('关节插补会离开安全的直线轨迹')

    def plan_motion(self,state,origin,goal,terminal_pitch):
        robot=self.robot
        start=np.array(state['feedback'])[:,0]
        pitch=float(robot.native.angles(state)[1:4].sum())
        end_pitch=pitch if terminal_pitch is None else terminal_pitch
        try:
            target=self.pulse_goal(state,goal,end_pitch)
            self.check_joint_segment(start,target,origin,goal)
            return [(goal,target)]
        except (ValueError,RuntimeError):
            # A joint-space chord can bend away from a vertical or narrow
            # approach. Keep the intermediate poses where the curve needs them.
            pass

        count=max(2,int(np.ceil(np.linalg.norm(goal-origin)/.025)))
        samples=[(origin,start)]
        for i,point in enumerate(np.linspace(origin,goal,count+1)[1:],1):
            target=self.pulse_goal(state,point,pitch+(end_pitch-pitch)*i/count)
            angles=np.rint(target*robot.native.slope+robot.native.intercept).astype(int)
            state={**state,'feedback':np.c_[target,angles].tolist()}
            samples.append((point,target))
        route=[]
        current=0
        while current<count:
            origin,start=samples[current]
            for next_index in range(count,current,-1):
                point,target=samples[next_index]
                try:
                    self.check_joint_segment(start,target,origin,point)
                except ValueError:
                    continue
                route.append((point,target))
                current=next_index
                break
            else:
                raise MotionRefused('无法在当前姿态规划可执行的移动轨迹')
        return route

    def preview_path(self,state,origin,goal,terminal_pitch):
        route=self.plan_motion(state,origin,goal,terminal_pitch)
        _,target=route[-1]
        angles=np.rint(target*self.robot.native.slope+self.robot.native.intercept).astype(int)
        return {**state,'feedback':np.c_[target,angles].tolist()},len(route)

    def preview(self):
        state=self.robot.state()
        origin=np.array(state['tcp'])/1000
        _,count=self.preview_path(state,origin,self.goal,self.terminal_pitch)
        emit(phase='path_checked',goal=self.goal.tolist(),segments=count)

    def ensure_control(self,state):
        self.robot.check_joint_readiness(state)
        first=not self.robot.owned
        self.robot._claim_control()
        if first:
            emit(phase="control_claimed",note="已取得机械臂控制权，任务期间持续发送心跳。")

    @staticmethod
    def tracking_axis(state):
        reason=str(state.get('result'))
        return next((i for i in range(5) if reason.startswith(f'J{i+1} 跟踪偏差')),None)

    @staticmethod
    def reached_with_joint_residual(state,point,target):
        axis=Hover.tracking_axis(state)
        if axis is None:
            return False
        actual=np.array(state['feedback'])[:,0]
        error=np.abs(target-actual)
        return (error[axis]<=20 and np.all(np.delete(error,axis)<=12)
                and np.linalg.norm(np.array(state['tcp'])/1000-point)<=.015)

    @staticmethod
    def can_adjust_near_waypoint(state,point,target):
        """Limit replanning to a tracking stop near the commanded endpoint."""
        if Hover.tracking_axis(state) not in (1,2,3):
            return False
        error=np.abs(target-np.array(state['feedback'])[:,0])
        return (np.max(error[:4])<=36 and np.max(error[4:])<=12
                and np.linalg.norm(np.array(state['tcp'])/1000-point)<=.030)

    def plan_joint_relief(self,state,point,planned,axis):
        """Hold the lagging planar joint while solving the same TCP waypoint."""
        robot=self.robot
        native=robot.native
        measured=np.array(state['feedback'])[:,0]
        actual=np.array(state['tcp'])/1000
        angles=native.angles(state)
        pitch=float(((planned*native.slope+native.intercept)/10)[1:4].sum())
        candidates=[]
        for offset in np.arange(-5,5.1,.5):
            reference=angles.copy()
            reference[3]=pitch+offset-reference[1]-reference[2]
            try:
                solutions=inverse(point,reference,native.parameters)
            except ValueError:
                continue
            for solution in solutions:
                target=native.pulses(solution)
                if abs(target[axis]-measured[axis])>10:
                    continue
                target[axis]=measured[axis]
                target[4:]=measured[4:]
                native_angles=(target*native.slope+native.intercept)/10
                error=float(np.linalg.norm(forward(native_angles,native.parameters)[:3,3]-point))
                if error>.005 or abs(native_angles[1:4].sum()-pitch)>5:
                    continue
                try:
                    self.check_joint_segment(measured,target,actual,point)
                except ValueError:
                    continue
                candidates.append((error,float(np.linalg.norm(target-measured)),target))
        return min(candidates,key=lambda candidate:candidate[:2])[2] if candidates else None

    def execute_segment(self,state,command,*,point=None,allow_adjustment=False):
        robot=self.robot
        if point is None:
            angles=(command*robot.native.slope+robot.native.intercept)/10
            point=forward(angles,robot.native.parameters)[:3,3]
        angles=robot.check_joint_command(state,command)
        if not robot.owned or not state['armed']:
            self.ensure_control(state)
        try:
            robot.post("move-joints",{"angles":angles,"completion_tolerance_ticks":12})
        except MotionRefused as exc:
            latest=robot.state()
            if not latest["armed"] and latest.get("result"):
                raise MotionRefused(latest["result"]) from exc
            raise
        current=np.array(state['feedback'])[:,0]
        timeout=max(8,5+np.max(np.abs(command-current))/75)

        def settled_or_adjustable(feedback):
            return (self.reached_with_joint_residual(feedback,point,command)
                    or (allow_adjustment and self.can_adjust_near_waypoint(feedback,point,command)))

        return robot.wait_motion(timeout=timeout,accept_stopped=settled_or_adjustable)

    def move(self):
        r=self.robot
        state=r.state()
        r.check_joint_readiness(state)
        origin=np.array(state["tcp"])/1000
        if np.linalg.norm(self.goal-origin)<=.015 and self.terminal_pitch is None:
            return {"reached":True,"actual_xyz":origin.tolist(),"error_mm":float(np.linalg.norm(self.goal-origin)*1000)}
        route=self.plan_motion(state,origin,self.goal,self.terminal_pitch)
        emit(phase='path_checked',goal=self.goal.tolist(),segments=len(route))
        for leg,(point,pulses) in enumerate(route,1):
            state=r.state()
            r.check_joint_readiness(state)
            actual=np.array(state["tcp"])/1000
            current=np.array(state["feedback"])[:,0]
            command=None
            if 12<abs(pulses[2]-current[2])<=36 and np.linalg.norm(actual-point)<=.030:
                command=self.plan_joint_relief(state,point,pulses,axis=2)
            if command is None:
                command=pulses.copy()
                command[2]-=int(np.clip(pulses[2]-current[2],-6,6))
                try:
                    self.check_joint_segment(current,command,actual,point)
                except ValueError:
                    command=pulses
                    self.check_joint_segment(current,command,actual,point)
            state=self.execute_segment(state,command,point=point,allow_adjustment=True)
            if not state['armed'] and not self.reached_with_joint_residual(state,point,command):
                axis=self.tracking_axis(state)
                command=self.plan_joint_relief(state,point,pulses,axis=axis)
                if command is None:
                    raise MotionRefused(f"{state['result']}。按当前位置无法补偿到目标路点")
                emit(phase='joint_replan',note=f'按实测姿态重算路径，保持 J{axis+1}，由其余关节补偿。',
                     actual_xyz=(np.array(state['tcp'])/1000).tolist(),goal=point.tolist())
                state=self.execute_segment(state,command,point=point)
            actual=np.array(state['tcp'])/1000
            emit(phase='physical_waypoint',leg=leg,actual_xyz=actual.tolist(),
                 error_mm=float(np.linalg.norm(actual-point)*1000),settled_joint_residual=not state['armed'])
        actual=np.array(state["tcp"])/1000
        error_mm=float(np.linalg.norm(self.goal-actual)*1000)
        if error_mm>15:
            raise MotionRefused(f"机械臂已停稳，末端距目标 {error_mm:.1f} mm")
        return {"reached":True,"actual_xyz":actual.tolist(),"error_mm":error_mm}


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
