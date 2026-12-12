"""One supervised, coarse hover requested by the onsite operator.

Uses Fast-RUA's conversation, Python sandbox and robot RPC. This operation
validates a target above an object; it does not certify calibration or grasp.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import cv2
import httpx
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nexarm_fastrua import enable_upstream
from nexarm_fastrua.cli import load_config
from nexarm_fastrua.console import (Console, MotionRefused, SettledShortfall, TrajectoryIncomplete,
                                   joint_motion_timeout, motion_failure_matches)
from nexarm_fastrua.cameras import Cameras
from nexarm_fastrua.grasp_geometry import block_grasp
from nexarm_fastrua.run_evidence import measure_region, full_mask
from nexarm_fastrua.aperture import placement
from nexarm_fastrua.oriented_grasp import oriented_contact
from nexarm_fastrua.tabletop_tools import measure_handle
from nexarm_fastrua.target_order import choose_target, refined_target
from nexarm_fastrua.visual_transfer import segment_target, parts as visual_parts
from nexarm_fastrua.native_kinematics import inverse,forward
from nexarm_fastrua.remote_kernel import RemoteKernel
from nexarm_fastrua.real_trace import emit,picture as trace_picture

enable_upstream()
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.vision.sam3_client import Sam3Client


PICK_LABELS={'blue block':'蓝色积木','green block':'绿色积木','red cylinder':'红色圆柱','pink puck':'粉色圆块'}


class ScenePoseError(RuntimeError):
    """The detected tabletop object cannot be localized in the calibrated workspace."""


def forward_positions(angles_deg,parameters):
    """Vectorized translation from native_kinematics.forward for interpolated paths.

    Keep planning helpers out of the calibration-signed firmware pose module.
    """
    q=np.radians(np.asarray(angles_deg,float))
    p=np.asarray(parameters,float)
    if q.ndim!=2 or q.shape[1]!=6 or p.shape!=(9,) or not np.isfinite(q).all() or not np.isfinite(p).all():
        raise ValueError("Expected a path of six native angles and nine firmware geometry values")
    yaw,a,elbow,wrist=q[:,0],q[:,1],q[:,2],q[:,3]
    b,c=a+elbow,a+elbow+wrist
    radial=p[1]*np.cos(a)+p[2]*np.sin(a)+p[3]*np.cos(b)+p[4]*np.sin(b)+p[5]*np.cos(c)+p[6]*np.sin(c)
    z=p[0]+p[1]*np.sin(a)-p[2]*np.cos(a)+p[3]*np.sin(b)-p[4]*np.cos(b)+p[5]*np.sin(c)-p[6]*np.cos(c)
    return np.stack((radial*np.cos(-yaw),radial*np.sin(-yaw),z),axis=-1)/1000


def container_footprint(detections):
    """Fill the projected outline so the open mouth counts as inside."""
    if not detections:
        return None
    mask=max(detections,key=lambda item:item.score).mask.astype(np.uint8)
    pixels=cv2.findNonZero(mask)
    if pixels is None or len(pixels)<3:
        return None
    outline=np.zeros_like(mask)
    cv2.fillConvexPoly(outline,cv2.convexHull(pixels),1)
    return outline.astype(bool)


def outside_container(detections,footprint):
    if footprint is None:
        return detections
    return [item for item in detections
            if (item.mask&footprint).sum()/max(1,item.mask.sum())<=.3]


def matching_masks(left,right):
    union=np.count_nonzero(left|right)
    return bool(union and np.count_nonzero(left&right)/union>=.85)


def match_target_colour(rgb,masks,external_rgb,external_mask):
    reference=cv2.cvtColor(external_rgb,cv2.COLOR_RGB2LAB)[:,:,1:]
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)[:,:,1:]
    colour=np.median(reference[external_mask],axis=0)
    ranked=sorted(((float(np.linalg.norm(np.median(lab[item.mask],axis=0)-colour)),item)
                   for item in masks),key=lambda pair:pair[0])
    if ranked[0][0]<=23 and ranked[1][0]-ranked[0][0]>=12:
        return [ranked[0][1]]
    return masks


def locate(console,cameras,config,*,block='green block',destination='green container',grasp_refinement=False,
           require_grasp=False,frame=None,right_to_left=False,regions=None,reference=None):
    if frame is None:
        frame=cameras.capture('head',refresh=True)
    _,transform=cameras.calibration(frame=frame)
    k=frame.metadata['intrinsics']
    measurement=None
    mouths=[]
    if regions is not None:
        masks,containers=[regions[0]],[regions[1]]
    else:
        with Sam3Client(config['sam3_url'],timeout_s=30) as sam:
            masks=segment_target(sam,frame.rgb,block,wrist=True,refinement=grasp_refinement)
            containers=[] if grasp_refinement else segment_target(sam,frame.rgb,destination,wrist=True)
            if containers:
                measurement,containers,mouths=placement(sam,frame,transform,containers,
                                                       destination!='green container',sources=masks)
    trace_picture(frame.rgb,f'SAM3 · {block} · D405',masks=masks)
    if not grasp_refinement:
        trace_picture(frame.rgb,f'SAM3 · {destination}',masks=containers)
    if mouths:
        trace_picture(frame.rgb,'SAM3 · 放置区域内沿',masks=mouths)
        # The same shape term may have returned the receiving body as a pick.
        masks=outside_container(masks,container_footprint(containers))
        if measurement:
            emit(phase='perception',note='已分离抓取物和放置区域，使用开口边沿的实测深度。',
                 rim_samples=measurement[1],center_xyz=measurement[0]['center'])
    # Two prompts can label the same region. Do not treat that region as
    # evidence for a container pose or for a block inside the container.
    conflicting=[item for item in containers if any(matching_masks(item.mask,part.mask) for part in masks)]
    if conflicting:
        separate=[item for item in containers if not any(item is match for match in conflicting)]
        if separate and max(item.mask.sum() for item in separate)>2*max(item.mask.sum() for item in conflicting):
            containers=separate
            conflicting=[]
    if conflicting and destination=='green container' and block in PICK_LABELS:
        with Sam3Client(config['sam3_url'],timeout_s=30) as sam:
            prompt={'red cylinder':'red cylindrical block','pink puck':'pink round puck'}.get(block,block.replace(' block',' foam block'))
            parts=sam.segment(frame.rgb,text=prompt,min_score=.6)
            bins=sam.segment(frame.rgb,text='open green square metal tin',min_score=.6)
        if parts and bins and not any(matching_masks(part.mask,bin_.mask) for part in parts for bin_ in bins):
            masks,containers=parts,bins
            trace_picture(frame.rgb,f'SAM3 · {block} · 复核',masks=masks)
            trace_picture(frame.rgb,'SAM3 · 开口金属容器 · 复核',masks=containers)
            conflicting=[]
    if conflicting:
        masks=[part for part in masks if not any(matching_masks(item.mask,part.mask) for item in conflicting)]
        containers=[item for item in containers if not any(item is conflict for conflict in conflicting)]
        emit(phase='perception',note='抓取物与放置目标分割重合，需用不同视角重新确认。')
    frame.metadata.pop('scene_container',None)
    if not mouths and (measurement is None or not any(b is measurement[3] for b in containers)):
        measurement=measure_region(frame,transform,containers,destination!='green container')
    if measurement:
        frame.metadata['scene_container']=measurement[0]
        containers=[measurement[3]]
    footprint=container_footprint(containers)
    outside_masks=outside_container(masks,footprint)
    tool=visual_parts(block)[1] in ('screwdriver','yellow screwdriver')
    inside=len(masks)-len(outside_masks)
    distinct=[]
    for item in sorted(outside_masks,key=lambda m:m.score,reverse=True):
        if not any(matching_masks(item.mask,other.mask) for other in distinct):
            distinct.append(item)
    outside_masks=distinct
    if require_grasp and not containers and len(distinct)>1 and not tool:
        complete=[m for m in distinct if full_mask(m.mask)]
        if complete:
            outside_masks=complete
    if len(outside_masks)>1 and not grasp_refinement and not tool:
        external=cameras.capture('external')
        with Sam3Client(config['sam3_url'],timeout_s=30) as sam:
            candidates=segment_target(sam,external.rgb,block)
            ext_bins=segment_target(sam,external.rgb,destination)
        external_masks=outside_container(candidates,container_footprint(ext_bins))
        if len(external_masks)==1:
            matched=match_target_colour(frame.rgb,outside_masks,external.rgb,external_masks[0].mask)
            if len(matched)==1:
                emit(phase='perception',note='按外部相机中同一目标的颜色排除腕部视角的误分割。',block=block)
                outside_masks=matched
    if inside:
        emit(phase='pick_candidates_filtered',note=f'按完整容器轮廓排除 {inside} 个容器内的候选目标')
    objects=[]
    rejected=[]
    for mask in outside_masks:
        if reference is not None and not full_mask(mask.mask):
            continue
        interior=cv2.erode(mask.mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        valid=np.isfinite(frame.depth)&(frame.depth>.08)&(frame.depth<1)
        if (interior & valid).sum()<30:
            interior=cv2.erode(mask.mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        y,x=np.where(interior & valid)
        z=frame.depth[y,x]
        points=np.c_[(x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z]
        points=points@transform[:3,:3].T+transform[:3,3]
        def oriented(contact):
            if len(points)<30:
                return contact
            return oriented_contact(points,contact,config['table_z_m'],config.get('minimum_tcp_clearance_m',.01))
        if tool:
            try:
                obj=measure_handle(mask.mask,frame.depth,k,transform,config['table_z_m'],
                                   config.get('minimum_tcp_clearance_m',.01),footprint)
            except ValueError as error:
                rejected.append(str(error))
                continue
            if obj['grasp'] is not None:
                obj['grasp']=oriented(obj['grasp'])
            obj.update(score=float(mask.score),pixel_box=list(map(int,mask.box)))
            objects.append(obj)
            continue
        if len(x)<30:continue
        top=float(np.percentile(points[:,2],90))
        upper=points[points[:,2]>=top-.004]
        center=np.median(upper,axis=0)
        grasp=oriented(block_grasp(points,config['table_z_m'],config.get('minimum_tcp_clearance_m',.01)))
        objects.append({'center':center.tolist(),'top_z':top,'grasp':grasp,
                        'score':float(mask.score),'pixel_box':list(map(int,mask.box))})
    if rejected:
        emit(phase='perception',note='手柄复核：'+'；'.join(rejected))
    if not objects:
        if rejected:
            raise ScenePoseError('；'.join(rejected))
        if grasp_refinement:
            raise ScenePoseError('悬停视角没有获得目标的有效原生深度。')
        target=PICK_LABELS.get(block,block)
        if outside_masks:
            raise ScenePoseError(f'D405 识别到{target}，但目标没有足够的有效深度')
        external=cameras.capture('external',refresh=True)
        with Sam3Client(config['sam3_url'],timeout_s=30) as sam:
            seen=segment_target(sam,external.rgb,block)
            bins=segment_target(sam,external.rgb,destination) if seen else []
        trace_picture(external.rgb,f'SAM3 · {block} · 外部相机',masks=seen,camera='external')
        if outside_container(seen,container_footprint(bins)):
            raise ScenePoseError(f'外部相机识别到容器外的{target}，腕部 D405 当前未看到它')
        if conflicting or any(matching_masks(item.mask,part.mask) for item in bins for part in seen):
            raise ScenePoseError(f'{target}与容器分割重合，当前位置无法区分')
        if seen or masks:
            raise RuntimeError(f'当前只在容器内识别到{target}')
        raise ScenePoseError(f'两路相机当前均未确认{target}。')
    table_z=config['table_z_m']
    on_table=[item for item in objects if table_z-.020<=item['top_z']<=table_z+.200]
    if not on_table:
        height=max(item['top_z'] for item in objects)-table_z
        raise ScenePoseError(f'D405 定位与桌面高度不一致（目标高出桌面约 {height*1000:.0f} mm）')
    objects=on_table
    selected=max(objects,key=lambda o:o['top_z'])
    if require_grasp:
        feasible=[item for item in objects if item['grasp'] is not None]
        if reference is not None:
            same=refined_target(feasible,reference)
            if same is None:
                raise ScenePoseError('重新取景后未在原位置确认同一件物体')
            feasible=[o for o in feasible if o['grasp'] is same]
        selected_grasp=choose_target(feasible,right_to_left)
        if selected_grasp is not None:
            selected=selected_grasp
            objects=[selected]
            if len(feasible)>1:
                direction='从右到左' if right_to_left else '从左到右'
                emit(phase='pick_candidates_filtered',block=block,
                     note=f'发现 {len(feasible)} 个可抓目标，按腕部画面{direction}选取当前一件，悬停时锁定原抓取点。',
                     candidates=len(feasible),pixel_box=selected['pixel_box'],
                     grasp_xyz=selected['grasp']['grasp_xyz'],score=selected['score'])
            if tool:
                emit(phase='perception',note=f"已选定一个手柄，实测高出局部桌面 {selected['height_mm']:.1f} mm，"
                     f"有效深度 {selected['depth_points']} 点。",candidates=len(feasible))
        else:
            if tool:
                height=max(item['height_mm'] for item in objects)
                raise ScenePoseError(f'已取得手柄三维位置，局部高度 {height:.1f} mm，保留桌面净空后夹持空间不足')
            height=(selected['top_z']-table_z)*1000
            emit(phase='perception',note=f'当前视角测得目标相对桌面高 {height:.1f} mm，尚未取得有效夹持截面。',
                 block=block,height_mm=height)
            raise ScenePoseError('当前视角的原生深度不足以确认夹持截面')
    if any(item['grasp'] is not None for item in objects):
        feedback=frame.metadata.get('robot_feedback')
        if feedback:
            emit(phase='target_localized',block=block,view_pulses=[row[0] for row in feedback[:5]])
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
        r=self.robot;start=np.array(state['feedback'])[:,0]
        current=r.native.angles(state).copy()
        if pitch is not None:current[3]=pitch-current[1]-current[2]
        failures=[]
        for q in inverse(point,current,r.native.parameters):
            target=r.native.pulses(q);target[4:]=start[4:]
            try:
                self.check_joint_segment(start,target)
            except ValueError as exc:
                failures.append(str(exc))
                continue
            return target
        raise MotionRefused('原生逆解无法通过路径检查：'+'；'.join(dict.fromkeys(failures)))

    def check_joint_segment(self, start, target, origin=None, goal=None):
        """Enforce collisions and table clearance. Return bend for route ranking."""
        robot=self.robot
        robot.vendor_model.check_path(start,target,robot.vendor_model.joint_limits(start))
        return self.segment_bend(start,target,origin,goal)

    def segment_bend(self,start,target,origin,goal):
        points=self.segment_positions(start,target)
        floor=self.robot.config['table_z_m']+self.robot.config.get('minimum_tcp_clearance_m',.01)
        if np.any(points[:,2]<floor):
            raise ValueError('关节插补会低于桌面净空')
        if origin is None:
            return 0.
        direction=goal-origin
        delta=points-origin
        progress=np.clip((delta@direction)/max(float(direction@direction),1e-12),0,1)
        return float(np.linalg.norm(delta-progress[:,None]*direction,axis=1).max())

    def segment_positions(self,start,target):
        native=self.robot.native
        delta=target-start
        intervals=max(2,int(np.ceil(np.max(np.abs(delta))/8)))
        pulses=start+delta*np.linspace(0,1,intervals+1)[:,None]
        return forward_positions((pulses*native.slope+native.intercept)/10,native.parameters)

    def segment_tcp(self,start,target):
        return iter(self.segment_positions(start,target))

    def plan_motion(self,state,origin,goal,terminal_pitch):
        robot=self.robot
        start=np.array(state['feedback'])[:,0]
        pitch=float(robot.native.angles(state)[1:4].sum())
        end_pitch=pitch if terminal_pitch is None else terminal_pitch
        direct=None
        try:
            target=self.pulse_goal(state,goal,end_pitch)
            # pulse_goal already ran the vendor collision check for this chord.
            bend=self.segment_bend(start,target,origin,goal)
            direct=[(goal,target)]
            if bend<=.008:
                return direct
        except (ValueError,RuntimeError):
            # A joint-space chord can bend away from a vertical or narrow
            # approach. Keep the intermediate poses where the curve needs them.
            pass

        count=max(2,int(np.ceil(np.linalg.norm(goal-origin)/.025)))
        samples=[(origin,start)]
        try:
            for i,point in enumerate(np.linspace(origin,goal,count+1)[1:],1):
                target=self.pulse_goal(state,point,pitch+(end_pitch-pitch)*i/count)
                angles=np.rint(target*robot.native.slope+robot.native.intercept).astype(int)
                state={**state,'feedback':np.c_[target,angles].tolist()}
                samples.append((point,target))
            return self.join_motion_samples(samples)
        except (ValueError,RuntimeError):
            if direct is None:
                raise
            return direct

    def join_motion_samples(self,samples):
        """Rank possible links first, then collision-check the chosen chain."""
        count=len(samples)-1
        # Only this search shares edge results. Each actual command still
        # rechecks the segment starting from fresh feedback in follow_route.
        costs={}
        checked=set()
        for end in range(1,count+1):
            point,target=samples[end]
            for begin in range(end):
                origin,start=samples[begin]
                try:
                    bend=self.segment_bend(start,target,origin,point)
                except ValueError:
                    continue
                costs[begin,end]=1+(bend/.008)**2
        while True:
            best={0:(0.,[0])}
            for end in range(1,count+1):
                target=samples[end][1]
                for begin in range(end):
                    if begin not in best or (begin,end) not in costs:
                        continue
                    score,chain=best[begin]
                    score+=costs[begin,end]
                    if len(chain)>1:
                        start=samples[begin][1]
                        a=(start-samples[chain[-2]][1])[:5]
                        b=(target-start)[:5]
                        score+=float(np.minimum(abs(a),abs(b))[a*b<0].sum())/16
                    if end not in best or score<best[end][0]:
                        best[end]=(score,chain+[end])
            if count not in best:
                raise MotionRefused('无法在当前姿态规划可执行的移动轨迹')
            chain=best[count][1]
            for edge in zip(chain,chain[1:]):
                if edge in checked:
                    continue
                begin,end=edge
                try:
                    self.check_joint_segment(samples[begin][1],samples[end][1])
                except ValueError:
                    del costs[edge]
                    break
                checked.add(edge)
            else:
                return [samples[index] for index in chain[1:]]

    def preview_path(self,state,origin,goal,terminal_pitch):
        route=self.plan_motion(state,origin,goal,terminal_pitch)
        _,target=route[-1]
        angles=np.rint(target*self.robot.native.slope+self.robot.native.intercept).astype(int)
        return {**state,'feedback':np.c_[target,angles].tolist()},len(route)

    def preview(self):
        state=self.robot.state()
        origin=np.array(state['tcp'])/1000
        route,_=self.movement_plan(state,origin)
        emit(phase='path_checked',goal=self.goal.tolist(),segments=len(route))

    def movement_plan(self,state,origin):
        return self.plan_motion(state,origin,self.goal,self.terminal_pitch),None

    def ensure_control(self,state):
        self.robot.check_joint_readiness(state)
        first=not self.robot.owned
        self.robot._claim_control()
        if first:
            emit(phase="control_claimed",note="已取得机械臂控制权，任务期间持续发送心跳。")

    def execute_segment(self,state,command):
        robot=self.robot
        current=np.array(state['feedback'])[:,0]
        command=command.copy()
        command[5]=current[5]
        angles=robot.check_joint_command(state,command)
        if not robot.owned or not state['armed']:
            self.ensure_control(state)
        robot.post("move-joints",{"angles":[*angles[:5],None],"completion_mode":"settled_pose"})
        emit(phase='motion_command',stage=getattr(self,'motion_stage',None) or 'observation',
             completion_mode='settled_pose',target_pulses=command.tolist())
        timeout=joint_motion_timeout(np.max(np.abs(command-current)))
        return robot.wait_motion(timeout=timeout,target=command,settle_to_pose=True)

    def move(self):
        r=self.robot
        state=r.state()
        r.check_joint_readiness(state)
        origin=np.array(state["tcp"])/1000
        route,validate_segment=self.movement_plan(state,origin)
        emit(phase='path_checked',goal=self.goal.tolist(),segments=len(route))
        state=self.follow_route(state,route,validate_segment)
        actual=np.array(state["tcp"])/1000
        error_mm=float(np.linalg.norm(self.goal-actual)*1000)
        return self.motion_result(state,error_mm)

    def motion_result(self,state,error_mm):
        return self.motion_receipt(state,error_mm)

    def motion_receipt(self,state,error_mm):
        return {"settled":True,"goal_xyz":self.goal.tolist(),"actual_xyz":(np.asarray(state['tcp'])/1000).tolist(),
                "error_mm":error_mm}

    def pose_error(self,state,target):
        native=self.robot.native
        goal=forward((target*native.slope+native.intercept)/10,native.parameters)
        actual=forward(native.angles(state),native.parameters)
        relative=goal[:3,:3].T@actual[:3,:3]
        angle=np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))
        return float(np.linalg.norm(actual[:3,3]-goal[:3,3])),float(angle)

    def move_for_observation(self,state,route,validate_segment=None):
        """Use a safe stopped pose as a new camera viewpoint."""
        try:
            state=self.follow_route(state,route,validate_segment)
        except (SettledShortfall,TrajectoryIncomplete) as exc:
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            if not motion_failure_matches(state,exc):
                raise
            measured=np.asarray(state['feedback'])[:,0]
            self.check_joint_segment(measured,measured)
            emit(phase='observation_reposition',note='机械臂已停稳，用当前实测位姿重新取景。',
                 actual_xyz=(np.asarray(state['tcp'])/1000).tolist(),
                 residual_counts=(state.get('fastrua_motion_outcome') or {}).get('residual'))
        self.cameras.invalidate()
        return state

    def join_transit(self,state,route,validate_segment):
        """Remove redundant stops only along the same checked joint/TCP chord."""
        if len(route)<2 or getattr(self,'motion_stage',None) in ('grasp','clear'):
            return route
        start=np.asarray(state['feedback'])[:,0]
        origin=np.asarray(state['tcp'])/1000
        joined=[]
        for point,target in route:
            if joined:
                mid,via=joined[-1]
                chord=(target-start)[:5].astype(float)
                first=(via-start)[:5].astype(float)
                progress=float(first@chord)/max(1.,float(chord@chord))
                straight=(0.<progress<1. and np.max(abs(first-progress*chord))<=2
                          and np.linalg.norm(mid-(origin+progress*(point-origin)))<=.002)
                if straight:
                    try:
                        bend=self.check_joint_segment(start,target,origin,point)
                        if validate_segment:
                            validate_segment(start,target)
                        if bend<=.003:
                            joined[-1]=(point,target)
                            continue
                    except ValueError:
                        pass
                origin,start=mid,via
            joined.append((point,target))
        return joined

    def follow_route(self,state,route,validate_segment=None):
        r=self.robot
        route=self.join_transit(state,route,validate_segment)
        for leg,(point,pulses) in enumerate(route,1):
            segments=[(point,pulses)]
            replanned=False
            while segments:
                state=r.state()
                r.check_joint_readiness(state)
                segment_point,command=segments.pop(0)
                actual=np.array(state['tcp'])/1000
                current=np.array(state['feedback'])[:,0]
                command=command.copy()
                command[5]=current[5]
                try:
                    self.check_joint_segment(current,command)
                    if validate_segment is not None:
                        validate_segment(current,command)
                except ValueError as exc:
                    if replanned:
                        raise MotionRefused(f'后续路径按实测姿态检查失败：{exc}') from exc
                    pitch=float(((pulses*r.native.slope+r.native.intercept)/10)[1:4].sum())
                    segments=self.plan_motion(state,actual,point,pitch)
                    replanned=True
                    emit(phase='joint_replan',goal=point.tolist(),note='从当前实测姿态重新规划剩余路点。')
                    continue
                state=self.execute_segment(state,command)
                r.check_joint_readiness(state)
                measured=np.asarray(state['feedback'])[:,0]
                self.check_joint_segment(measured,measured)
                actual=np.array(state['tcp'])/1000
                outcome=state.get('fastrua_motion_outcome') or {}
                emit(phase='physical_waypoint',leg=leg,goal_xyz=segment_point.tolist(),actual_xyz=actual.tolist(),
                     error_mm=float(np.linalg.norm(actual-segment_point)*1000),
                     tolerance_ticks=outcome.get('tolerance_ticks'),residual_counts=outcome.get('residual'),
                     target_pulses=command.tolist(),
                     actual_pulses=[axis[0] for axis in state['feedback']])
        return state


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
            for turn in itertools.count():
                for number in conversation.trim():
                    conversation.pictures.pop(number,None)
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
