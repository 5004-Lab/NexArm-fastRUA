"""Execute a measured tabletop pick and place with real Fast-RUA tools."""
import json
from pathlib import Path
import sys
import argparse
import re
import time

import cv2
import httpx
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_real_hover import (Hover,Console,Cameras,Sam3Client,Conversation,TOOLS,
                            RemoteKernel,ScenePoseError,container_footprint,load_config,locate,forward,emit,
                            matching_masks,outside_container,segment_target,PICK_LABELS)
from nexarm_fastrua.real_trace import DIRECTORY, picture as trace_picture
from nexarm_fastrua.console import (GRIPPER_OPEN_PULSE,GRIPPER_CLOSE_PULSE,MotionRefused,
                                   SettledShortfall,TrajectoryIncomplete)
from nexarm_fastrua.bridge_motion import PRECISION_TICKS, TRANSIT_TICKS
from nexarm_fastrua.grasp_geometry import container_opening
from nexarm_fastrua.scene_memory import SceneMemory, match_receptacle


class GraspAlignmentError(MotionRefused):
    """The fingers stopped outside the currently measured grasp section."""


REAL_TOOLS=[
    tool if tool['function']['name']!='finish' else {
        'type':'function','function':{
            'name':'finish','description':'Report the result observed on the physical robot.',
            'parameters':{'type':'object','properties':{
                'status':{'type':'string','enum':['success','failed','stuck']},
                'summary':{'type':'string'}},'required':['status','summary']}}}
    for tool in TOOLS
]


def requested_park(task):
    if not task:
        return False
    task=re.sub(r'\s+', '', task.casefold()).rstrip('。！!．.')
    return re.fullmatch(
        r'(?:请)?(?:(?:把|将|让)?(?:机械臂|机器人|真机|nexarm))?'
        r'(?:复位|回位|归位|回零|回原位|回到(?:原位|初始位置|复位位置))'
        r'|(?:reset|park|home)(?:the(?:robot|arm)|nexarm)?|returnhome',
        task,
    ) is not None


def requested_resets(task):
    text=(task or '').casefold()
    clauses=re.split(r'[。；，,;.!！\n]',text)
    reset=r'复位|回位|归位|回零|回(?:到)?(?:原位|初始位置)|\b(?:reset|park|return home)\b'
    positive=[clause for clause in clauses if not re.search(
        r'不要|无需|不用|不必|跳过|不(?:再)?(?:复位|回位|归位|回到)|\bdo not\b|\bwithout\b',clause)]
    before=any(re.search(rf'(?:先|开始前|first|before)[^。]{{0,16}}(?:{reset})|(?:{reset})后再',clause) for clause in positive)
    after=any(re.search(rf'(?:最后|完成后|结束后|然后|finally|after)[^。]{{0,16}}(?:{reset})',clause) for clause in positive)
    return before,after


TARGET_PATTERNS={
    'blue block':r'蓝色?\s*(?:泡沫)?积木|\bblue (?:foam )?block\b',
    'green block':r'绿色?\s*(?:泡沫)?积木|\bgreen (?:foam )?block\b',
    'red cylinder':r'红色?\s*(?:圆柱(?:体|积木)?|积木)|\bred (?:cylinder|block)\b',
    'pink puck':r'粉色\s*(?:圆柱(?:体)?|圆块|圆盘|积木)|\bpink (?:puck|cylinder|block)\b',
}

GREEN_RECEPTACLE_NAMES={
    'green container','open green container','green box','open green box','green bin',
    'open green bin','green receptacle',
}
COUNTED_OBJECTS=r'([一二两三四0-9]+)\s*(?:个|块)\s*(?:积木|物体|物品)'
COLOUR_TARGETS={'绿色':'green block','红色':'red cylinder','蓝色':'blue block',
                '粉色':'pink puck','粉红色':'pink puck'}


def requested_targets(task):
    order=re.search(r'(?:按照|按)\s*((?:(?:粉红色|绿色|红色|蓝色|粉色)\s*[、,，和及与]?\s*){2,})',task)
    if order:
        colours=re.findall(r'粉红色|绿色|红色|蓝色|粉色',order[1])
        labels=[COLOUR_TARGETS[colour] for colour in colours]
        if len(set(labels))==len(labels):
            return labels
    hits=[(match.start(),label) for label,pattern in TARGET_PATTERNS.items()
          if (match:=re.search(pattern,task.lower()))]
    return [label for _,label in sorted(hits)]


def is_pick_place(task):
    text=task.lower()
    if not re.search(r'绿色?\s*(?:容器|盒子|盒)|\bgreen (?:container|box|bin)\b',text) or not re.search(r'放|投|\bplace\b|\bput\b|\bdrop\b',text):
        return False
    if re.search(r'^\s*(?:请\s*)?(?:观察|查看|看一下|确认|check if\b)',text) or re.search(
            r'(?:是否|有没有)\s*(?:已经)?放|(?:不要|别)\s*(?:抓|夹|拿|放|把)|\bdo not (?:pick|grasp|place|put|drop)\b',text):
        return False
    if re.search(r'抓|夹|拿|\bpick\b|\bgrasp\b',text):
        return True
    delivery=re.search(r'(?:把|将)[^。！？\n]*(?:放进|放入|放到|投入)|依次(?:放进|放入|放到)|\b(?:put|place|drop)\b',text)
    return bool(delivery and (requested_targets(task) or re.search(COUNTED_OBJECTS,text)
                              or re.search(r'剩余|其余|全部|所有|逐个',text)))


def requested_block(task):
    """Recognize a single supported pick/place target."""
    if task is None:
        return 'green block'
    targets=requested_targets(task)
    return targets[0] if len(targets)==1 and is_pick_place(task) else None


def requested_batch(task):
    if not task or not is_pick_place(task):
        return None
    targets=requested_targets(task)
    match=re.search(COUNTED_OBJECTS,task)
    digits={'一':1,'二':2,'两':2,'三':3,'四':4}
    count=None if match is None else (int(match.group(1)) if match.group(1).isdigit() else digits.get(match.group(1)))
    if len(targets)>1 or (count is not None and count>1) or re.search(r'剩余|其余|全部|所有|逐个',task):
        return targets,count
    return None


def resolve_transfer(config,task):
    """Ask Fast-RUA for the ordered SAM3 descriptions of a tabletop transfer."""
    from nexarm_fastrua.model_runtime import ensure_models

    ensure_models(config['model_url'],lambda phase,note:emit(phase=phase,note=note))
    conversation=Conversation(
        'You are a text-only translator. Extract the requested tabletop source objects and single open destination. '
        'Keep order, color and shape. Provide only English JSON with keys targets and destination. '
        'For an unnamed group, repeat its category with an ordinal, such as block 1, block 2. '
        'For unclear references, observations, prohibitions or unsupported actions, return empty targets '
        'and an empty destination. Reset before or after a transfer is supported. Do not move anything.')
    conversation.user('把蓝色杯子放进红色盒子')
    conversation.assistant('{"targets":["blue cup"],"destination":"open red box"}',[])
    conversation.user('Text only, translate and extract the object and destination: '+task)
    with httpx.Client(timeout=60,trust_env=False) as api:
        response=api.post(config['model_url']+'/v1/chat/completions',json={
            'model':config['model'],'messages':conversation.wire(),
            'temperature':0,'max_tokens':256}).raise_for_status().json()
    message=response['choices'][0]['message']
    try:
        plan=json.loads(message['content'])
    except (KeyError,TypeError,ValueError):
        return None
    if not isinstance(plan,dict):
        return None
    targets=plan.get('targets')
    destination=plan.get('destination')
    if (isinstance(targets,list) and 1<=len(targets)<=8 and isinstance(destination,str)
            and all(isinstance(label,str) and 0<len(label.strip())<=120 for label in [*targets,destination])):
        targets=[label.strip().casefold() for label in targets]
        destination=destination.strip().casefold()
        if len(set(targets))==len(targets) and destination not in targets:
            emit(phase='task_plan',note='Fast-RUA 已解析物体顺序和目标容器。',targets=targets,destination=destination)
            return targets,destination
    return None


def transfer_instruction(task):
    text=task.casefold()
    if re.search(r'(?:是否|有没有)\s*(?:已经)?放|(?:不要|禁止|别)\s*(?:抓|夹|拿|放|把|将|移动)|\bdo not (?:pick|grasp|place|put|drop)\b',text):
        return False
    return bool(re.search(r'(?:抓|夹|拿|把|将|\bpick\b|\bgrasp\b|\bput\b|\bplace\b|\bdrop\b)',text)
                and re.search(r'放|投|\bput\b|\bplace\b|\bdrop\b',text))


def tabletop_inventory(robot,targets=None,*,destination='green container',right_to_left=False):
    camera=Cameras(robot,robot.config).capture('external',refresh=True)
    with Sam3Client(robot.config['sam3_url'],timeout_s=15) as sam:
        bins=sam.segment(camera.rgb,text=destination,min_score=.6)
        footprint=container_footprint(bins)
        if footprint is None:
            raise ScenePoseError('外部相机未确认目标容器，无法核对剩余物体')
        category=outside_container(segment_target(sam,camera.rgb,'block'),footprint) if targets is None else None
        if category is not None:
            trace_picture(camera.rgb,'SAM3 · 桌面物体清单',masks=category,camera='external')
        candidates=[]
        for label in targets or PICK_LABELS:
            masks=segment_target(sam,camera.rgb,label)
            outside=outside_container(masks,footprint)
            target_name=PICK_LABELS.get(label,label)
            trace_picture(camera.rgb,f'SAM3 · 容器外 · {target_name}',masks=outside,camera='external')
            if category is not None:
                outside=[item for item in outside if item.score>=.78
                         or any(matching_masks(item.mask,part.mask) for part in category)]
            if len(outside)>1:
                raise ScenePoseError(f'桌面有多个{target_name}，当前任务无法唯一指定')
            if outside:
                candidate=outside[0]
                if any(matching_masks(candidate.mask,prior.mask) for _,prior in candidates):
                    raise ScenePoseError('多个物体名称匹配了同一个目标，需要明确区分')
                candidates.append((label,candidate))
    return [label for label,_ in sorted(candidates,key=lambda item:item[1].box[0]+item[1].box[2],reverse=right_to_left)]


def is_unlabelled_group(targets):
    return bool(targets) and all(re.fullmatch(r'(?:.+\s)?(?:block|object|item|piece)\s+#?\d+',label) for label in targets)


def return_to_initial(robot,*,when,empty=False):
    state=robot.state()
    robot.check_joint_readiness(state)
    actual=np.asarray(state['feedback'])[:,0]
    target=np.asarray(robot.vendor_model.SETUP['park_positions'])
    if empty and abs(actual[5]-GRIPPER_OPEN_PULSE)>12:
        raise MotionRefused('夹爪未确认张开，不能自动回到抓放初始位置')
    host=Hover(robot,None,None,[],None,True)
    target=target.copy()
    target[5]=actual[5]

    def at_initial_pose(sample):
        position,orientation=host.pose_error(sample,target)
        if position>.008 or orientation>4:
            return False
        measured=np.asarray(sample['feedback'])[:,0]
        host.check_joint_segment(measured,measured)
        emit(phase='park_complete',note='末端位置与姿态已回到预设初始范围。',when=when,
             actual_xyz=(np.asarray(sample['tcp'])/1000).tolist(),target_pulses=target[:5].tolist(),
             actual_pulses=measured[:5].tolist(),residual_counts=int(np.max(np.abs(target[:5]-measured[:5]))),
             error_mm=position*1000,orientation_error_deg=orientation)
        return True

    if at_initial_pose(state):
        return state

    def tolerance_for(sample,goal):
        origin=np.asarray(sample['feedback'])[:,0]
        host.check_joint_segment(origin,goal)
        if not empty:
            return PRECISION_TICKS
        return host.segment_tolerance(np.asarray(list(host.segment_tcp(origin,goal))))

    def progress(index,total,phase):
        emit(phase='park_started',note=f'回位 {index}/{total} · {phase}',when=when)

    def accept_pose(sample,goal):
        position,orientation=host.pose_error(sample,goal)
        return position<=.008 and orientation<=4

    emit(phase='park_started',note='按控制台预设姿态规划回位路径。',when=when)
    for attempt in range(2):
        try:
            state=robot.park(progress=progress,tolerance_for=tolerance_for,accept_pose=accept_pose)
        except (SettledShortfall,TrajectoryIncomplete) as exc:
            state=robot.state()
            robot.check_joint_readiness(state)
            if state.get('result')!=str(exc):
                raise
        if at_initial_pose(state):
            return state
        if attempt:
            position,orientation=host.pose_error(state,target)
            raise MotionRefused(f'已停稳，初始位姿尚未达到（末端相差 {position*1000:.1f} mm，姿态相差 {orientation:.1f}°）')
        emit(phase='joint_replan',note='按实测关节位置重新规划一次回位。',when=when)


def recent_pick_view(block):
    if DIRECTORY is None:
        return None
    previous=sorted(DIRECTORY.parent.glob('*/events.jsonl'),reverse=True)
    for path in (p for p in previous[:12] if p.parent!=DIRECTORY):
        try:
            events=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        except (OSError,ValueError):
            continue
        recent=None
        for event in events:
            if event.get('block',block)!=block:
                break
            if event['phase']=='physical_waypoint':
                recent=event.get('actual_pulses')
            if event['phase']=='target_localized':
                return event['view_pulses']
            if recent and event['phase']=='grasp_measured' and 'depth_samples' in event:
                return recent[:5]
    return None


def recent_container_geometry(destination):
    if DIRECTORY is None:
        return
    for path in sorted(DIRECTORY.parent.glob('*/events.jsonl'),reverse=True)[:64]:
        if path.parent==DIRECTORY:
            continue
        try:
            entries=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        except (OSError,ValueError):
            continue
        reference=None
        geometry=[]
        for event in entries:
            if event.get('phase')=='observation' and event.get('camera')=='external':
                reference=event.get('path')
            if (event.get('opening_xy') and event.get('rim_z') is not None and reference
                    and event.get('destination','green container')==destination):
                opening=np.asarray(event['opening_xy'],dtype=float)
                if (opening.ndim!=2 or opening.shape[1]!=2 or len(opening)<3
                        or not np.isfinite(opening).all()):
                    continue
                image=path.parent/(event.get('external_reference') or reference)
                if image.is_file():
                    geometry.append((image,{'center':opening.mean(axis=0).tolist(),'top_z':event['rim_z'],
                                            'opening_xy':opening.tolist()}))
        yield from reversed(geometry)


def locate_for_pick(robot,cameras,config,block,*,automatic,destination='green container',memory=None):
    def measure():
        return locate(robot,cameras,config,block=block,destination=destination,require_grasp=True)

    try:
        return measure()
    except ScenePoseError as exc:
        observation=config.get('observation_pose_pulses')
        if not automatic or observation is None:
            raise
        reason=str(exc)
    if (not isinstance(observation,list) or len(observation)!=5
            or any(type(pulse) is not int for pulse in observation)):
        raise ValueError('观测姿态需要五个实测关节编码器值')
    state=robot.state()
    origin=np.asarray(state['tcp'])/1000
    view_height=config['table_z_m']+.125
    if origin[2]<view_height and state['feedback'][5][0]<=GRIPPER_OPEN_PULSE+12:
        goal=origin.copy()
        goal[2]=view_height
        retreat=PickPlace(robot,cameras,[],origin,goal,None)
        try:
            route=retreat.carry_path(state,goal)
        except (RuntimeError,ValueError):
            emit(phase='path_checked',note='垂直退出路径不可用，改为检查已知观测姿态的接近路线。')
        else:
            emit(phase='observation_reposition',note=f'{reason}。保持夹爪开度，先垂直退出近景后重新测量。',
                 goal=goal.tolist(),segments=len(route))
            retreat.follow_route(state,route,None)
            cameras.invalidate()
            try:
                return measure()
            except ScenePoseError as exc:
                reason=str(exc)
    host=Hover(robot,cameras,None,[],None,True)
    native=robot.native
    planned_views=0
    remembered=memory.position(block) if memory is not None else None
    learned=remembered.get('view_pulses') if remembered else None
    learned=learned or recent_pick_view(block)
    if remembered is not None:
        emit(phase='scene_memory',note='当前视角未定位到目标，使用记忆中的位置恢复观测。',
             target=remembered)
    for candidate in (learned,observation):
        if candidate is None or (candidate is observation and candidate==learned):
            continue
        state=robot.state()
        measured=np.asarray(state['feedback'])[:,0]
        if measured[5]>GRIPPER_OPEN_PULSE+12:
            break
        target=np.asarray([*candidate,measured[5]])
        if np.max(np.abs(target-measured))<=5:
            continue
        tcp=forward((target*native.slope+native.intercept)/10,native.parameters)[:3,3]
        clearance=min(state['tcp'][2]/1000,tcp[2])-.008
        try:
            host.check_joint_segment(measured,target,clearance_z=clearance)
        except ValueError:
            continue
        planned_views+=1
        emit(phase='observation_reposition',note='回到曾取得有效观测的姿态，再用实时 RGB-D 重新定位。',
             view=planned_views,goal=tcp.tolist())
        try:
            host.execute_segment(state,target)
        except SettledShortfall as exc:
            # A view only needs fresh usable depth. Keep the joint arrival
            # receipt as a shortfall and measure at the current stopped pose.
            state=robot.state()
            robot.check_joint_readiness(state)
            if state.get('result')!=str(exc):
                raise
            emit(phase='perception',note='观测关节已停稳，先从实测位置重新取景。',
                 actual_xyz=(np.asarray(state['tcp'])/1000).tolist())
        cameras.invalidate()
        try:
            return measure()
        except ScenePoseError as exc:
            reason=str(exc)
    if remembered is not None:
        state=robot.state()
        origin=np.asarray(state['tcp'])/1000
        point=np.asarray(remembered['position_m']).copy()
        point[2]=max(origin[2],point[2]+.16)
        if abs(state['feedback'][5][0]-GRIPPER_OPEN_PULSE)<=12:
            try:
                route=host.plan_motion(state,origin,point,-80.)
            except (MotionRefused,ValueError):
                pass
            else:
                emit(phase='scene_memory',note='移到上次目标位置上方取景。',target=block,goal=point.tolist())
                try:
                    host.follow_route(state,route,None)
                except SettledShortfall as exc:
                    actual=robot.state()
                    robot.check_joint_readiness(actual)
                    if actual.get('result')!=str(exc):
                        raise
                cameras.invalidate()
                try:
                    return measure()
                except ScenePoseError as exc:
                    reason=str(exc)
    reference=np.asarray(observation)*native.slope[:5]+native.intercept[:5]
    view_pitch=float(np.sum(reference[1:4])/10)
    # Tilt the wrist around the calibrated viewing angle. Holding J3 avoids
    # repeating the loaded shoulder/elbow move that stalled at the park pose.
    for offset in (-6,-20,8):
        state=robot.state()
        measured=np.array(state['feedback'])[:,0]
        angles=native.angles(state).copy()
        angles[3]=view_pitch+offset-angles[1]-angles[2]
        target=measured.copy()
        target[3]=native.pulses(angles)[3]
        if target[3]==measured[3]:
            continue
        try:
            host.check_joint_segment(measured,target)
        except ValueError:
            continue
        planned_views+=1
        emit(phase='observation_reposition',note=f'{reason}。调整腕部视角后重新测量。',
             view=planned_views,pitch_deg=view_pitch+offset)
        host.execute_segment(state,target)
        cameras.invalidate()
        emit(phase='perception',note=f'SAM3 · {block} · 第 {planned_views} 个自动视角')
        try:
            return measure()
        except ScenePoseError as exc:
            reason=str(exc)
    if not planned_views:
        raise ScenePoseError(f'{reason}。当前姿态未找到可执行的腕部观测路径。')
    raise ScenePoseError(f'已尝试 {planned_views} 个自动视角，仍未取得有效三维位置：{reason}。')


class PickPlace(Hover):
    PICK_PITCHES=(-90.,-86.,-94.,-82.,-98.)
    HOVER_PITCHES=(-65.,-70.,-75.,-80.,-85.,-90.,-95.)
    TABLE_SEPARATION_M=.040
    CLEARANCE_MARGIN_M=.015
    CONTACT_POSITION_TOLERANCE_M=.030
    GRASP_LATERAL_M=.007
    GRASP_HEIGHT_M=.008
    NEAR_BASE_M=.185
    RELEASE_INSET_M=.025
    OPEN_PULSE=GRIPPER_OPEN_PULSE
    CLOSE_PULSE=GRIPPER_CLOSE_PULSE

    def __init__(self,robot,cameras,objects,grasp,lift,conversation):
        super().__init__(robot,cameras,grasp,objects,conversation,True)
        self.grasp,self.lift=grasp,lift
        self.grasp_z_window=None
        self.requested_grasp=grasp.copy()
        self.motion_stage=None
        self.refine_at_hover=False
        self.hover_preview=None
        # Lift the same grasp point vertically. The part's lowest point
        # initially rests at the table, so the rise is clearance plus
        # the permitted Cartesian tracking error.
        self.clear=grasp.copy()
        self.clear[2]+=self.TABLE_SEPARATION_M+self.CLEARANCE_MARGIN_M
        self.hover=grasp.copy();self.hover[2]+=.115
        self.place=None;self.closed=False;self.released=False
        self.gripped_at=None
        self.action_count=0
        self.cached_container=None
        self.container_opening=None
        self.container_rim_z=None
        self.container_reference=None
        self.container_reference_rgb=None
        self.place_only=False
        self.resume_place_goal=None
        self.release_only=False
        self.observe_only=False
        self.release_before=None
        self.block='green block'
        self.destination='green container'
        self.memory=None
        self.instruction='Pick the upright green block outside the container and place it in the green container.'

    def route_cost(self,state,route):
        start=np.asarray(state['feedback'])[:,0]
        pulses=np.stack([start,*(target for _,target in route)])
        delta=np.diff(pulses[:,:5],axis=0)
        travel=np.abs(delta).sum(axis=0)
        retracing=travel-np.abs(pulses[-1,:5]-start[:5])
        tiny_steps=np.count_nonzero((np.abs(delta)>0)&(np.abs(delta)<=5),axis=0)
        weights=np.array([.25,1.,1.4,.35,.25])
        return float(weights@(travel+.5*retracing+8*tiny_steps)+12*len(route))

    def planned_state(self,state,route):
        native=self.robot.native
        target=route[-1][1]
        angles=np.rint(target*native.slope+native.intercept).astype(int)
        xyz=forward(angles/10,native.parameters)[:3,3]
        return {**state,'feedback':np.c_[target,angles].tolist(),'tcp':(xyz*1000).tolist()}

    def fixed_elbow_pitches(self,state,goal):
        """Solve the reduced planar arm with the measured elbow held fixed."""
        native=self.robot.native
        p=native.parameters
        pulse=state['feedback'][2][0]
        elbow=np.radians((pulse*native.slope[2]+native.intercept[2])/10)
        upper=complex(p[1],-p[2])+complex(p[3],-p[4])*np.exp(1j*elbow)
        wrist=complex(p[5],-p[6])
        target=complex(np.linalg.norm(goal[:2])*1000,goal[2]*1000-p[0])
        cosine=(abs(target)**2-abs(upper)**2-abs(wrist)**2)/(2*abs(upper)*abs(wrist))
        if not -1<=cosine<=1:
            return ()
        pitches=[]
        for bend in (-np.arccos(cosine),np.arccos(cosine)):
            pitch=np.degrees(np.angle(target)-np.angle(abs(upper)+abs(wrist)*np.exp(1j*bend))+bend-np.angle(wrist))
            pitch=(pitch+180)%360-180
            if -95<=pitch<=-25:
                pitches.append(float(pitch))
        return pitches

    def fixed_elbow_path(self,state,origin,goal):
        """Keep the elbow at its measured angle along the whole path."""
        start=np.asarray(state['feedback'])[:,0]
        elbow=start[2]
        samples=[(origin,start)]
        count=max(2,int(np.ceil(np.linalg.norm(goal-origin)/.025)))
        for point in np.linspace(origin,goal,count+1)[1:]:
            previous,source=samples[-1]
            wrist_pitch=float(self.robot.native.angles(state)[1:4].sum())
            pitches=sorted(self.fixed_elbow_pitches(state,point),key=lambda pitch:abs(pitch-wrist_pitch))
            for pitch in pitches:
                try:
                    target=self.pulse_goal(state,point,pitch)
                    if target[2]!=elbow:
                        continue
                    self.check_joint_segment(source,target,previous,point)
                except (MotionRefused,ValueError):
                    continue
                samples.append((point,target))
                state=self.planned_state(state,[(point,target)])
                break
            else:
                raise MotionRefused('当前姿态没有可保持肘角的直线路径')
        return self.join_motion_samples(samples)

    def travel_pitch(self,state,goal,pitches=None,*,clearance_z=None):
        """Choose a feasible posture with less shoulder and elbow travel."""
        origin=np.asarray(state['tcp'])/1000
        carrying=pitches is None
        if carrying:
            current_pitch=float(self.robot.native.angles(state)[1:4].sum())
            pitches=(*self.fixed_elbow_pitches(state,goal),current_pitch,*range(-90,-34,5))
        best=None
        for pitch in pitches:
            try:
                route=self.plan_motion(state,origin,goal,pitch)
                self.check_carry_height(state,route,clearance_z)
            except (RuntimeError,ValueError):
                continue
            score=self.route_cost(state,route)
            if carrying:
                score+=2*abs(route[-1][1][2]-state['feedback'][2][0])
            if best is None or score<best[0]:
                best=(score,pitch,route)
        if best is None:
            raise RuntimeError('当前关节姿态无法规划经过碰撞检查的搬运路线')
        return best[1],best[2]

    def check_carry_height(self,state,route,clearance_z):
        if clearance_z is None:
            return
        source=np.asarray(state['feedback'])[:,0]
        for _,target in route:
            self.check_joint_segment(source,target,clearance_z=clearance_z)
            source=target

    def carry_path(self,state,goal,pitches=None,*,clearance_z=None):
        origin=np.asarray(state['tcp'])/1000
        try:
            route=self.fixed_elbow_path(state,origin,goal)
            self.check_carry_height(state,route,clearance_z)
            pitch=float(self.robot.native.angles(self.planned_state(state,route))[1:4].sum())
            if pitches is None or min(pitches)<=pitch<=max(pitches):
                return route
        except (MotionRefused,ValueError):
            pass
        return self.travel_pitch(state,goal,pitches,clearance_z=clearance_z)[1]

    def arrival_correction(self,state,error_mm):
        goal=self.goal
        pitches=None
        if self.motion_stage=='clear':
            if self.lifted_distance(state)>=self.TABLE_SEPARATION_M:
                return None
            # Recover the missing vertical clearance over the measured pose.
            goal=np.asarray(state['tcp'],float)/1000
            goal[2]=self.goal[2]
            pitches=self.PICK_PITCHES
        elif self.motion_stage not in ('lift','place') or error_mm>self.CONTACT_POSITION_TOLERANCE_M*1000:
            return None
        try:
            pitch,route=self.travel_pitch(state,goal,pitches)
        except (RuntimeError,ValueError):
            return None
        emit(phase='arrival_correction',note=f'停稳残差 {error_mm:.1f} mm，按最新编码器反馈规划一次到位修正。',
             goal=goal.tolist(),pitch_deg=pitch,segments=len(route))
        return state,route,None

    def lifted_distance(self,state):
        reference=self.gripped_at if self.gripped_at is not None else self.grasp
        return float(state['tcp'][2]/1000-reference[2])

    def segment_tolerance(self,points):
        if self.motion_stage in ('grasp','clear') or super().segment_tolerance(points)==PRECISION_TICKS:
            return PRECISION_TICKS
        if self.closed and (self.gripped_at is None or np.min(points[:,2])<self.gripped_at[2]+self.TABLE_SEPARATION_M):
            return PRECISION_TICKS
        if self.motion_stage=='place':
            if self.container_opening is None or self.gripped_at is None or np.min(points[:,2])<self.transfer_height()+.008:
                return PRECISION_TICKS
            outline=np.asarray(self.container_opening,np.float32)
            if any(cv2.pointPolygonTest(outline,tuple(point[:2]),True)>=-self.TRANSIT_CLEARANCE_M for point in points):
                return PRECISION_TICKS
        return TRANSIT_TICKS

    def transfer_height(self,grasp=None):
        table=self.robot.config['table_z_m']
        rim=table if self.container_rim_z is None else max(table,self.container_rim_z)
        grasp=self.gripped_at if grasp is None else grasp
        overhang=max(0.,grasp[2]-table)
        return rim+overhang+self.robot.config.get('minimum_tcp_clearance_m',.01)

    def motion_result(self,state,error_mm):
        receipt=self.motion_receipt(state,error_mm)
        if self.motion_stage=='grasp' and not self.grasp_aligned(state):
            raise GraspAlignmentError('末端尚未对准实测夹持截面')
        if self.motion_stage=='clear':
            rise=self.lifted_distance(state)
            if rise<self.TABLE_SEPARATION_M:
                raise MotionRefused(f'实际抬高 {rise*1000:.1f} mm，离桌净空不足以继续搬运')
            receipt.update(lifted_mm=round(rise*1000,1),minimum_lift_mm=self.TABLE_SEPARATION_M*1000)
        elif self.motion_stage=='lift' and self.gripped_at is not None and state['tcp'][2]/1000<self.transfer_height():
            raise MotionRefused('实际抬升高度不足以越过容器边缘')
        contact=self.motion_stage in ('grasp','place')
        receipt.update(stage=self.motion_stage,
                       stage_complete=not contact or error_mm<=self.CONTACT_POSITION_TOLERANCE_M*1000)
        if self.motion_stage=='place':
            receipt['release_ready']=self.release_ready(state)
        emit(phase='waypoint_receipt',**receipt)
        return receipt

    def grasp_aligned(self,state):
        actual=np.asarray(state['tcp'])/1000
        if (np.linalg.norm(actual[:2]-self.grasp[:2])>self.GRASP_LATERAL_M
                or abs(actual[2]-self.grasp[2])>self.GRASP_HEIGHT_M):
            return False
        if self.grasp_z_window is not None:
            low,high=self.grasp_z_window
            if not low<=actual[2]<=high:
                return False
        pitch=float(self.robot.native.angles(state)[1:4].sum())
        return min(abs(pitch-option) for option in self.PICK_PITCHES)<=6

    def staged_grasp(self,state,origin,*,previous_pitch=None):
        """Center the open fingers above an inner-workspace target before descending."""
        aligned=self.grasp.copy()
        aligned[2]+=.035
        if origin[2]<=aligned[2]+.008:
            raise MotionRefused('末端高度不足，需先抬高再对准近处目标')
        best=None
        for pitch in self.PICK_PITCHES:
            if previous_pitch is not None and abs(pitch-previous_pitch)<1:
                continue
            try:
                first=self.plan_motion(state,origin,aligned,pitch)
                self.check_carry_height(state,first,aligned[2]-.005)
                centered=self.planned_state(state,first)
                last=self.plan_motion(centered,aligned,self.grasp,pitch)
                source=np.asarray(centered['feedback'])[:,0]
                for _,pulses in last:
                    if any(np.linalg.norm(point[:2]-self.grasp[:2])>.004
                           for point in self.segment_tcp(source,pulses)):
                        raise MotionRefused('最后下探段偏离夹持点的垂直方向')
                    source=pulses
                descent=first+last
                at_grasp=self.planned_state(state,descent)
                separation=self.carry_path(at_grasp,self.clear,self.PICK_PITCHES)
            except (RuntimeError,ValueError):
                continue
            score=self.route_cost(state,descent)+self.route_cost(at_grasp,separation)
            if best is None or score<best[0]:
                best=(score,descent,self.planned_state(at_grasp,separation))
        if best is None:
            raise MotionRefused('靠近底座的目标没有同时满足垂直下探和抬升的轨迹')
        return best[1],best[2]

    def grasp_and_separate(self,state):
        """Select grasp and departure together before descending to the object."""
        origin=np.asarray(state['tcp'])/1000
        if np.linalg.norm(self.grasp[:2])<self.NEAR_BASE_M or np.linalg.norm(origin[:2]-self.grasp[:2])>.016:
            return self.staged_grasp(state,origin)
        try:
            descent=self.fixed_elbow_path(state,origin,self.grasp)
            at_grasp=self.planned_state(state,descent)
            pitch=float(self.robot.native.angles(at_grasp)[1:4].sum())
            if min(self.PICK_PITCHES)<=pitch<=max(self.PICK_PITCHES):
                separation=self.carry_path(at_grasp,self.clear,self.PICK_PITCHES)
                return descent,self.planned_state(at_grasp,separation)
        except (RuntimeError,ValueError):
            pass
        best=None
        for pitch in self.PICK_PITCHES:
            try:
                descent=self.plan_motion(state,origin,self.grasp,pitch)
                at_grasp=self.planned_state(state,descent)
                separation=self.carry_path(at_grasp,self.clear,self.PICK_PITCHES)
            except (RuntimeError,ValueError):
                continue
            score=self.route_cost(state,descent)+self.route_cost(at_grasp,separation)+abs(pitch+90)
            if best is None or score<best[0]:
                best=(score,descent,self.planned_state(at_grasp,separation))
        if best is None:
            raise RuntimeError('当前目标没有同时满足下探和垂直离桌的轨迹')
        return best[1],best[2]

    def approach_plan(self,state,origin):
        # Crossing the base axis can invalidate a Cartesian straight line.
        # For an elevated start, check the controller's joint interpolation
        # from the real start pose while keeping TCP above the hover height.
        clearance_z=self.hover[2]-.005 if origin[2]>=self.hover[2]-.005 else None
        current_pitch=float(self.robot.native.angles(state)[1:4].sum())
        candidates=[]
        failures=[]
        for pitch in dict.fromkeys((current_pitch,*self.HOVER_PITCHES)):
            try:
                if clearance_z is None:
                    route=self.plan_motion(state,origin,self.hover,pitch)
                else:
                    target=self.pulse_goal(state,self.hover,pitch,clearance_z=clearance_z)
                    route=[(self.hover,target)]
            except (ValueError,RuntimeError) as exc:
                failures.append(f'{pitch:.1f}° · {exc}')
                continue
            candidates.append((self.route_cost(state,route),pitch,route))
        for _,pitch,route in sorted(candidates,key=lambda item:item[0]):
            try:
                _,at_clear=self.grasp_and_separate(self.planned_state(state,route))
                lift=self.carry_path(at_clear,self.lift)
                if self.cached_container is not None and self.container_rim_z is not None:
                    raised=self.planned_state(at_clear,lift)
                    self.reachable_release(raised,self.cached_container,self.grasp)
            except (ValueError,RuntimeError) as exc:
                failures.append(f'{pitch:.1f}° · {exc}')
                continue
            return route,clearance_z,pitch
        detail='；'.join(failures[:3])
        hover_mm=' / '.join(f'{v*1000:.1f}' for v in self.hover)
        raise RuntimeError(f'接近规划失败，悬停 TCP {hover_mm} mm。{detail}')

    def move(self):
        try:
            if self.motion_stage in ('clear','place') and self.closed:
                state=self.robot.state()
                self.robot.check_joint_readiness(state)
                receipt=self.usable_stopped_pose(state)
                if receipt is not None:
                    return receipt
            return super().move(accept_nearby=self.motion_stage not in ('grasp','clear','lift','place'))
        except (GraspAlignmentError,SettledShortfall,TrajectoryIncomplete) as exc:
            if self.motion_stage=='grasp' and not self.closed:
                return self.recover_grasp(exc)
            if not self.closed or self.motion_stage not in ('clear','lift','place'):
                raise
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            if state.get('result')!=str(exc):
                raise
            failed=state['fastrua_motion_outcome']
            receipt=self.usable_stopped_pose(state)
            if receipt is not None:
                return receipt
            if self.motion_stage!='clear' and self.lifted_distance(state)<self.TABLE_SEPARATION_M:
                raise
            route,clearance=self.movement_plan(state,np.asarray(state['tcp'])/1000)
            if np.array_equal(route[0][1][:5],failed['target'][:5]):
                raise
            emit(phase='arrival_correction',note='关节已停稳，按实测姿态改用另一条通过检查的搬运路径。',
                 residual_counts=failed['residual'],goal=self.goal.tolist(),segments=len(route))
            try:
                state=self.follow_route(state,route,clearance)
            except (SettledShortfall,TrajectoryIncomplete) as retry:
                state=self.robot.state()
                self.robot.check_joint_readiness(state)
                if state.get('result')==str(retry):
                    receipt=self.usable_stopped_pose(state)
                    if receipt is not None:
                        return receipt
                raise
            return self.motion_result(state,float(np.linalg.norm(self.goal-np.asarray(state['tcp'])/1000)*1000))

    def recover_grasp(self,error):
        state=self.robot.state()
        self.robot.check_joint_readiness(state)
        if ((not isinstance(error,GraspAlignmentError) and state.get('result')!=str(error))
                or abs(state['feedback'][5][0]-self.OPEN_PULSE)>12):
            raise error
        actual=np.asarray(state['tcp'])/1000
        failed=(state.get('fastrua_motion_outcome') or {}).get('target')
        if self.grasp_aligned(state):
            emit(phase='arrival_correction',note='下探停止后，实测位姿仍在夹持截面内。')
            return self.motion_result(state,float(np.linalg.norm(self.goal-actual)*1000))
        view=actual.copy()
        view[2]=max(self.hover[2],actual[2]+.040)
        if np.linalg.norm(view-self.hover)>.030:
            raise error
        route=self.carry_path(state,view)
        emit(phase='arrival_correction',note='下探未对准，抬回观测高度复测同一目标后重新下探。',goal=view.tolist())
        state=self.follow_route(state,route,None)
        self.cameras.invalidate()
        self.prepare_grasp(state,require_fresh=True)
        self.goal=self.grasp
        previous_pitch=None
        if failed is not None:
            native=self.robot.native
            previous_pitch=float(((np.asarray(failed)*native.slope+native.intercept)/10)[1:4].sum())
        route,_=self.staged_grasp(state,np.asarray(state['tcp'])/1000,previous_pitch=previous_pitch)
        state=self.follow_route(state,route,None)
        return self.motion_result(state,float(np.linalg.norm(self.goal-np.asarray(state['tcp'])/1000)*1000))

    def usable_stopped_pose(self,state):
        if self.motion_stage=='place' and self.release_ready(state):
            return self.release_pose_receipt(state)
        if self.motion_stage=='clear' and self.gripped_at is not None:
            actual=np.asarray(state['tcp'])/1000
            delta=np.linalg.norm(actual[:2]-self.gripped_at[:2])
            if self.lifted_distance(state)>=self.TABLE_SEPARATION_M and delta<=.008:
                emit(phase='clearance_verified',note='按实测离桌高度与水平偏移确认搬运净空。',
                     lifted_mm=self.lifted_distance(state)*1000,lateral_mm=delta*1000)
                return self.motion_result(state,float(np.linalg.norm(self.goal-actual)*1000))
        return None

    def movement_plan(self,state,origin):
        if not self.closed and np.linalg.norm(self.goal-self.hover)<.002:
            measured=np.asarray(state['feedback'])[:,0]
            preview=self.hover_preview
            self.hover_preview=None
            if preview is not None and np.max(np.abs(measured-preview[0]))<=2:
                _,route,clearance_z,pitch=preview
            else:
                route,clearance_z,pitch=self.approach_plan(state,origin)
            emit(phase='path_checked',note='接近路径已选择，发出指令前按当前反馈复查。',
                 goal=self.hover.tolist(),pitch_deg=pitch,segments=len(route))
            return route,clearance_z
        if self.motion_stage=='grasp' and not self.closed:
            route,_=self.grasp_and_separate(state)
            return route,None
        if self.motion_stage in ('clear','lift','place') and self.closed:
            pitches=self.PICK_PITCHES if self.motion_stage=='clear' else None
            clearance=self.transfer_height() if self.motion_stage=='place' and self.gripped_at is not None else None
            route=[]
            carry_start=state
            if clearance is not None and origin[2]<clearance+.008:
                if origin[2]<clearance:
                    return self.release_retreat(state,self.goal),None
                raised=origin.copy()
                raised[2]=max(self.goal[2],clearance+.018)
                route=self.carry_path(state,raised,clearance_z=clearance)
                carry_start=self.planned_state(state,route)
            route.extend(self.carry_path(carry_start,self.goal,pitches,clearance_z=clearance))
            elbow=[int(target[2]) for _,target in route]
            emit(phase='carry_planned',note='按实测姿态选择通过路径检查的搬运路线。',
                 goal=self.goal.tolist(),j3_pulses=elbow,segments=len(route))
            return route,clearance
        return super().movement_plan(state,origin)

    def preview_pick(self,state):
        if self.cached_container is None or self.container_opening is None:
            route=self.carry_path(state,self.lift)
            emit(phase='observation_reposition',note='夹取前先取得容器开口深度，并预检送达路线。',
                 goal=self.lift.tolist(),segments=len(route))
            state=self.follow_route(state,route,None)
            self.cameras.invalidate()
            measurement=self.read_container_opening()
            if measurement is None:
                raise ScenePoseError('尚未测到容器开口，无法在夹取前预检放置路径')
            self.remember_container(measurement[0])
            self.container_reference_rgb=self.cameras.capture('external',refresh=True).rgb.copy()
            reference=trace_picture(self.container_reference_rgb,'容器开口测量参考',camera='external')
            emit(phase='container_geometry',opening_xy=self.container_opening,rim_z=self.container_rim_z,destination=self.destination,
                 external_reference=reference)
        route,clearance_z,pitch=self.approach_plan(state,np.asarray(state['tcp'])/1000)
        self.hover_preview=(np.asarray(state['feedback'])[:,0],route,clearance_z,pitch)
        emit(phase='path_checked',note='已预检悬停、下探、离桌、抬升和容器上方放置。',
             goal=self.hover.tolist(),grasp_xyz=self.grasp.tolist(),pitch_deg=pitch,segments=len(route))

    def cached_container_pose(self):
        from PIL import Image
        current=self.cameras.capture('external',refresh=True).rgb
        matched_opening=None
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
            after=sam.segment(current,text=self.destination,min_score=.6)
            if not after:
                raise ScenePoseError('外部相机当前未确认容器位置')
            current_mask=max(after,key=lambda m:m.score).mask
            sources=[]
            if self.cached_container is not None and self.container_opening is not None:
                opening={'center':self.cached_container,'top_z':self.container_rim_z,'opening_xy':self.container_opening}
                if self.container_reference_rgb is not None:
                    sources.append((self.container_reference_rgb,opening))
                elif self.container_reference is not None:
                    sources.append((Path(self.container_reference),opening))
            for reference,opening in [*sources,*list(recent_container_geometry(self.destination))[:3]]:
                rgb=np.asarray(Image.open(reference).convert('RGB')) if isinstance(reference,Path) else reference
                before=sam.segment(rgb,text=self.destination,min_score=.6)
                if not before:
                    continue
                previous_mask=max(before,key=lambda m:m.score).mask
                if previous_mask.shape!=current_mask.shape:
                    continue
                match=match_receptacle(rgb,previous_mask,current,current_mask)
                if match is not None:
                    matched_opening=opening
                    break
            else:
                raise ScenePoseError('当前外部画面无法核对已测容器开口')
        self.remember_container(matched_opening)
        if not match['partially_occluded']:
            self.container_reference_rgb=current.copy()
            reference=trace_picture(current,'容器开口复核',camera='external')
            emit(phase='container_geometry',opening_xy=self.container_opening,rim_z=self.container_rim_z,
                 destination=self.destination,external_reference=reference)
        self.place=self.reachable_release(self.robot.state(),self.cached_container)
        emit(phase='container_scene_memory',place_xyz=self.place.tolist(),**match)
        return {'place_xyz':self.place.tolist(),'source':'measured D405 opening matched in current external RGB',**match}

    def reachable_release(self,state,center,grasp=None):
        grasp=self.gripped_at if grasp is None else grasp
        if grasp is None:
            grasp=self.grasp
        clearance=self.transfer_height(grasp)
        if self.gripped_at is not None and self.release_ready(state):
            return np.asarray(state['tcp'])/1000
        rim=self.container_rim_z if self.container_rim_z is not None else self.robot.config['table_z_m']
        center=np.asarray(center)
        outline=np.asarray(self.container_opening,np.float32)
        origin=np.asarray(state['tcp'])/1000
        if origin[2]<clearance:
            if self.gripped_at is None:
                raise MotionRefused('预检时搬运高度低于容器边缘净空')
            for height in (max(.19,clearance+.025),clearance+.018):
                target=np.array([*origin[:2],height])
                try:
                    self.release_retreat(state,target)
                except (RuntimeError,ValueError):
                    continue
                return target
            raise MotionRefused('末端低于搬运净空，当前姿态无法沿容器开口内侧竖直抬高')
        heights=dict.fromkeys((max(.22,rim+.10,clearance+.018),max(.20,clearance+.018),
                              max(.19,clearance+.018),clearance+.018))
        options=[center]
        for fraction in (.25,.4,.5):
            options.extend(center+fraction*(outline-center))
        candidates=[np.array([*xy,z]) for xy in options
                    if cv2.pointPolygonTest(outline,tuple(xy),True)>=self.RELEASE_INSET_M+.004
                    for z in heights]
        fixed_routes=[]
        for target in candidates:
            if not self.fixed_elbow_pitches(state,target):
                continue
            try:
                route=self.fixed_elbow_path(state,origin,target)
                self.check_carry_height(state,route,clearance)
            except (RuntimeError,ValueError):
                continue
            inset=cv2.pointPolygonTest(outline,tuple(target[:2]),True)
            fixed_routes.append((self.route_cost(state,route)-4000*inset,target))
        if fixed_routes:
            return min(fixed_routes,key=lambda option:option[0])[1]
        # Shorter reach and a lower release height reduce the elbow excursion
        # under load. The clearance floor is still enforced over the full route.
        candidates.sort(key=lambda target:np.linalg.norm(target[:2])+.8*target[2]
                        +.2*np.linalg.norm(target-origin)
                        -.4*cv2.pointPolygonTest(outline,tuple(target[:2]),True))
        for target in candidates:
            try:
                self.carry_path(state,target,clearance_z=clearance)
            except (RuntimeError,ValueError):
                continue
            return target
        raise MotionRefused('容器开口内未找到满足净空和关节行程的放置位置')

    def release_ready(self,state,*,reserve_m=0.):
        if self.container_opening is None or self.gripped_at is None:
            return False
        tcp=np.asarray(state['tcp'])/1000
        inset=cv2.pointPolygonTest(np.asarray(self.container_opening,np.float32),tuple(tcp[:2]),True)
        # The extra travel margin is for chord deviation during interpolation.
        # At a stationary release there is no chord to account for.
        return inset>=self.RELEASE_INSET_M and tcp[2]>=self.transfer_height()+reserve_m

    def release_retreat(self,state,target):
        """Lift in place if a stop left the held object low inside the opening."""
        origin=np.asarray(state['tcp'])/1000
        outline=np.asarray(self.container_opening,np.float32)
        inside=cv2.pointPolygonTest(outline,tuple(origin[:2]),True)
        if (inside<self.RELEASE_INSET_M or np.linalg.norm(origin[:2]-target[:2])>.002
                or target[2]<self.transfer_height()+.008):
            raise MotionRefused('只允许在容器开口内侧竖直抬高以恢复净空')
        route=self.carry_path(state,target)
        self.check_carry_height(state,route,origin[2]-.001)
        self.check_release_inset(state,route)
        return route

    def check_release_inset(self,state,route):
        outline=np.asarray(self.container_opening,np.float32)
        source=np.asarray(state['feedback'])[:,0]
        for _,target in route:
            if any(cv2.pointPolygonTest(outline,tuple(point[:2]),True)<self.RELEASE_INSET_M
                   for point in self.segment_tcp(source,target)):
                raise MotionRefused('补偿轨迹会越过容器开口内侧')
            source=target

    def prepare_release(self,state):
        self.robot.check_joint_readiness(state)
        if self.release_ready(state,reserve_m=.004):
            time.sleep(.18)
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            if self.release_ready(state,reserve_m=.004):
                return state
        if not self.closed or self.gripped_at is None:
            raise MotionRefused('没有已测量的持物位姿，无法补偿松爪位置')
        actual=np.asarray(state['tcp'])/1000
        if actual[2]<self.transfer_height()-.018:
            raise MotionRefused('末端低于容器边缘净空，无法按当前姿态补偿松爪')
        target=actual.copy()
        target[2]=max(.20,self.transfer_height()+.028)
        route=self.release_retreat(state,target)
        clearance=actual[2]-.001
        emit(phase='arrival_correction',note='松爪前检测到末端回落，在容器开口内侧竖直抬高。',
             goal=target.tolist(),actual_xyz=actual.tolist())
        self.action_count+=1
        for point,pulses in route:
            state=self.robot.state()
            self.check_release_inset(state,[(point,pulses)])
            try:
                state=self.follow_route(state,[(point,pulses)],clearance)
            except (SettledShortfall,TrajectoryIncomplete) as exc:
                state=self.robot.state()
                self.robot.check_joint_readiness(state)
                if state.get('result')!=str(exc) or not self.release_ready(state,reserve_m=.004):
                    raise
                break
        time.sleep(.18)
        state=self.robot.state()
        self.robot.check_joint_readiness(state)
        if not self.release_ready(state,reserve_m=.004):
            raise MotionRefused('补偿后实际夹爪仍未进入容器开口的松爪区')
        return state

    def release_pose_receipt(self,state):
        actual=np.asarray(state['tcp'])/1000
        error_mm=float(np.linalg.norm(self.goal-actual)*1000)
        result=self.motion_receipt(state,error_mm)
        result.update(stage='place',stage_complete=True,release_ready=True)
        emit(phase='waypoint_receipt',note='实测末端位于已测容器开口的落料区内，等待实拍确认松爪。',**result)
        return result

    def container(self):
        if self.release_only:
            return {'container_center':self.cached_container,'place_xyz':self.place.tolist(),'source':'previous measured container and current visually inspected release pose; wrist depth is occluded by the held object'}
        if self.resume_place_goal is not None:
            self.place=np.array(self.resume_place_goal)
            return {'place_xyz':self.place.tolist(),'source':'resume the same previously measured and RGB-matched container destination'}
        measurement=self.read_container_opening()
        if measurement is None:
            try:
                return self.cached_container_pose()
            except ScenePoseError:
                if not self.closed or self.gripped_at is None:
                    raise
                return self.observe_container_with_load()
        opening,count,score=measurement
        self.remember_container(opening)
        self.place=self.reachable_release(self.robot.state(),self.cached_container)
        emit(phase='container_measured',place_xyz=self.place.tolist(),score=score,
             opening_xy=self.container_opening,rim_z=self.container_rim_z,destination=self.destination)
        return {'place_xyz':self.place.tolist(),'native_depth_points':count,'note':'Release above the container opening; do not insert into it'}

    def observe_container_with_load(self):
        """Recover a view when the wrist or arm occludes a known receptacle."""
        state=self.robot.state()
        self.robot.check_joint_readiness(state)
        native=self.robot.native
        origin=np.asarray(state['tcp'])/1000
        if self.lifted_distance(state)<self.TABLE_SEPARATION_M or origin[2]<self.transfer_height()+.008:
            raise ScenePoseError('持物高度不足，无法安全调整容器观察视角')
        start_angles=native.angles(state).copy()
        center=self.cached_container
        if center is None:
            center=next((item['center'] for _,item in recent_container_geometry(self.destination)),None)
        away=1 if center is None or np.arctan2(origin[1],origin[0])<np.arctan2(center[1],center[0]) else -1
        clearance=max(origin[2]-.020,self.transfer_height()+.008)
        for turn in (12*away,22*away,-12*away):
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            pulses=np.asarray(state['feedback'])[:,0]
            angles=start_angles.copy()
            angles[0]+=turn
            target=pulses.copy()
            target[0]=native.pulses(angles)[0]
            try:
                self.check_joint_segment(pulses,target,clearance_z=clearance)
            except ValueError:
                continue
            point=forward((target*native.slope+native.intercept)/10,native.parameters)[:3,3]
            emit(phase='observation_reposition',note='机械臂遮挡容器，保持抬升高度调整观察视角。',
                 goal=point.tolist())
            self.action_count+=1
            self.follow_route(state,[(point,target)],clearance)
            self.cameras.invalidate()
            try:
                return self.cached_container_pose()
            except ScenePoseError:
                continue
        raise ScenePoseError('已调整观察视角，仍无法用当前画面确认容器位置')

    def remember_container(self,opening):
        self.cached_container=opening['center'][:2]
        self.container_rim_z=opening['top_z']
        self.container_opening=opening['opening_xy']

    def read_container_opening(self):
        f=self.cameras.capture('head',refresh=True)
        _,t=self.cameras.calibration(frame=f)
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
            masks=sam.segment(f.rgb,text=self.destination,min_score=.6)
        trace_picture(f.rgb,f'SAM3 · {self.destination}',masks=masks)
        if not masks:return None
        mask=max(masks,key=lambda m:m.score)
        interior=cv2.erode(mask.mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        y,x=np.where(interior&np.isfinite(f.depth)&(f.depth>.08)&(f.depth<1))
        if len(x)<100:return None
        z=f.depth[y,x];k=f.metadata['intrinsics'];p=np.c_[(x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z]
        p=p@t[:3,:3].T+t[:3,3]
        opening=container_opening(p,observed_outline=self.destination!='green container')
        return (opening,len(p),float(mask.score)) if opening is not None else None

    def set_jaws(self,state,goal,*,closing=False):
        started=time.monotonic()
        reached=self.robot.move_jaw(state,goal,closing=closing,accept_settled=not closing)
        actual=reached['feedback'][5][0]
        elapsed=round(time.monotonic()-started,2)
        note='接触停稳，保持开度，等待视觉确认夹持。' if reached.get('jaw_contact') else '夹爪已停稳，待相机确认物体状态。'
        emit(phase='gripper_receipt',note=note,goal_pulse=goal,actual_pulse=actual,
             residual_counts=actual-goal,elapsed_s=elapsed)
        return reached

    def prepare_grasp(self,state,*,require_fresh=False):
        actual=np.asarray(state['tcp'])/1000
        if np.linalg.norm(actual-self.hover)>.03:
            raise RuntimeError('请先执行悬停路点，再张开夹爪并下探。')
        if state['feedback'][5][0]>self.OPEN_PULSE+12:
            opened=self.set_jaws(state,self.OPEN_PULSE)
            if opened['feedback'][5][0]>self.OPEN_PULSE+12:
                raise RuntimeError('夹爪张开幅度未到位，已停止下探。')
            emit(phase='gripper_prepared',note='悬停位置夹爪已张开。',actual_pulse=opened['feedback'][5][0])
        try:
            _,objects,_=locate(self.robot,self.cameras,self.robot.config,block=self.block,
                               destination=self.destination,grasp_refinement=True)
        except ScenePoseError as exc:
            if require_fresh or np.linalg.norm(self.grasp[:2])<self.NEAR_BASE_M:
                raise ScenePoseError('近处目标需要在下探前重新取得有效的夹持截面') from exc
            emit(phase='grasp_measured',note=f'悬停复测时腕部视野受限，采用初始 RGB-D 抓取点。{exc}',
                 goal=self.grasp.tolist())
            return
        nearby=[item['grasp'] for item in objects if item['grasp'] is not None
                and np.linalg.norm(np.asarray(item['grasp']['grasp_xyz'])[:2]-self.requested_grasp[:2])<=.035]
        if not nearby:
            raise ScenePoseError('悬停复测未能匹配原目标的有效抓取截面。')
        selected=min(nearby,key=lambda item:np.linalg.norm(np.asarray(item['grasp_xyz'])-self.requested_grasp))
        self.grasp=np.asarray(selected['grasp_xyz'])
        self.grasp_z_window=selected['grasp_z_window_m']
        emit(phase='grasp_measured',note='按悬停复测的木块截面更新夹持点。',
             goal=self.grasp.tolist(),tilt_deg=selected['tilt_deg'],depth_samples=selected['grasp_samples'])

    def grip(self,opening):
        close=opening=='close'
        if opening not in ('open','close'):raise RuntimeError('Use open or close')
        state=self.robot.state()
        actual=np.array(state['tcp'])/1000
        if close and not self.grasp_aligned(state):
            if self.motion_stage!='grasp':
                raise GraspAlignmentError('需要先到达实测夹持位姿')
            self.recover_grasp(GraspAlignmentError('闭合前实测位置偏离夹持截面'))
            state=self.robot.state()
            if not self.grasp_aligned(state):
                raise GraspAlignmentError('重新对准后，实测末端仍在夹持截面之外')
        if not close:
            if self.container_opening is not None:
                state=self.prepare_release(state)
            elif self.place is None or np.linalg.norm(actual-self.place)>self.CONTACT_POSITION_TOLERANCE_M:
                raise RuntimeError('Reach above the measured container before releasing')
            self.release_before=self.cameras.capture('external',refresh=True).rgb.copy()
            trace_picture(self.release_before,'松爪前 · 外部相机',camera='external')
            state=self.robot.state()
            if self.container_opening is not None and not self.release_ready(state,reserve_m=.004):
                state=self.prepare_release(state)
        goal=self.CLOSE_PULSE if close else self.OPEN_PULSE
        self.action_count+=1
        reached=self.set_jaws(state,goal,closing=close)
        pulse=reached['feedback'][5][0]
        self.closed=close;self.released=not close
        if close:
            self.gripped_at=np.array(reached['tcp'])/1000
            if self.memory is not None:
                self.memory.mark(self.block,'grasp_attempted')
        elif self.memory is not None:
            self.memory.mark(self.block,'released',destination=self.destination)
        return {'opening':opening,'goal_pulse':goal,'actual_pulse':pulse,
                'contact_candidate':close and reached.get('jaw_contact',False),
                'holding':None,'requires_visual_verification':True}

    def verify_placement(self):
        if self.release_before is None:
            return None
        before=self.release_before
        state=self.robot.state()
        if state['moving'] or state.get('settling') or not state['connected'] or not state['power_ok']:
            return None
        after=self.cameras.capture('external',refresh=True).rgb
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=10) as sam:
            initial=segment_target(sam,before,self.block)
            placed=segment_target(sam,after,self.block)
            containers=sam.segment(after,text=self.destination,min_score=.6)
        footprint=container_footprint(containers)
        if footprint is None:
            return None
        for candidate in placed:
            pixels=max(1,int(candidate.mask.sum()))
            inside=int((candidate.mask&footprint).sum())/pixels
            unchanged=max((int((candidate.mask&old.mask).sum())/pixels for old in initial),default=0.)
            container_alias=any(matching_masks(candidate.mask,bin_.mask) for bin_ in containers)
            if inside>=.9 and unchanged<=.4 and not container_alias:
                self.release_before=None
                trace_picture(after,'放置视觉验收 · 外部相机',masks=[candidate],camera='external')
                return {'status':'success','summary':'夹爪已张开，外部相机确认新出现的积木位于容器投影内。',
                        'source':'gripper_command_and_fresh_sam3','container_overlap':inside}
        return None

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
        if name=='things':
            return self.memory.describe() if self.memory is not None else []
        if name=='task':
            memory=self.memory.describe() if self.memory is not None else []
            if self.observe_only:
                return {'instruction':self.instruction,'stage':'observation','motion_available':False,'scene_memory':memory}
            if self.closed:
                instruction=f'The {self.block} is already held. Do not pick again. '
                if self.place_only:
                    instruction+=f'Measure {self.destination}, move to its returned place_xyz, inspect, then release.'
                else:
                    instruction+='Use clear_xyz then lift_xyz, observe, and transfer to the measured container.'
                return {'instruction':instruction,'block':self.block,'stage':'place' if self.place_only else 'carry',
                        'clear_xyz':self.clear.tolist(),'lift_xyz':self.lift.tolist(),
                        'place_xyz':self.place.tolist() if self.place is not None else None,'holding_sensor':False,
                        'scene_memory':memory}
            return {'instruction':self.instruction,'block':self.block,'hover_xyz':self.hover.tolist(),
                    'grasp_xyz':self.requested_grasp.tolist(),'clear_xyz':self.clear.tolist(),'lift_xyz':self.lift.tolist(),
                    'position_uncertainty_mm':15,'holding_sensor':False,'scene_memory':memory}
        if name=='measure':
            target=str(args[0]).strip().casefold()
            alias={'pink cylinder':'pink puck','red block':'red cylinder'}.get(target)
            if alias==self.block and target!=self.destination:
                target=alias
            if target==self.destination and not (self.observe_only or self.released):
                return self.container()
            if self.observe_only or target in (self.block,self.destination) or target in PICK_LABELS:
                if not target or len(target)>120:
                    raise ValueError('Provide an object description of up to 120 characters')
                f=self.cameras.capture('external',refresh=True)
                with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
                    masks=segment_target(sam,f.rgb,target)
                    bins=sam.segment(f.rgb,text=self.destination,min_score=.6) if target!=self.destination else []
                trace_picture(f.rgb,f'SAM3 · {target} · 外部相机',masks=masks,camera='external')
                if bins:trace_picture(f.rgb,f'SAM3 · {self.destination} · 外部相机',masks=bins,camera='external')
                region=container_footprint(bins)
                result={'camera':'external','coordinate_frame':'pixels','gripper_open':self.robot.state()['feedback'][5][0]<1250,
                        'objects':[{'box':list(map(int,m.box)),'score':float(m.score),
                                    'in_container_projection':float((m.mask&region).sum()/max(1,m.mask.sum())) if region is not None else None}
                                   for m in masks]}
                remembered=self.memory.position(target) if self.memory is not None and not masks else None
                if remembered is not None:
                    result['last_known_position_m']=remembered['position_m']
                    result['last_seen_at']=remembered['last_seen_at']
                    result['fresh_measurement']=False
                return result
            raise RuntimeError(f'Measure the active target {self.block!r} or destination {self.destination!r}')
        if name=='gripper':
            if self.released or (self.closed and args[1]=='close'):
                raise MotionRefused('当前抓放阶段不允许重复夹取或松爪')
            return self.grip(args[1])
        if name=='goto':
            point=np.asarray(args[1],float)
            waypoints={'hover':self.hover,'grasp':self.requested_grasp,'clear':self.clear,'lift':self.lift,'place':self.place}
            stage=next((key for key,value in waypoints.items() if value is not None and np.linalg.norm(point-value)<.002),None)
            if stage is None:raise RuntimeError('Use one of the measured task waypoints')
            if self.released or (self.closed and stage in ('hover','grasp')) or (self.place_only and stage!='place'):
                raise MotionRefused(f'The object is already held or released. For placement use p = robot.measure({self.destination!r}); robot.goto("left", p["place_xyz"]).')
            self.motion_stage=stage
            self.goal=point
            if stage in ('lift','place'):
                state=self.robot.state()
                if stage=='place' and self.gripped_at is not None:
                    # The checked Cartesian path allows up to 8 mm of chord deviation.
                    if not self.release_ready(state) and point[2]<self.transfer_height()+.008:
                        raise MotionRefused('搬运起点高度不足，请先抬升至容器上方净空')
                self.terminal_pitch=None
                if not self.closed:
                    self.terminal_pitch,_=self.travel_pitch(state,point)
            elif stage=='grasp':
                if self.refine_at_hover and not self.closed and not kwargs.get('dry_run'):
                    self.action_count+=1
                    self.prepare_grasp(self.robot.state())
                self.goal=self.grasp
                args=(args[0],self.grasp.tolist())
                self.terminal_pitch=None
            elif stage=='clear':
                if self.gripped_at is not None:
                    point=self.gripped_at.copy()
                    point[2]+=self.TABLE_SEPARATION_M+self.CLEARANCE_MARGIN_M
                    self.goal=point
                    args=(args[0],point.tolist())
                self.terminal_pitch=None
                if not self.closed:
                    self.terminal_pitch,_=self.travel_pitch(self.robot.state(),point,self.PICK_PITCHES)
            else:
                self.terminal_pitch=None
            self.action_count+=1
            return super().dispatch(name,args,kwargs)
        return super().dispatch(name,args,kwargs)


def run_batch(args,config,batch,*,destination='green container'):
    from nexarm_fastrua.model_runtime import ensure_models
    ensure_models(config['model_url'],lambda phase,note:emit(phase=phase,note=note))
    requested,count=batch
    robot=Console(config)
    memory=SceneMemory(config)
    reset_before,reset_after=requested_resets(args.task)
    try:
        held=requested[0] if args.continue_held and args.resume_grasp and requested else None
        if args.continue_held and held is None:
            raise MotionRefused('续跑连续抓放需要指定首件，并提供实测夹持点')
        if held:
            robot.check_joint_readiness(robot.state())
            if abs(robot.state()['feedback'][5][0]-GRIPPER_OPEN_PULSE)<=12:
                raise MotionRefused('夹爪已张开，不能从持物阶段续跑')
        right_to_left=bool(re.search(r'从右往左|由右到左|right.to.left',args.task or '',re.I))
        targets=requested or tabletop_inventory(robot,destination=destination,right_to_left=right_to_left)
        if not targets or (count is not None and len(targets)!=count):
            count_note=f'任务要求 {count} 个，' if count is not None else ''
            raise ScenePoseError(f'{count_note}当前识别到 {len(targets)} 个符合条件的物体')
        order='' if requested else ('从右到左 · ' if right_to_left else '从左到右 · ')
        emit(phase='batch_plan',note=order+'依次抓放：'+'、'.join(PICK_LABELS.get(target,target) for target in targets),
             targets=targets,destination=destination)
        if held:
            emit(phase='batch_resume',note=f'从仍夹持的{PICK_LABELS.get(held,held)}续跑，后续顺序不变。')
        else:
            require_empty_gripper(robot)
            if reset_before:
                return_to_initial(robot,when='before_batch',empty=True)
        cameras=Cameras(robot,config)
        try:
            initial=cameras.capture('head',refresh=True)
        except (RuntimeError,httpx.HTTPError) as exc:
            emit(phase='scene_memory',note=f'本轮没有可用的初始 RGB-D 画面：{exc}')
        else:
            for label in targets[1:] if held else targets:
                try:
                    frame,objects,_=locate(robot,cameras,config,block=label,destination=destination,frame=initial)
                except (RuntimeError,ValueError,httpx.HTTPError):
                    continue
                if len(objects)==1:
                    memory.observe(label,objects[0],frame)
    finally:
        robot.close()
    for index,target in enumerate(targets,1):
        name=PICK_LABELS.get(target,target)
        emit(phase='batch_item',note=f'第 {index}/{len(targets)} 个 · {name}',block=target,index=index,total=len(targets))
        continuing=held is not None and index==1
        item=argparse.Namespace(**{**vars(args),'automatic':True,'task':f'抓起桌面上的{name}，放入 {destination}',
                                   'continue_held':continuing,'resume_grasp':args.resume_grasp if continuing else None,
                                   'continue_place':continuing and args.continue_place,
                                   'place_goal':args.place_goal if continuing else None})
        run_pick(item,config,target,auto_home=False,destination=destination,memory=memory)
    summary=f'已依次放入 {len(targets)} 个物体。'
    if reset_after:
        robot=Console(config)
        try:
            return_to_initial(robot,when='after_batch',empty=True)
        finally:
            robot.close()
        summary+= '机械臂已回到初始位置。'
    emit(phase='model_finish',verdict={'status':'success','summary':summary},released=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config');parser.add_argument('--task');parser.add_argument('--automatic',action='store_true');parser.add_argument('--verify-only',action='store_true');parser.add_argument('--resume-grasp',nargs=3,type=float);parser.add_argument('--continue-held',action='store_true');parser.add_argument('--continue-place',action='store_true');parser.add_argument('--continue-release',action='store_true');parser.add_argument('--container-center',nargs=2,type=float);parser.add_argument('--container-reference');parser.add_argument('--place-goal',nargs=3,type=float);args=parser.parse_args()
    if args.verify_only:args.continue_release=True
    if args.continue_release:args.continue_place=True
    if args.continue_place:args.continue_held=True
    config=load_config(args.config)
    if not (args.continue_held or args.resume_grasp) and requested_park(args.task):
        robot=Console(config)
        try:
            return_to_initial(robot,when='requested')
        except Exception as exc:
            emit(phase='failed',note=str(exc))
            raise
        finally:
            robot.close()
        return
    batch=None if args.continue_release else requested_batch(args.task)
    block=requested_block(args.task)
    continuing=args.continue_held or args.resume_grasp
    if (args.automatic and args.task and not continuing and transfer_instruction(args.task)
            and not (batch is not None and not batch[0])):
        transfer=resolve_transfer(config,args.task)
        if transfer is None:
            message='任务未解析为明确的桌面物体和开口容器，无法执行该动作。'
            emit(phase='failed',note=message)
            raise MotionRefused(message)
        targets,destination=transfer
        named=requested_targets(args.task)
        if len(targets)<len(named) or (batch and batch[1] is not None and len(targets)!=batch[1]):
            message='Fast-RUA 解析的物体数量与指令不一致，未开始运动。'
            emit(phase='failed',note=message)
            raise MotionRefused(message)
        if destination in GREEN_RECEPTACLE_NAMES:
            destination='green container'
        if batch is not None and batch[1] is not None and len(named)==batch[1]:
            targets=named
        if len(targets)>1:
            if is_unlabelled_group(targets):
                return run_batch(args,config,([],len(targets)),destination=destination)
            return run_batch(args,config,(targets,len(targets)),destination=destination)
        return run_pick(args,config,targets[0],destination=destination)
    if batch is not None:
        try:
            return run_batch(args,config,batch)
        except Exception as exc:
            emit(phase='failed',note=str(exc))
            raise
    return run_pick(args,config,block)


def require_empty_gripper(robot):
    state=robot.state()
    robot.check_joint_readiness(state)
    if abs(state['feedback'][5][0]-GRIPPER_OPEN_PULSE)>12:
        raise MotionRefused('夹爪未确认张开。请继续当前持物任务。')


def run_pick(args,config,block,*,auto_home=True,destination='green container',memory=None):
    observe_only=bool(args.task and block is None)
    robot=Console(config);cameras=Cameras(robot,config);kernel=None
    memory=SceneMemory(config) if memory is None else memory
    reset_before,reset_after=requested_resets(args.task) if auto_home else (False,False)
    try:
        if args.automatic:
            from nexarm_fastrua.model_runtime import ensure_models
            ensure_models(config['model_url'],lambda phase,note:emit(phase=phase,note=note))
        if args.automatic and not (observe_only or args.resume_grasp or args.continue_held):
            require_empty_gripper(robot)
            if reset_before:
                return_to_initial(robot,when='before_pick',empty=True)
        if args.resume_grasp or args.continue_held or observe_only:
            frame=cameras.capture('head',refresh=True);objects=[]
        else:
            emit(phase='perception',note=f'SAM3 · {block} · D405')
            frame,objects,_=locate_for_pick(robot,cameras,config,block,automatic=args.automatic,
                                           destination=destination,memory=memory)
        s=robot.state();current=np.array(s['tcp'])/1000
        # Onsite confirmation fixes the aligned XY. The tall block leaves ample
        # table clearance while the fingers engage its upper part.
        grasp=np.array(args.resume_grasp) if args.resume_grasp else current.copy()
        grasp_z_window=None
        if objects:
            candidates=[o for o in objects if o['grasp'] is not None]
            if not candidates:
                raise ScenePoseError('识别到目标，但未测得高于桌面净空的有效抓取截面。')
            if len(candidates)>1:
                raise ScenePoseError('目标描述匹配了多个可抓物体，需要能唯一定位的描述。')
            selected=max(candidates,key=lambda o:o['top_z'])
            memory.observe(block,selected,frame)
            measured=np.asarray(selected['grasp']['grasp_xyz'])
            grasp_z_window=selected['grasp']['grasp_z_window_m']
            grasp[2]=measured[2]
            if args.automatic:
                grasp[:2]=measured[:2]
        container=frame.metadata.get('scene_container')
        lift=grasp.copy()
        lift[2]=max(.22,grasp[2]+.12,container['top_z']+.14 if container else .22)
        resume_placement=args.continue_place or (args.continue_held and args.resume_grasp is not None
                                                and current[2]>=lift[2]-.015)
        prompt='You are Fast-RUA operating a real NexArm. The onsite operator aligned the gripper above an upright green foam block and authorized the full pick/place. Robot tools: robot.task is a dict with grasp_xyz and lift_xyz; robot.state(); robot.goto("left",xyz); robot.gripper("left","close" or "open"); robot.look("all"); robot.measure("green container") returns a dict with place_xyz. Preserve orientation: NEVER pass pitch/yaw/roll/grip/by. First Python cell: move to grasp_xyz, close, move to lift_xyz, look all. Inspect fresh images to see if the block lifted. Then measure green container, move to its place_xyz, open, and look all. No force sensor exists. Stop and report a failure if the block was not lifted. Report actual visual evidence, not assumed success.'
        prompt+='\nUse this exact first-cell API pattern, with only two positional arguments to goto:\nt=robot.task\nprint(robot.goto("left",t["grasp_xyz"]))\nprint(robot.gripper("left","close"))\nprint(robot.goto("left",t["lift_xyz"]))\nrobot.look("all")\n'
        prompt+='\nBefore lift_xyz, go to clear_xyz to lift straight clear of the table. The backend then gradually changes native wrist pitch for a reachable lift; do not provide your own pitch/yaw/roll.\n'
        if args.continue_held:
            prompt=(f'You are Fast-RUA controlling a real NexArm already holding the {block}. '
                    'Do not grasp or close again. First cell exactly: t=robot.task; print(robot.goto("left",t["clear_xyz"])); '
                    'print(robot.goto("left",t["lift_xyz"])); robot.look("all"). Once the held object is visible, '
                    'measure the green container, move to the returned place_xyz, and visually inspect before opening. '
                    'After release use fresh images to finish.')
        if resume_placement:
            prompt=(f'You are Fast-RUA continuing a real NexArm placement. The {block} is already grasped and lifted. '
                    'Move only to the measured container waypoint. Call this first Python cell:\n'
                    'p = robot.measure("green container")\nprint(p)\n'
                    'r = robot.goto("left", p["place_xyz"])\nprint(r)\n'
                    'if r.get("release_ready"):\n    print(robot.gripper("left","open"))\n'
                    'robot.look("all")\nThe backend verifies the current opening and clearance again before it opens. '
                    'goto accepts exactly two positional arguments. Never return to the grasp, clear or lift waypoint.')
        if args.continue_release:
            prompt='You are Fast-RUA finishing a real NexArm pick/place. Grasp, lift and transfer already executed. Inspect BOTH attached CURRENT camera images. Determine whether the green block held by the gripper is above the green container opening. If it is above the opening, execute exactly: print(robot.gripper("left","open")); robot.look("all"). Inspect fresh images afterward and report whether the block is in the container. Do not move the arm or close again. If the placement is visibly unsafe, finish stuck. This is a real robot, not simulation.'
        if args.automatic and not args.continue_held:
            prompt='You are Fast-RUA controlling a REAL NexArm with wrist D405, external RGB, and SAM3. Complete the one approved task: pick the upright green foam block outside the green container and place it inside. robot.task is a dictionary with measured hover_xyz, grasp_xyz, clear_xyz, lift_xyz. All xyz are metres in NexArm base. Use ONLY robot.goto("left",xyz), robot.gripper("left","open" or "close"), robot.look("all"), robot.measure("green container"). goto has TWO positional arguments; NEVER pass pitch/yaw/roll/grip/by or a third positional argument. The NexArm backend handles native wrist pitch for the lift. First Python cell exactly:\nt=robot.task\nprint(robot.goto("left",t["hover_xyz"]))\nprint(robot.goto("left",t["grasp_xyz"]))\nprint(robot.gripper("left","close"))\nprint(robot.goto("left",t["clear_xyz"]))\nprint(robot.goto("left",t["lift_xyz"]))\nrobot.look("all")\nInspect fresh images for successful lifting. If held, next measure green container (returns dict with place_xyz), move there, and look all. Inspect above the opening before opening the gripper in the next cell. Then look all and inspect the actual result. Never assume success from motion alone. No confirmation questions; valid tool calls execute immediately.'
        if args.task and not (observe_only or args.continue_held):
            prompt=(
                f'You are Fast-RUA controlling a real NexArm. Follow robot.task["instruction"]. '
                f'SAM3 and D405 measured the requested {block}; the destination is the green container. '
                'The four robot.task waypoints are in metres. goto accepts exactly two positional arguments. '
                'The backend sets wrist pitch. For the requested pick/place, the first Python cell is:\n'
                't=robot.task\n'
                'print(robot.goto("left",t["hover_xyz"]))\n'
                'print(robot.goto("left",t["grasp_xyz"]))\n'
                'print(robot.gripper("left","close"))\n'
                'print(robot.goto("left",t["clear_xyz"]))\n'
                'print(robot.goto("left",t["lift_xyz"]))\n'
                'robot.look("all")\n'
                f'Inspect fresh images to check that the {block} lifted. If held, use '
                'this second cell:\np=robot.measure("green container")\nprint(p)\n'
                'r=robot.goto("left",p["place_xyz"])\nprint(r)\nif r.get("release_ready"):\n'
                '    print(robot.gripper("left","open"))\nrobot.look("all")\n'
                f'Use robot.measure("{block}") for external SAM3 evidence if needed. '
                'Report the actual outcome via finish(status="success" or "failed" or "stuck",summary="..."). '
                'For instructions outside this skill, finish stuck without issuing movement.'
            )
        if observe_only:
            prompt=(
                'You are Fast-RUA observing a real NexArm. Read the user task in robot.task["instruction"]. '
                'Use robot.look("all"), robot.state() or robot.measure(target) with a concise '
                'English visual description of any requested object. '
                'Answer observation requests from the evidence and finish with the actual result.'
            )
        if args.verify_only:
            prompt='You are Fast-RUA inspecting the actual result of a completed physical NexArm pick/place. The gripper already opened above the green container. Inspect BOTH current real images: determine whether the transferred green block is visible inside the green container and the gripper is empty. Do NOT move anything. Tools allowed: robot.look("all"), robot.measure("green block") returns external RGB pixel detections, robot.state(). Then call finish(status="success" or "failed" or "stuck", summary="what the real images show"). Never call goto or gripper during inspection. Do not assume success merely because commands completed.'
        if not observe_only and not args.continue_release:
            prompt+='\nIn goto receipts, reached reports nominal TCP accuracy. Continue to the next task waypoint after stage_complete is true. For grasp and release, follow the actual pose and live images.'
        prompt+='\nrobot.things() and robot.task["scene_memory"] list previous observations across tasks. Treat these as last known positions; the backend will use them to recover views and measure again before grasping.'
        if destination!='green container':
            prompt=prompt.replace('green container',destination)
        conversation=Conversation(prompt,images_max=4,images_low=2);host=PickPlace(robot,cameras,objects,grasp,lift,conversation)
        if args.task:host.instruction=args.task
        if block:host.block=block
        host.destination=destination
        host.memory=memory
        host.grasp_z_window=grasp_z_window
        host.closed=args.continue_held
        if args.continue_held and args.resume_grasp:
            host.gripped_at=np.asarray(args.resume_grasp)
        host.refine_at_hover=bool(args.automatic and objects)
        host.observe_only=args.verify_only or observe_only
        host.place_only=resume_placement
        host.resume_place_goal=args.place_goal
        if args.continue_release:host.place=current.copy();host.release_only=True
        host.cached_container=args.container_center
        host.container_reference=args.container_reference
        if container:
            host.container_rim_z=container['top_z']
            host.container_opening=container.get('opening_xy')
            if not args.container_center:host.cached_container=container['center'][:2]
        if args.continue_held:host.clear[2]=max(float(host.clear[2]),float(current[2]))
        host.goal=grasp
        if args.automatic and objects:
            host.preview_pick(s)
            frame=cameras.capture('head',refresh=True)
        pictures=[conversation.picture(frame.rgb,'Current real wrist D405 view',kind='look')]
        trace_picture(frame.rgb,'智能体输入 · D405')
        external=cameras.capture('external',refresh=True);pictures.append(conversation.picture(external.rgb,'Current real external view',kind='look'))
        if host.cached_container is not None and host.container_reference_rgb is None and not args.container_reference:
            host.container_reference_rgb=external.rgb.copy()
        trace_picture(external.rgb,'智能体输入 · 外部相机',camera='external')
        conversation.user(json.dumps(host.dispatch('task',(),{})),pictures)
        if host.observe_only:
            emit(phase='observation',label='开始观察任务')
        else:
            emit(phase='pick_place_started',block=block,grasp_xyz=grasp.tolist(),lift_xyz=lift.tolist())

        def finish(verdict):
            if args.automatic and not host.observe_only:
                if verdict.get('status')!='success' or not host.released:
                    emit(phase='model_finish',verdict=verdict,released=host.released)
                    raise MotionRefused(verdict.get('summary') or '未确认完成抓放')
                emit(phase='placement_verified',note=verdict.get('summary','积木已放置'),released=True)
                memory.mark(block,'placed',destination=destination)
                if reset_after:
                    return_to_initial(robot,when='after_pick',empty=True)
            emit(phase='model_finish',verdict=verdict,released=host.released)
            return verdict

        kernel=RemoteKernel(config['model_url'],host.dispatch)
        if not host.observe_only:
            prepared=kernel.run('t = robot.task')
            if prepared.error:
                raise RuntimeError(f'无法初始化 Fast-RUA 的任务坐标：{prepared.error}')
        with httpx.Client(timeout=180,trust_env=False) as api:
            for turn in range(6):
                emit(phase='model_request',turn=turn+1)
                conversation.trim();response=api.post(config['model_url']+'/v1/chat/completions',json={'model':config['model'],'messages':conversation.wire(),'tools':REAL_TOOLS,'max_tokens':512,'temperature':0}).raise_for_status().json()
                message=response['choices'][0]['message'];calls=message.get('tool_calls') or []
                emit(phase='model_decision',turn=turn+1,message=message,timing=response.get('timing'));conversation.assistant(message.get('content') or '',calls)
                for call in calls:
                    f=call['function'];a=json.loads(f['arguments']) if isinstance(f['arguments'],str) else f['arguments']
                    if f['name']=='finish':
                        if a.get('status')=='success' and not host.observe_only and not host.released:
                            a={**a,'status':'failed','summary':'未收到容器上方松爪的到位回执。'}
                        return finish(a)
                    before_actions=host.action_count
                    cell=kernel.run(a['code']);emit(phase='python_result',output=cell.output,error=cell.error);conversation.tool(call['id'],cell.output+('\nERROR: '+cell.error if cell.error else ''))
                    if host.released:
                        try:
                            verified=host.verify_placement()
                        except (RuntimeError,ValueError,httpx.HTTPError) as exc:
                            emit(phase='observation',note=f'松爪后的视觉验收暂未完成：{exc}')
                        else:
                            if verified:
                                return finish(verified)
                    if cell.error:
                        if host.action_count>before_actions:raise RuntimeError(cell.error)
                        conversation.user('This cell performed no physical action. Correct the failed read or call '
                                          'signature. Use t = robot.task and robot.goto("left",xyz). '
                                          'Open with robot.gripper("left","open") and close with '
                                          'robot.gripper("left","close"). Inspect the latest images.')
                if host.attached:
                    next_step='Fresh physical execution images. Check the actual outcome.'
                    if host.closed and host.place is not None:
                        actual=robot.state()
                        if host.release_ready(actual):
                            next_step+=' Live pose confirms release_ready at the measured opening. If the view agrees, use print(robot.gripper("left","open")); robot.look("all").'
                        elif host.motion_stage=='place':
                            next_step+=f' Re-measure {destination!r} and move to its returned place_xyz before opening.'
                    elif host.released:
                        next_step+=' The gripper already opened. Inspect the result and call finish. Do not issue another motion or gripper action.'
                    conversation.user(next_step,host.attached[:])
                    host.attached.clear()
                if not calls:
                    return finish({'status':'stuck','summary':'模型未提交任务完成回执。'})
            return finish({'status':'stuck','summary':'模型轮次用尽，尚未确认任务完成。'})
    except Exception as exc:
        emit(phase='failed',note=str(exc))
        raise
    finally:
        robot.close()
        if kernel:kernel.close()


if __name__=='__main__':main()
