"""Execute a measured tabletop pick and place with real Fast-RUA tools."""
import json
import itertools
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
                                   SettledShortfall,TrajectoryIncomplete,motion_failure_matches)
from nexarm_fastrua.grasp_geometry import container_opening
from nexarm_fastrua.scene_memory import SceneMemory, match_receptacle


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


def ordered_tabletop_group(text):
    """Only an unqualified group takes its count from the external image."""
    return bool(re.search(r'左[往到向至]右|右[往到向至]左|left.to.right|right.to.left',text,re.I)
                and re.search(r'(?:把|将|抓起|桌面|桌子|桌上)(?:上)?(?:的)?\s*(?:积木|物体|物品)'
                              r'|\b(?:put|pick|place|drop)\s+(?:the\s+)?(?:blocks|objects|items|pieces)\b',text,re.I)
                and not requested_targets(text)
                and not re.search(r'除|仅|只|其中|不要|禁止|\b(?:except|only|not)\b',text,re.I))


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
    return bool(delivery and (requested_targets(task) or re.search(COUNTED_OBJECTS,text) or ordered_tabletop_group(text)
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
    if (len(targets)>1 or (count is not None and count>1) or re.search(r'剩余|其余|全部|所有|逐个',task)
            or (count is None and ordered_tabletop_group(task))):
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
    if (isinstance(targets,list) and targets and isinstance(destination,str)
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


def return_to_initial(robot,*,when):
    state=robot.state()
    robot.check_joint_readiness(state)
    actual=np.asarray(state['feedback'])[:,0]
    target=np.asarray(robot.vendor_model.SETUP['park_positions'])
    host=Hover(robot,None,None,[],None,True)
    target=target.copy()
    target[5]=actual[5]

    def validate_segment(sample,goal):
        origin=np.asarray(sample['feedback'])[:,0]
        host.check_joint_segment(origin,goal)

    def progress(index,total,phase):
        emit(phase='park_started',note=f'回位 {index}/{total} · {phase}',when=when)

    emit(phase='park_started',note='按控制台预设姿态规划回位路径。',when=when)
    for attempt in range(2):
        try:
            state=robot.park(progress=progress,validate_segment=validate_segment,settle_to_pose=True)
        except (SettledShortfall,TrajectoryIncomplete) as exc:
            state=robot.state()
            robot.check_joint_readiness(state)
            if attempt or not motion_failure_matches(state,exc):
                raise
            emit(phase='joint_replan',note='按实测关节位置重新规划一次回位。',when=when)
        else:
            break
    position,orientation=host.pose_error(state,target)
    measured=np.asarray(state['feedback'])[:,0]
    host.check_joint_segment(measured,measured)
    emit(phase='park_complete',note='回位轨迹已执行，机械臂已停稳。',when=when,
         actual_xyz=(np.asarray(state['tcp'])/1000).tolist(),target_pulses=target[:5].tolist(),
         actual_pulses=measured[:5].tolist(),residual_counts=int(np.max(np.abs(target[:5]-measured[:5]))),
         error_mm=position*1000,orientation_error_deg=orientation)
    return state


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
    if origin[2]<view_height:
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
            retreat.move_for_observation(state,route)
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
        target=np.asarray([*candidate,measured[5]])
        if np.array_equal(target,measured):
            continue
        tcp=forward((target*native.slope+native.intercept)/10,native.parameters)[:3,3]
        try:
            host.check_joint_segment(measured,target)
        except ValueError:
            continue
        planned_views+=1
        emit(phase='observation_reposition',note='回到曾取得有效观测的姿态，再用实时 RGB-D 重新定位。',
             view=planned_views,goal=tcp.tolist())
        host.move_for_observation(state,[(tcp,target)])
        try:
            return measure()
        except ScenePoseError as exc:
            reason=str(exc)
    if remembered is not None:
        state=robot.state()
        origin=np.asarray(state['tcp'])/1000
        point=np.asarray(remembered['position_m']).copy()
        point[2]=max(origin[2],point[2]+.16)
        try:
            route=host.plan_motion(state,origin,point,-80.)
        except (MotionRefused,ValueError):
            pass
        else:
            emit(phase='scene_memory',note='移到上次目标位置上方取景。',target=block,goal=point.tolist())
            host.move_for_observation(state,route)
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
        point=forward((target*native.slope+native.intercept)/10,native.parameters)[:3,3]
        host.move_for_observation(state,[(point,target)])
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
    NEAR_BASE_M=.185
    OPEN_PULSE=GRIPPER_OPEN_PULSE
    CLOSE_PULSE=GRIPPER_CLOSE_PULSE

    def __init__(self,robot,cameras,objects,grasp,lift,conversation):
        super().__init__(robot,cameras,grasp,objects,conversation,True)
        self.grasp,self.lift=grasp,lift
        self.requested_grasp=grasp.copy()
        self.motion_stage=None
        self.refine_at_hover=False
        self.hover_preview=None
        # Lift the same grasp point vertically. The part's lowest point
        # initially rests at the table, so the rise is clearance plus
        # the permitted Cartesian tracking error.
        self.clear=self.clear_goal(grasp)
        self.hover=grasp.copy();self.hover[2]+=.115
        self.place=None;self.closed=False;self.released=False
        self.grasp_completed=False
        self.place_completed=False
        self.place_settled=False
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
        self.release_deferred=False
        self.last_grip=None
        self.release_time=None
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
        reversals=np.sum(delta[1:]*delta[:-1]<0,axis=0)
        weights=np.array([.25,1.,1.4,.35,.25])
        return float(weights@(travel+retracing+12*reversals)+20*len(route))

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

    def travel_pitch(self,state,goal,pitches=None,*,validate_segment=None):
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
                self.check_carry_route(state,route,validate_segment)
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

    def check_carry_route(self,state,route,validate_segment):
        if validate_segment is None:
            return
        source=np.asarray(state['feedback'])[:,0]
        for _,target in route:
            validate_segment(source,target)
            source=target

    def carry_path(self,state,goal,pitches=None,*,validate_segment=None):
        origin=np.asarray(state['tcp'])/1000
        try:
            route=self.fixed_elbow_path(state,origin,goal)
            self.check_carry_route(state,route,validate_segment)
            pitch=float(self.robot.native.angles(self.planned_state(state,route))[1:4].sum())
            if pitches is None or min(pitches)<=pitch<=max(pitches):
                return route
        except (MotionRefused,ValueError):
            pass
        return self.travel_pitch(state,goal,pitches,validate_segment=validate_segment)[1]

    def lifted_distance(self,state):
        reference=self.gripped_at if self.gripped_at is not None else self.grasp
        return float(state['tcp'][2]/1000-reference[2])

    def payload_overhang(self,grasp=None):
        grasp=self.gripped_at if grasp is None else grasp
        return max(0.,float(grasp[2])-self.robot.config['table_z_m'])

    def transfer_height(self,grasp=None):
        table=self.robot.config['table_z_m']
        rim=table if self.container_rim_z is None else max(table,self.container_rim_z)
        return rim+self.payload_overhang(grasp)+self.robot.config.get('minimum_tcp_clearance_m',.01)

    def motion_result(self,state,error_mm):
        receipt=self.motion_receipt(state,error_mm)
        if self.motion_stage=='grasp':
            self.grasp_completed=True
        if self.motion_stage=='clear':
            receipt.update(lifted_mm=round(self.lifted_distance(state)*1000,1))
        receipt.update(stage=self.motion_stage,stage_complete=True)
        if self.motion_stage=='place':
            status=self.release_status(state)
            self.place_settled=True
            self.place_completed=status['release_ready']
            receipt.update(stage_complete=self.place_completed,**status)
        emit(phase='waypoint_receipt',**receipt)
        return receipt

    def clear_goal(self,point):
        target=point.copy()
        target[2]+=self.TABLE_SEPARATION_M+self.CLEARANCE_MARGIN_M
        return target

    def staged_grasp(self,state,origin,*,previous_pitch=None):
        """Center the open fingers above an inner-workspace target before descending."""
        aligned=self.grasp.copy()
        aligned[2]+=.035
        retreat=[]
        if origin[2]<aligned[2]:
            raised=origin.copy()
            raised[2]=aligned[2]
            retreat=self.carry_path(state,raised)
        raised_state=self.planned_state(state,retreat) if retreat else state
        approach_origin=np.asarray(raised_state['tcp'])/1000
        best=None
        for pitch in self.PICK_PITCHES:
            if previous_pitch is not None and abs(pitch-previous_pitch)<1:
                continue
            try:
                first=self.plan_motion(raised_state,approach_origin,aligned,pitch)
                centered=self.planned_state(raised_state,first)
                last=self.plan_motion(centered,np.asarray(centered['tcp'])/1000,self.grasp,pitch)
                source=np.asarray(centered['feedback'])[:,0]
                drift=0.
                for _,pulses in last:
                    drift=max(drift,max(np.linalg.norm(point[:2]-self.grasp[:2])
                                        for point in self.segment_tcp(source,pulses)))
                    source=pulses
                descent=retreat+first+last
                at_grasp=self.planned_state(state,descent)
                separation=self.carry_path(at_grasp,self.clear_goal(self.grasp),self.PICK_PITCHES)
            except (RuntimeError,ValueError):
                continue
            score=self.route_cost(state,descent)+self.route_cost(at_grasp,separation)+10000*drift
            if best is None or score<best[0]:
                best=(score,descent,self.planned_state(at_grasp,separation))
        if best is None:
            raise MotionRefused('当前姿态未找到可执行的分段下探和抬升路径')
        return best[1],best[2]

    def grasp_and_separate(self,state):
        """Select grasp and departure together before descending to the object."""
        origin=np.asarray(state['tcp'])/1000
        if np.linalg.norm(self.grasp[:2])<self.NEAR_BASE_M or np.linalg.norm(origin[:2]-self.grasp[:2])>.016:
            try:
                return self.staged_grasp(state,origin)
            except MotionRefused:
                pass
        try:
            descent=self.fixed_elbow_path(state,origin,self.grasp)
            at_grasp=self.planned_state(state,descent)
            pitch=float(self.robot.native.angles(at_grasp)[1:4].sum())
            if min(self.PICK_PITCHES)<=pitch<=max(self.PICK_PITCHES):
                separation=self.carry_path(at_grasp,self.clear_goal(self.grasp),self.PICK_PITCHES)
                return descent,self.planned_state(at_grasp,separation)
        except (RuntimeError,ValueError):
            pass
        best=None
        for pitch in self.PICK_PITCHES:
            try:
                descent=self.plan_motion(state,origin,self.grasp,pitch)
                at_grasp=self.planned_state(state,descent)
                separation=self.carry_path(at_grasp,self.clear_goal(self.grasp),self.PICK_PITCHES)
            except (RuntimeError,ValueError):
                continue
            score=self.route_cost(state,descent)+self.route_cost(at_grasp,separation)+abs(pitch+90)
            if best is None or score<best[0]:
                best=(score,descent,self.planned_state(at_grasp,separation))
        if best is None:
            raise RuntimeError('当前目标没有同时满足下探和垂直离桌的轨迹')
        return best[1],best[2]

    def approach_plan(self,state,origin):
        # Prefer a straight approach. A direct joint path can also work when
        # crossing the base axis, provided the desk and collision checks pass.
        current_pitch=float(self.robot.native.angles(state)[1:4].sum())
        candidates=[]
        failures=[]
        for pitch in dict.fromkeys((current_pitch,*self.HOVER_PITCHES)):
            try:
                try:
                    route=self.plan_motion(state,origin,self.hover,pitch)
                except (ValueError,RuntimeError):
                    target=self.pulse_goal(state,self.hover,pitch)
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
            return route,pitch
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
            receipt=super().move()
            if self.closed and self.motion_stage=='place' and not receipt['release_ready']:
                return self.correct_placement(receipt)
            return receipt
        except (SettledShortfall,TrajectoryIncomplete) as exc:
            if self.motion_stage=='grasp' and not self.closed:
                return self.recover_grasp(exc)
            if not self.closed or self.motion_stage not in ('clear','lift','place'):
                raise
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            if not motion_failure_matches(state,exc):
                raise
            failed=state['fastrua_motion_outcome']
            receipt=self.usable_stopped_pose(state)
            if receipt is not None:
                return receipt
            if self.motion_stage=='place':
                state=self.restore_transfer_height(state)
                self.goal=self.reachable_release(state,self.cached_container)
            route,validate_segment=self.movement_plan(state,np.asarray(state['tcp'])/1000)
            if np.array_equal(route[0][1][:5],failed['target'][:5]):
                raise
            emit(phase='arrival_correction',note='关节已停稳，按实测姿态改用另一条通过检查的搬运路径。',
                 residual_counts=failed['residual'],goal=self.goal.tolist(),segments=len(route))
            try:
                state=self.follow_route(state,route,validate_segment)
            except (SettledShortfall,TrajectoryIncomplete) as retry:
                state=self.robot.state()
                self.robot.check_joint_readiness(state)
                if motion_failure_matches(state,retry):
                    receipt=self.usable_stopped_pose(state)
                    if receipt is not None:
                        return receipt
                raise
            return self.motion_result(state,float(np.linalg.norm(self.goal-np.asarray(state['tcp'])/1000)*1000))

    def recover_grasp(self,error):
        state=self.robot.state()
        self.robot.check_joint_readiness(state)
        if not motion_failure_matches(state,error):
            raise error
        actual=np.asarray(state['tcp'])/1000
        failed=(state.get('fastrua_motion_outcome') or {}).get('target')
        view=actual.copy()
        view[2]=max(self.hover[2],actual[2]+.040)
        route=self.carry_path(state,view)
        emit(phase='arrival_correction',note='下探轨迹中断，抬回观测高度复测同一目标后重新规划。',goal=view.tolist())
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
            actual=np.asarray(state['tcp'])/1000
            return self.motion_result(state,float(np.linalg.norm(self.goal-actual)*1000))
        if self.motion_stage=='clear' and self.gripped_at is not None:
            rise=self.lifted_distance(state)
            if rise>=self.TABLE_SEPARATION_M:
                actual=np.asarray(state['tcp'])/1000
                emit(phase='clearance_verified',note='按实测离桌高度确认搬运净空。',lifted_mm=rise*1000)
                return self.motion_result(state,float(np.linalg.norm(self.goal-actual)*1000))
        return None

    def movement_plan(self,state,origin):
        if not self.closed and self.motion_stage=='hover':
            measured=np.asarray(state['feedback'])[:,0]
            preview=self.hover_preview
            self.hover_preview=None
            if preview is not None and np.array_equal(measured,preview[0]):
                _,route,pitch=preview
            else:
                route,pitch=self.approach_plan(state,origin)
            emit(phase='path_checked',note='接近路径已选择，发出指令前按当前反馈复查。',
                 goal=self.hover.tolist(),pitch_deg=pitch,segments=len(route))
            return route,None
        if self.motion_stage=='grasp' and not self.closed:
            route,_=self.grasp_and_separate(state)
            emit(phase='path_checked',note='按停稳后的实测位姿规划下探。',
                 actual_xyz=origin.tolist(),goal=self.grasp.tolist(),segments=len(route))
            return route,None
        if self.motion_stage in ('clear','lift','place') and self.closed:
            pitches=self.PICK_PITCHES if self.motion_stage=='clear' else None
            validate_segment=self.rim_validator(self.gripped_at)
            route=self.carry_path(state,self.goal,pitches,validate_segment=validate_segment)
            elbow=[int(target[2]) for _,target in route]
            emit(phase='carry_planned',note='按实测姿态选择通过路径检查的搬运路线。',
                 goal=self.goal.tolist(),j3_pulses=elbow,segments=len(route))
            return route,validate_segment
        return super().movement_plan(state,origin)

    def preview_pick(self,state):
        if self.cached_container is None or self.container_opening is None:
            if self.verified_container_opening() is None:
                self.find_container_view()
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            self.lift[2]=max(self.lift[2],self.container_rim_z+.14)
        route,pitch=self.approach_plan(state,np.asarray(state['tcp'])/1000)
        self.hover_preview=(np.asarray(state['feedback'])[:,0],route,pitch)
        emit(phase='path_checked',note='已预检悬停、下探、离桌、抬升和容器上方放置。',
             goal=self.hover.tolist(),grasp_xyz=self.grasp.tolist(),pitch_deg=pitch,segments=len(route))

    def find_container_view(self):
        """Search checked observation poses while the gripper is still empty."""
        native=self.robot.native
        known=self.robot.config.get('observation_pose_pulses')
        state=self.robot.state()
        base_angles=native.angles(state)
        for view in ('lift','known','tilt_up','tilt_down'):
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            current=np.asarray(state['feedback'])[:,0]
            try:
                if view=='lift':
                    route=self.carry_path(state,self.lift)
                else:
                    target=current.copy()
                    if view=='known':
                        if not isinstance(known,list) or len(known)!=5:
                            continue
                        target[:5]=known
                    else:
                        angles=native.angles(state).copy()
                        angles[3]=base_angles[3]+(12 if view=='tilt_up' else -12)
                        target[3]=native.pulses(angles)[3]
                    if np.array_equal(target,current):
                        continue
                    point=forward((target*native.slope+native.intercept)/10,native.parameters)[:3,3]
                    self.check_joint_segment(current,target)
                    route=[(point,target)]
            except (ValueError,RuntimeError):
                continue
            emit(phase='observation_reposition',note='换一个通过路径检查的视角观察容器开口。',
                 goal=route[-1][0].tolist())
            self.move_for_observation(state,route)
            if self.verified_container_opening() is not None:
                return
        raise ScenePoseError('已从可执行的视角复测，仍无法确认容器开口的三维位置')

    def verified_container_opening(self):
        """Acquire fresh opening geometry or revalidate a previous measurement."""
        measurement=self.read_container_opening()
        if measurement is None:
            try:
                match=self.match_container_memory()
            except ScenePoseError:
                return None
            emit(phase='container_scene_memory',note='已用当前外部画面核对容器开口。',**match)
            return {'source':'measured D405 opening matched in current external RGB',**match}
        opening,count,score=measurement
        self.remember_container(opening)
        current=self.cameras.capture('external',refresh=True).rgb
        self.record_container_reference(current,'容器开口测量参考')
        return {'native_depth_points':count,'score':score}

    def record_container_reference(self,rgb,label):
        self.container_reference_rgb=rgb.copy()
        reference=trace_picture(rgb,label,camera='external')
        emit(phase='container_geometry',opening_xy=self.container_opening,rim_z=self.container_rim_z,
             destination=self.destination,external_reference=reference)

    def match_container_memory(self):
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
            self.record_container_reference(current,'容器开口复核')
        return match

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
        validate_segment=self.rim_validator(grasp)
        heights=dict.fromkeys((max(.22,rim+.10,clearance+.018),max(.20,clearance+.018),
                              max(.19,clearance+.018),clearance+.018))
        options=[center]
        for fraction in (.25,.4,.5):
            options.extend(center+fraction*(outline-center))
        # Favor the center of the real opening before optimizing joint travel.
        # A short route to the rim can leave the held object's center outside.
        for xy in options:
            if cv2.pointPolygonTest(outline,tuple(xy),False)<0:
                continue
            feasible=[]
            for z in heights:
                target=np.array([*xy,z])
                try:
                    route=self.carry_path(state,target,validate_segment=validate_segment)
                except (RuntimeError,ValueError):
                    continue
                elbow_travel=abs(int(route[-1][1][2])-state['feedback'][2][0])
                feasible.append((elbow_travel,self.route_cost(state,route),target))
            if feasible:
                return min(feasible,key=lambda item:item[:2])[2]
        raise MotionRefused('容器开口内未找到满足净空和关节行程的放置位置')

    def release_status(self,state):
        """At rest, the crossing margin is no longer part of the load's height."""
        tcp=np.asarray(state['tcp'],dtype=float)/1000
        if (self.container_opening is None or self.container_rim_z is None or self.gripped_at is None
                or tcp.shape!=(3,) or not np.isfinite(tcp).all()
                or not np.isfinite([self.container_rim_z,self.gripped_at[2]]).all()):
            return {'release_ready':False,'reason':'measurement_required'}
        outline=np.asarray(self.container_opening,np.float32)
        if (outline.ndim!=2 or outline.shape[1]!=2 or len(outline)<3
                or not np.isfinite(outline).all() or cv2.contourArea(outline)<=0):
            return {'release_ready':False,'reason':'measurement_required'}
        inside=cv2.pointPolygonTest(outline,tuple(tcp[:2]),False)>=0
        gap=float(tcp[2]-self.payload_overhang()-self.container_rim_z)
        status={'inside_opening':inside,'estimated_bottom_over_rim_mm':round(gap*1000,2),
                'release_ready':bool(inside and gap>=0)}
        if not status['release_ready']:
            status['reason']='outside_opening' if not inside else 'payload_below_rim'
        return status

    def release_ready(self,state):
        return self.release_status(state)['release_ready']

    def release_retreat(self,state,clearance):
        """Find an upward path that stays on its side of the rim until clear."""
        origin=np.asarray(state['tcp'])/1000
        for height in (max(.20,clearance+.045),clearance+.030):
            target=np.array([*origin[:2],height])
            try:
                route=self.carry_path(state,target)
                self.check_carry_route(state,route,lambda start,target:self.check_rim_segment(start,target,clearance))
                return route
            except (RuntimeError,ValueError):
                continue
        raise MotionRefused('从实测位置未找到能避开容器边缘的抬升轨迹')

    def rim_validator(self,grasp):
        if self.container_opening is None or grasp is None:
            return None
        clearance=self.transfer_height(grasp)
        return lambda start,target:self.check_rim_segment(start,target,clearance)

    def check_rim_segment(self,start,target,clearance):
        outline=np.asarray(self.container_opening,np.float32)
        points=self.segment_tcp(start,target)
        previous=next(points)
        inside=cv2.pointPolygonTest(outline,tuple(previous[:2]),False)>=0
        for point in points:
            next_inside=cv2.pointPolygonTest(outline,tuple(point[:2]),False)>=0
            if next_inside!=inside and min(previous[2],point[2])<clearance:
                raise ValueError('搬运路径会碰到实测容器边沿')
            previous,inside=point,next_inside

    def restore_transfer_height(self,state):
        clearance=self.transfer_height()
        if state['tcp'][2]/1000>=clearance:
            return state
        route=self.release_retreat(state,clearance)
        emit(phase='arrival_correction',note='从实测位置抬高，恢复越过容器边沿所需净空。',
             actual_xyz=(np.asarray(state['tcp'])/1000).tolist(),goal=route[-1][0].tolist())
        return self.follow_route(state,route,self.rim_validator(self.gripped_at))

    def correct_placement(self,receipt):
        """One checked correction from live feedback. Never move from a jaw call."""
        if receipt.get('reason')=='measurement_required':
            return receipt
        state=self.robot.state()
        self.robot.check_joint_readiness(state)
        usable=self.usable_stopped_pose(state)
        if usable is not None:
            return usable
        validate=self.rim_validator(self.gripped_at)
        clearance=self.transfer_height()
        try:
            if state['tcp'][2]/1000<clearance:
                route=self.release_retreat(state,clearance)
            else:
                route=self.carry_path(state,self.goal,validate_segment=validate)
        except (RuntimeError,ValueError) as exc:
            emit(phase='observation',note=f'未找到可用的放置修正路径，保持夹持并请求复测。{exc}')
            return receipt
        emit(phase='arrival_correction',note='从停稳位置重新规划放置，保持夹持并复查盒沿净空。',
             reason=receipt['reason'],goal=route[-1][0].tolist())
        state=self.follow_route(state,route,validate)
        actual=np.asarray(state['tcp'])/1000
        return self.motion_result(state,float(np.linalg.norm(self.goal-actual)*1000))

    def container(self):
        if self.release_only:
            return {'container_center':self.cached_container,'place_xyz':self.place.tolist(),'source':'previous measured container and current visually inspected release pose; wrist depth is occluded by the held object'}
        if self.resume_place_goal is not None:
            self.place=np.array(self.resume_place_goal)
            return {'place_xyz':self.place.tolist(),'source':'resume the same previously measured and RGB-matched container destination'}
        evidence=self.verified_container_opening()
        if evidence is None:
            if not self.closed or self.gripped_at is None:
                raise ScenePoseError('当前视角未确认容器开口')
            evidence=self.observe_container_with_load()
        self.place=self.reachable_release(self.robot.state(),self.cached_container)
        emit(phase='container_measured',place_xyz=self.place.tolist(),opening_xy=self.container_opening,
             rim_z=self.container_rim_z,destination=self.destination,**evidence)
        return {'place_xyz':self.place.tolist(),'note':'Release above the container opening; do not insert into it',**evidence}

    def observe_container_with_load(self):
        """Recover a view when the wrist or arm occludes a known receptacle."""
        state=self.robot.state()
        self.robot.check_joint_readiness(state)
        native=self.robot.native
        validate_segment=self.rim_validator(self.gripped_at)
        start_angles=native.angles(state).copy()
        origin=np.asarray(state['tcp'])/1000
        center=self.cached_container
        if center is None:
            center=next((item['center'] for _,item in recent_container_geometry(self.destination)),None)
        away=1 if center is None or np.arctan2(origin[1],origin[0])<np.arctan2(center[1],center[0]) else -1
        for turn in (12*away,22*away,-12*away):
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            pulses=np.asarray(state['feedback'])[:,0]
            angles=start_angles.copy()
            angles[0]+=turn
            target=pulses.copy()
            target[0]=native.pulses(angles)[0]
            try:
                self.check_joint_segment(pulses,target)
                if validate_segment is not None:
                    validate_segment(pulses,target)
            except ValueError:
                continue
            point=forward((target*native.slope+native.intercept)/10,native.parameters)[:3,3]
            emit(phase='observation_reposition',note='机械臂遮挡容器，保持抬升高度调整观察视角。',
                 goal=point.tolist())
            self.action_count+=1
            self.move_for_observation(state,[(point,target)],validate_segment)
            evidence=self.verified_container_opening()
            if evidence is not None:
                return evidence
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
        reached=self.robot.move_jaw(state,goal,closing=closing,accept_settled=True)
        actual=reached['feedback'][5][0]
        elapsed=round(time.monotonic()-started,2)
        note='接触停稳，保持开度，等待视觉确认夹持。' if reached.get('jaw_contact') else '夹爪已停稳，待相机确认物体状态。'
        emit(phase='gripper_receipt',note=note,goal_pulse=goal,actual_pulse=actual,
             residual_counts=actual-goal,elapsed_s=elapsed)
        return reached

    def prepare_grasp(self,state,*,require_fresh=False):
        opened=self.set_jaws(state,self.OPEN_PULSE)
        emit(phase='gripper_prepared',note='悬停位置已执行张开夹爪指令。',actual_pulse=opened['feedback'][5][0])
        try:
            _,objects,_=locate(self.robot,self.cameras,self.robot.config,block=self.block,
                               destination=self.destination,grasp_refinement=True)
        except ScenePoseError as exc:
            if require_fresh or np.linalg.norm(self.grasp[:2])<self.NEAR_BASE_M:
                raise ScenePoseError('近处目标需要在下探前重新取得有效的夹持截面') from exc
            emit(phase='grasp_measured',note=f'悬停复测时腕部视野受限，采用初始 RGB-D 抓取点。{exc}',
                 goal=self.grasp.tolist())
            return
        valid=[item['grasp'] for item in objects if item['grasp'] is not None]
        if len(valid)!=1 or np.linalg.norm(np.asarray(valid[0]['grasp_xyz'])[:2]-self.requested_grasp[:2])>.035:
            # Resolve a shifted or ambiguous detection against the entire scene.
            _,objects,_=locate(self.robot,self.cameras,self.robot.config,block=self.block,
                               destination=self.destination,require_grasp=True)
            valid=[item['grasp'] for item in objects if item['grasp'] is not None]
        selected=valid[0]
        self.grasp=np.asarray(selected['grasp_xyz'])
        emit(phase='grasp_measured',note='按悬停复测的木块截面更新夹持点。',
             goal=self.grasp.tolist(),tilt_deg=selected['tilt_deg'],depth_samples=selected['grasp_samples'])

    def defer_release(self,state,reason):
        self.release_deferred=True
        self.place_completed=False
        next_action=(f'Measure {self.destination!r} again and goto its place_xyz before opening.'
                     if self.closed else 'Check robot.task and the live images before picking.')
        result={'opened':False,'stage_complete':False,'release_ready':False,'reason':reason,
                'actual_xyz':(np.asarray(state['tcp'])/1000).tolist(),
                'next_action':next_action}
        emit(phase='observation',note='未发送开爪指令，等待复测容器并重新放置。',**result)
        return result

    def grip(self,opening):
        close=opening=='close'
        if opening not in ('open','close'):raise RuntimeError('Use open or close')
        if self.last_grip and self.last_grip['opening']==opening:
            return {**self.last_grip,'reused':True,'motion_executed':False}
        if self.released or (self.closed and close):
            return {'motion_executed':False,'already_held':self.closed,'already_released':self.released}
        state=self.robot.state()
        if close and not self.grasp_completed:
            return {'motion_executed':False,'stage_complete':False,
                    'next_action':'Use robot.goto("left", robot.task["grasp_xyz"]) before closing.'}
        if not close:
            self.robot.check_joint_readiness(state)
            if not (self.place_settled or self.place_completed or self.release_only):
                return self.defer_release(state,'placement_required')
            before=self.cameras.capture('external',refresh=True).rgb.copy()
            trace_picture(before,'松爪前 · 外部相机',camera='external')
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            if not self.release_only:
                status=self.release_status(state)
                if not status['release_ready']:
                    return self.defer_release(state,status['reason'])
            self.release_before=before
            self.release_deferred=False
        goal=self.CLOSE_PULSE if close else self.OPEN_PULSE
        self.action_count+=1
        reached=self.set_jaws(state,goal,closing=close)
        pulse=reached['feedback'][5][0]
        self.closed=close;self.released=not close
        if close:
            self.gripped_at=np.array(reached['tcp'])/1000
            if self.memory is not None:
                self.memory.mark(self.block,'grasp_attempted')
        else:
            self.release_time=time.monotonic()
            if self.memory is not None:
                self.memory.mark(self.block,'released',destination=self.destination)
        self.last_grip={'opening':opening,'goal_pulse':goal,'actual_pulse':pulse,
                        'contact_candidate':close and reached.get('jaw_contact',False),
                        'holding':None,'requires_visual_verification':True}
        return self.last_grip

    def released_frame(self,camera):
        frame=self.cameras.cache.get(camera)
        if frame is None or frame.stamp<self.release_time:
            frame=self.cameras.capture(camera,not_before=self.release_time)
        return frame

    def verify_wrist_placement(self,sam):
        """Use native depth in the measured opening, including when the arm hides the bin."""
        if self.container_opening is None or self.container_rim_z is None:
            return None
        frame=self.released_frame('head')
        _,transform=self.cameras.calibration(frame=frame)
        k=frame.metadata['intrinsics']
        outline=np.asarray(self.container_opening,np.float32)
        targets=segment_target(sam,frame.rgb,self.block)
        if not targets:
            return None
        bins=sam.segment(frame.rgb,text=self.destination,min_score=.6)
        footprint=container_footprint(bins)
        if footprint is None:
            return None
        for part in targets:
            if any(matching_masks(part.mask,container.mask) for container in bins):
                continue
            pixels=max(1,int(part.mask.sum()))
            overlap=float((part.mask&footprint).sum())/pixels
            if overlap<.9:
                continue
            inner=cv2.erode(part.mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
            y,x=np.where(inner&np.isfinite(frame.depth)&(frame.depth>0))
            if len(x)<30:
                continue
            z=frame.depth[y,x]
            points=np.c_[(x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z]
            center=np.median(points@transform[:3,:3].T+transform[:3,3],axis=0)
            if (self.robot.config['table_z_m']<=center[2]<self.container_rim_z
                    and cv2.pointPolygonTest(outline,tuple(center[:2]),False)>0):
                trace_picture(frame.rgb,'放置验收 · D405',masks=[part])
                return {'status':'success','summary':'松爪后腕部 RGB-D 确认目标位于容器开口内、盒沿下方。',
                        'source':'wrist_rgbd','object_xyz':center.tolist(),'container_overlap':overlap}
        return None

    def verify_placement(self):
        if self.release_before is None:
            return None
        before=self.release_before
        state=self.robot.state()
        if state['moving'] or state.get('settling') or not state['connected'] or not state['power_ok']:
            return None
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=10) as sam:
            try:
                verified=self.verify_wrist_placement(sam)
            except (RuntimeError,ValueError,httpx.HTTPError,cv2.error) as exc:
                emit(phase='observation',note=f'腕部视角不可用，改用外部画面。{exc}')
            else:
                if verified:
                    self.release_before=None
                    return verified
            after=self.released_frame('external').rgb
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
                result={'camera':'external','coordinate_frame':'pixels',
                        'gripper_command':'open' if self.released else 'close' if self.closed else None,
                        'gripper_pulse':self.robot.state()['feedback'][5][0],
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
            return self.grip(args[1])
        if name=='goto':
            point=np.asarray(args[1],float)
            if point.shape!=(3,) or not np.isfinite(point).all():
                raise ValueError('Use a finite three-coordinate task waypoint')
            waypoints={'hover':self.hover,'grasp':self.requested_grasp,'clear':self.clear,'lift':self.lift,'place':self.place}
            # Resolve a tool argument to a measured waypoint. A repeated receipt
            # or an obsolete goal never becomes an arbitrary motion command.
            distances=[(float(np.linalg.norm(point-value)),key) for key,value in waypoints.items() if value is not None]
            distance,stage=min(distances)
            if distance>=.002:
                return {'stage_complete':False,'motion_executed':False,'next_action':'Use the latest measured waypoint from robot.task or robot.measure().'}
            if self.released or (self.closed and stage in ('hover','grasp')) or (self.place_only and stage!='place'):
                return {'stage_complete':False,'motion_executed':False,'already_held':self.closed,
                        'already_released':self.released,'next_action':'Inspect the current stage with robot.task.'}
            if (not kwargs.get('dry_run') and self.result and self.result.get('stage_complete')
                    and stage==self.motion_stage==self.result.get('stage') and stage!='place'):
                return {**self.result,'motion_executed':False,'reused':True}
            point=np.asarray(waypoints[stage])
            args=(args[0],point.tolist())
            self.motion_stage=stage
            self.grasp_completed=False
            self.place_completed=False
            self.place_settled=False
            self.release_deferred=False
            self.goal=point
            if stage in ('lift','place'):
                self.terminal_pitch=None
                if not self.closed:
                    self.terminal_pitch,_=self.travel_pitch(self.robot.state(),point)
            elif stage=='grasp':
                if self.refine_at_hover and not self.closed and not kwargs.get('dry_run'):
                    self.action_count+=1
                    self.prepare_grasp(self.robot.state())
                self.goal=self.grasp
                args=(args[0],self.grasp.tolist())
                self.terminal_pitch=None
            elif stage=='clear':
                if self.gripped_at is not None:
                    point=self.clear_goal(self.gripped_at)
                    self.goal=point
                    args=(args[0],point.tolist())
                self.terminal_pitch=None
                if not self.closed:
                    self.terminal_pitch,_=self.travel_pitch(self.robot.state(),point,self.PICK_PITCHES)
            else:
                self.terminal_pitch=None
            self.action_count+=1
            self.result=None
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
        robot.check_joint_readiness(robot.state())
        right_to_left=bool(re.search(r'右[往到向至]左|right.to.left',args.task or '',re.I))
        targets=requested or tabletop_inventory(robot,destination=destination,right_to_left=right_to_left)
        if not targets or (count is not None and len(targets)!=count):
            count_note=f'任务要求 {count} 个，' if count is not None else ''
            raise ScenePoseError(f'{count_note}当前识别到 {len(targets)} 个符合条件的物体')
        order='' if requested else ('从右到左 · ' if right_to_left else '从左到右 · ')
        emit(phase='batch_plan',note=order+'依次抓放：'+'、'.join(PICK_LABELS.get(target,target) for target in targets),
             targets=targets,destination=destination)
        if held:
            emit(phase='batch_resume',note=f'从仍夹持的{PICK_LABELS.get(held,held)}续跑，后续顺序不变。')
        elif reset_before:
            return_to_initial(robot,when='before_batch')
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
            return_to_initial(robot,when='after_batch')
        finally:
            robot.close()
        summary+= '机械臂已执行回位轨迹并停稳。'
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
            raise MotionRefused(message)
        targets,destination=transfer
        named=requested_targets(args.task)
        if len(targets)<len(named) or (batch and batch[1] is not None and len(targets)!=batch[1]):
            message='Fast-RUA 解析的物体数量与指令不一致，未开始运动。'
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
        return run_batch(args,config,batch)
    return run_pick(args,config,block)


def run_pick(args,config,block,*,auto_home=True,destination='green container',memory=None):
    observe_only=bool(args.task and block is None)
    robot=Console(config);cameras=Cameras(robot,config);kernel=None
    memory=SceneMemory(config) if memory is None else memory
    reset_before,reset_after=requested_resets(args.task) if auto_home else (False,False)
    try:
        if args.automatic and auto_home:
            from nexarm_fastrua.model_runtime import ensure_models
            ensure_models(config['model_url'],lambda phase,note:emit(phase=phase,note=note))
        if args.automatic and not (observe_only or args.resume_grasp or args.continue_held):
            robot.check_joint_readiness(robot.state())
            if reset_before:
                return_to_initial(robot,when='before_pick')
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
        if objects:
            candidates=[o for o in objects if o['grasp'] is not None]
            if not candidates:
                raise ScenePoseError('识别到目标，但未测得高于桌面净空的有效抓取截面。')
            if len(candidates)>1:
                raise ScenePoseError('目标描述匹配了多个可抓物体，需要能唯一定位的描述。')
            selected=max(candidates,key=lambda o:o['top_z'])
            memory.observe(block,selected,frame)
            measured=np.asarray(selected['grasp']['grasp_xyz'])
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
                    'robot.look("all")\nThe backend checks the path to the opening. A successful placement waypoint allows the gripper to open. '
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
            prompt+='\nGoto receipts report the measured stopped pose and the residual for reference. Continue after stage_complete is true. Verify grasp and release in the live images.'
        if not (observe_only or args.continue_held or args.resume_grasp):
            prompt+='\nInspect the initial views before the first pick. If an object is already held, keep it held and report stuck without moving. Jaw aperture alone does not indicate a held object.'
        prompt+='\nrobot.things() and robot.task["scene_memory"] list previous observations across tasks. Treat these as last known positions; the backend will use them to recover views and measure again before grasping.'
        if destination!='green container':
            prompt=prompt.replace('green container',destination)
        conversation=Conversation(prompt,images_max=4,images_low=2);host=PickPlace(robot,cameras,objects,grasp,lift,conversation)
        if args.task:host.instruction=args.task
        if block:host.block=block
        host.destination=destination
        host.memory=memory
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
                    return_to_initial(robot,when='after_pick')
            emit(phase='model_finish',verdict=verdict,released=host.released)
            return verdict

        kernel=RemoteKernel(config['model_url'],host.dispatch)
        if not host.observe_only:
            prepared=kernel.run('t = robot.task')
            if prepared.error:
                raise RuntimeError(f'无法初始化 Fast-RUA 的任务坐标：{prepared.error}')
        with httpx.Client(timeout=180,trust_env=False) as api:
            for turn in itertools.count(1):
                emit(phase='model_request',turn=turn)
                for number in conversation.trim():
                    conversation.pictures.pop(number,None)
                # After a real release only a visual verdict is outstanding.
                available=[t for t in REAL_TOOLS if t['function']['name']=='finish'] if host.released else REAL_TOOLS
                response=api.post(config['model_url']+'/v1/chat/completions',json={'model':config['model'],'messages':conversation.wire(),'tools':available,'max_tokens':512,'temperature':0}).raise_for_status().json()
                message=response['choices'][0]['message'];calls=message.get('tool_calls') or []
                emit(phase='model_decision',turn=turn,message=message,timing=response.get('timing'));conversation.assistant(message.get('content') or '',calls)
                for call in calls:
                    f=call['function'];a=json.loads(f['arguments']) if isinstance(f['arguments'],str) else f['arguments']
                    if f['name']=='finish':
                        if a.get('status')=='success' and not host.observe_only and not host.released:
                            a={**a,'status':'failed','summary':'未收到容器上方松爪的到位回执。'}
                        return finish(a)
                    if host.released:
                        conversation.tool(call['id'],'Already released. Report the visual outcome using finish.')
                        continue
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
                        host.attached.clear()
                        for camera in ('head','external'):
                            try:
                                frame=host.released_frame(camera)
                                host.attached.append(conversation.picture(frame.rgb,'After opening: '+camera,kind='look'))
                            except (RuntimeError,ValueError,httpx.HTTPError) as exc:
                                emit(phase='observation',note=f'{camera} 松爪后画面不可用。{exc}')
                        if not host.attached:
                            return finish({'status':'stuck','summary':'松爪后两路图像均不可用，放置结果未核实。'})
                        continue
                    if cell.error:
                        if host.action_count>before_actions:raise RuntimeError(cell.error)
                        conversation.user('This cell performed no physical action. Correct the failed read or call '
                                          'signature. Use t = robot.task and robot.goto("left",xyz). '
                                          'Open with robot.gripper("left","open") and close with '
                                          'robot.gripper("left","close"). Inspect the latest images.')
                if host.attached or host.release_deferred:
                    next_step='Fresh physical execution images. Check the actual outcome.' if host.attached else ''
                    if host.closed and not host.release_only:
                        if host.place_completed:
                            next_step+=' Live pose confirms release_ready at the measured opening. If the view agrees, use print(robot.gripper("left","open")); robot.look("all").'
                        elif host.motion_stage=='place' or host.release_deferred:
                            next_step+=(' The jaws stayed closed. Do not pick again. Use:\n'
                                        f'p=robot.measure({destination!r})\n'
                                        'r=robot.goto("left",p["place_xyz"])\nprint(r)\n'
                                        'if r.get("release_ready"):\n    print(robot.gripper("left","open"))\n'
                                        'robot.look("all")')
                    elif host.released:
                        next_step+=f' The gripper already opened. Inspect both views for the {block} in the {destination}. The wrist view may see inside when the external view is obstructed. Call finish with the observed result. Do not repeat measurements.'
                    elif host.release_deferred:
                        next_step+=' No release was sent. Inspect robot.task and the live images before picking.'
                    conversation.user(next_step,host.attached[:])
                    host.attached.clear()
                if not calls:
                    return finish({'status':'stuck','summary':'模型未提交任务完成回执。'})
    finally:
        robot.close()
        if kernel:kernel.close()


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        emit(phase='failed',note=str(exc))
        raise
