"""Execute a measured tabletop pick and place with real Fast-RUA tools."""
import json
import itertools
import heapq
from concurrent.futures import ThreadPoolExecutor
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
                            RemoteKernel,ScenePoseError,container_footprint,load_config,locate,forward,inverse,emit,
                            matching_masks,outside_container,segment_target,PICK_LABELS)
from nexarm_fastrua.real_trace import picture as trace_picture
from nexarm_fastrua.visual_transfer import LABEL, literal_transfer, parts as visual_parts
from nexarm_fastrua.aperture import placement
from nexarm_fastrua.run_evidence import (scene_request,parse_scene_reply,cell_issue,
                                         same_region,external_confirmation,object_remains,full_mask)
from nexarm_fastrua.bridge_motion import PRECISION_TICKS
from nexarm_fastrua.oriented_grasp import roll_options,contact_errors
from nexarm_fastrua.console import (GRIPPER_OPEN_PULSE,GRIPPER_CLOSE_PULSE,MotionRefused,
                                   SettledShortfall,TrajectoryIncomplete,motion_failure_matches)
from nexarm_fastrua.tabletop_tools import screwdriver_group, same_handle
from nexarm_fastrua.target_order import (choose_target, refined_target, visual_labels, tabletop_groups,
                                         requested_direction, limit_inventory, all_categories)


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
# A named follow-up is separate from the automatic block inventory.
ITEM_NAMES={**PICK_LABELS,'screwdriver':'螺丝刀'}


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
    """Translate visual descriptions without restricting the classes of either endpoint."""
    from nexarm_fastrua.model_runtime import ensure_models

    def record(pair):
        if pair:
            emit(phase='task_plan',note='已解析抓取目标和放置位置，按当前相机画面定位。',
                 targets=pair[0],destination=pair[1])
        return pair

    direct=literal_transfer(task)
    if direct:
        return record(direct)
    ensure_models(config['model_url'],lambda phase,note:emit(phase=phase,note=note))
    conversation=Conversation(
        'Translate a pick and place request to English JSON with targets (list) and destination (string). '
        'Use any visually identifiable noun phrase for both roles. A destination can be any object, opening, '
        'part, surface or region. Left and right alone are valid visual descriptions. '
        'Keep relative position, order, quantity, color and shape. Use short SAM3 phrases, not commands. '
        'Do not invent categories or assume a box. Return empty fields for negations, questions or missing roles.')
    conversation.user('把右侧的物体放入左侧的物体里面。')
    conversation.assistant('{"targets":["right object"],"destination":"left object"}',[])
    conversation.user('把蓝色杯子放到红色垫子上')
    conversation.assistant('{"targets":["blue cup"],"destination":"red mat"}',[])
    conversation.user('Extract visual references: '+task)
    with httpx.Client(timeout=60,trust_env=False) as api:
        response=api.post(config['model_url']+'/v1/chat/completions',json={
            'model':config['model'],'messages':conversation.wire(),
            'temperature':0,'max_tokens':256}).raise_for_status().json()
    try:
        content=response['choices'][0]['message']['content'].strip()
        plan=json.loads(content.removeprefix('```json').removeprefix('```').removesuffix('```').strip())
        targets=plan['targets']
        destination=plan['destination']
        if isinstance(targets,str):
            targets=[targets]
        if (isinstance(targets,list) and targets and
                all(isinstance(s,str) and LABEL.fullmatch(s.strip()) for s in [*targets,destination])):
            targets=[label.strip().casefold() for label in targets]
            destination=destination.strip().casefold()
            if destination not in targets:
                return record((targets,destination))
    except (KeyError,TypeError,ValueError,IndexError,AttributeError):
        pass
    return record(literal_transfer(task,fallback=True))


def transfer_instruction(task):
    text=task.casefold()
    if re.search(r'(?:是否|有没有)\s*(?:已经)?放|(?:不要|禁止|别)\s*(?:抓|夹|拿|放|把|将|移动)|\bdo not (?:pick|grasp|place|put|drop)\b',text):
        return False
    return bool(re.search(r'(?:抓|夹|拿|把|将|\bpick\b|\bgrasp\b|\bput\b|\bplace\b|\bdrop\b)',text)
                and re.search(r'放|投|\bput\b|\bplace\b|\bdrop\b',text))


def grouped_transfer(config,task):
    """Keep a counted/ordered group separate from later named transfers."""
    parts=re.split(r'(?:然后|接着|随后|最后|再)\s*(?=把|将)',task)
    if len(parts)<2:
        return None
    group=requested_batch(parts[0])
    if group is None:
        return None
    following=[]
    for clause in parts[1:]:
        if not transfer_instruction(clause):
            raise ScenePoseError('未能明确识别积木之后的抓放指令')
        # Common literal requests need no extra model round trip. Keep other
        # descriptions (including colours and qualifiers) intact for Fast-RUA.
        literal=re.fullmatch(r'(?:把|将)\s*(?:桌面上?的)?(.+?)\s*放(?:进|入|到)\s*绿色?(?:容器|盒子?)里?[。！!，,；;\s]*',clause)
        label=next((key for key,name in ITEM_NAMES.items() if literal and name==literal[1]),None)
        if label:
            following.append((label,'green container'))
            continue
        transfer=resolve_transfer(config,clause)
        if not transfer:
            raise ScenePoseError('后续指令缺少可区分的抓取对象或放置位置')
        labels,where=transfer
        if where in GREEN_RECEPTACLE_NAMES:
            where='green container'
        following.extend((label,where) for label in visual_labels(labels))
    return group,following


def distinct_inventory(candidates):
    """Count each physical mask once, independently of SAM3 prompt order."""
    selected=[]
    for label,item in sorted(candidates,key=lambda pair:float(pair[1].score),reverse=True):
        match=next(((name,prior) for name,prior in selected if matching_masks(item.mask,prior.mask)),None)
        if match is None:
            selected.append((label,item))
            continue
        name,prior=match
        emit(phase='pick_candidates_filtered',
             note=f'同一物体重复识别，保留{PICK_LABELS.get(name,name)}，仅抓取一次。',
             kept=name,score=float(prior.score),duplicate=label,duplicate_score=float(item.score))
    return selected


def tabletop_inventory(robot,targets=None,*,destination='green container',right_to_left=False):
    camera=Cameras(robot,robot.config).capture('external',refresh=True)
    with Sam3Client(robot.config['sam3_url'],timeout_s=15) as sam:
        bins=segment_target(sam,camera.rgb,destination)
        footprint=container_footprint(bins)
        if footprint is None:
            raise ScenePoseError('外部相机未确认目标容器，无法核对剩余物体')
        category=None
        candidates=[]
        for label in dict.fromkeys(targets or PICK_LABELS):
            masks=segment_target(sam,camera.rgb,label)
            outside=outside_container(masks,footprint)
            target_name=PICK_LABELS.get(label,label)
            trace_picture(camera.rgb,f'SAM3 · 容器外 · {target_name}',masks=outside,camera='external')
            if targets is None and any(item.score<.78 for item in outside):
                if category is None:
                    category=outside_container(segment_target(sam,camera.rgb,'block'),footprint)
                    trace_picture(camera.rgb,'SAM3 · 桌面物体清单',masks=category,camera='external')
                outside=[item for item in outside if item.score>=.78
                         or any(matching_masks(item.mask,part.mask) for part in category)]
            candidates.extend((label,item) for item in outside)
    candidates=distinct_inventory(candidates)
    def position(pair):
        label,item=pair
        x1,y1,x2,y2=map(int,item.box)
        return (-(x1+x2) if right_to_left else x1+x2, y1+y2, -float(item.score), label)
    return [label for label,_ in sorted(candidates,key=position)]


def is_unlabelled_group(targets):
    return bool(targets) and all(re.fullmatch(r'(?:.+\s)?(?:block|object|item|piece)\s+#?\d+',label) for label in targets)


# Base-frame metres. Automatic observation starts at the stopped tool pose,
# with this lower overview available only if a local view misses the object.
LOW_VIEW_M=(.180,0.,.220)


def return_to_initial(robot,*,when):
    goal=np.array(LOW_VIEW_M)
    host=PickPlace(robot,None,[],goal,goal,None)
    host.motion_stage='park'
    emit(phase='park_started',note='按当前关节反馈规划低位回位路径。',when=when,goal_xyz=goal.tolist())
    for attempt in range(2):
        state=robot.state()
        robot.check_joint_readiness(state)
        origin=np.asarray(state['tcp'])/1000
        # Keep the jaw opening and roll. Check the whole route before moving,
        # then check each segment again from the latest encoder readings.
        route=host.view_route(state,origin,goal,(-55.,-60.,-50.,-65.))
        target=route[-1][1]
        try:
            state=host.follow_route(state,route)
        except (SettledShortfall,TrajectoryIncomplete) as exc:
            state=robot.state()
            robot.check_joint_readiness(state)
            if attempt or not motion_failure_matches(state,exc):
                raise
            emit(phase='joint_replan',note='按实测关节位置重新规划一次回位。',when=when)
        else:
            break
    _,orientation=host.pose_error(state,target)
    measured=np.asarray(state['feedback'])[:,0]
    host.check_joint_segment(measured,measured)
    actual=np.asarray(state['tcp'])/1000
    emit(phase='park_complete',note='低位回位轨迹已执行，机械臂已停稳。',when=when,
         goal_xyz=goal.tolist(),actual_xyz=actual.tolist(),target_pulses=target[:5].tolist(),
         actual_pulses=measured[:5].tolist(),residual_counts=int(np.max(np.abs(target[:5]-measured[:5]))),
         error_mm=float(np.linalg.norm(goal-actual)*1000),orientation_error_deg=orientation)
    return state


def locate_for_pick(robot,cameras,config,block,*,automatic,destination='green container',right_to_left=False,reference=None):
    # No intervening park. Always try the live wrist frame at the last release
    # pose first. The external camera alone cannot provide a grasp depth.
    opening=None
    def measure():
        nonlocal opening
        frame=cameras.capture('head',refresh=True)
        try:
            return locate(robot,cameras,config,block=block,destination=destination,require_grasp=True,
                          frame=frame,right_to_left=right_to_left,reference=reference)
        finally:
            opening=frame.metadata.get('scene_container')

    try:
        return measure()
    except ScenePoseError as exc:
        if not automatic or not config.get('observation_pose_pulses'):
            raise
        reason=str(exc)
    state=robot.state()
    robot.check_joint_readiness(state)
    origin=np.asarray(state['tcp'])/1000
    view=PickPlace(robot,cameras,[],origin,origin,None)
    if opening:
        view.remember_container(opening)
    for index in view.nearby_views('目标'):
        emit(phase='perception',note=f'SAM3 · {block} · 第 {index} 个就近视角')
        try:
            return measure()
        except ScenePoseError as exc:
            reason=str(exc)
            if opening:
                view.remember_container(opening)
    raise ScenePoseError(f'多视角复核未通过：{reason}。')


class PickPlace(Hover):
    TRAVEL_WEIGHTS=np.array([.25,1.,1.4,.35,.25])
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
        self.contact=(objects[0].get('grasp') or {}) if len(objects)==1 else {}
        self.motion_stage=None
        self.refine_at_hover=False
        self.hover_preview=None
        self.place_preview=None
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
        self.container_reference_rgb=None
        self.destination_anchor=None
        self.placement_issue=''
        self.source_reference=None
        self.lift_checked=False
        self.pick_missed=False
        self.place_only=False
        self.resume_place_goal=None
        self.release_only=False
        self.observe_only=False
        self.scene_transfer=False
        self.release_deferred=False
        self.last_grip=None
        self.block='green block'
        self.destination='green container'
        self.instruction='Pick the upright green block outside the container and place it in the green container.'

    def route_cost(self,state,route):
        start=np.asarray(state['feedback'])[:,0]
        pulses=np.stack([start,*(target for _,target in route)])
        delta=np.diff(pulses[:,:5],axis=0)
        travel=np.abs(delta).sum(axis=0)
        retracing=travel-np.abs(pulses[-1,:5]-start[:5])
        reversals=np.sum(delta[1:]*delta[:-1]<0,axis=0)
        return float(self.TRAVEL_WEIGHTS@(travel+retracing+12*reversals)+20*len(route))

    def pitch_bounds(self,state,goal,pitches,carrying,*,release=False):
        """Lower bounds only. An IK endpoint never authorizes a motion."""
        native=self.robot.native
        measured=native.angles(state)
        start=np.asarray(state['feedback'])[:4,0]
        scale=native.slope[:4]
        initial=start*scale+native.intercept[:4]
        weights=self.TRAVEL_WEIGHTS[:4].copy()
        if carrying:
            weights[2]+=2
        estimates=[]
        for order,pitch in enumerate(dict.fromkeys(pitches)):
            current=measured.copy()
            current[3]=pitch-current[1]-current[2]
            try:
                solutions=inverse(goal,current,native.parameters)
            except ValueError:
                continue
            costs=[]
            for angles in solutions:
                # Minimum travel over equivalent turns, allowing for rounding
                # to pulses. Stops, backtracking and reversals can only add cost.
                delta=(10*angles[:4]-initial+1800)%3600-1800
                travel=np.maximum(0,np.abs(delta/scale)-1)
                lower=float(weights@travel)+20
                costs.append((float(travel[2]),lower) if release else lower)
            if costs:
                estimates.append((min(costs),order,pitch))
        return sorted(estimates)

    def ranked_routes(self,state,origin,goal,pitches,*,carrying=False,failures=None):
        """Yield checked routes in cost order without planning dominated pitches."""
        start=np.asarray(state['feedback'])[:,0]
        pending=[]
        for bound,order,pitch in self.pitch_bounds(state,goal,pitches,carrying):
            while pending and pending[0][0]<bound:
                _,_,angle,route=heapq.heappop(pending)
                yield angle,route
            try:
                route=self.plan_motion(state,origin,goal,pitch)
            except (ValueError,RuntimeError) as exc:
                if failures is not None:
                    failures.append(f'{pitch:.1f}° · {exc}')
                continue
            score=self.route_cost(state,route)
            if carrying:
                score+=2*abs(route[-1][1][2]-start[2])
            heapq.heappush(pending,(score,order,pitch,route))
        while pending:
            _,_,angle,route=heapq.heappop(pending)
            yield angle,route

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
        if not self.fixed_elbow_pitches(state,goal):
            raise MotionRefused('目标姿态无法保持当前肘角')
        start=np.asarray(state['feedback'])[:,0]
        elbow=start[2]
        samples=[(origin,start)]
        count=max(2,int(np.ceil(np.linalg.norm(goal-origin)/.025)))
        for point in np.linspace(origin,goal,count+1)[1:]:
            wrist_pitch=float(self.robot.native.angles(state)[1:4].sum())
            pitches=sorted(self.fixed_elbow_pitches(state,point),key=lambda pitch:abs(pitch-wrist_pitch))
            for pitch in pitches:
                try:
                    target=self.pulse_goal(state,point,pitch)
                    if target[2]!=elbow:
                        continue
                except (MotionRefused,ValueError):
                    continue
                samples.append((point,target))
                state=self.planned_state(state,[(point,target)])
                break
            else:
                raise MotionRefused('当前姿态没有可保持肘角的直线路径')
        return self.join_motion_samples(samples)

    def carry_pitches(self,state,goal):
        current_pitch=float(self.robot.native.angles(state)[1:4].sum())
        return (*self.fixed_elbow_pitches(state,goal),current_pitch,*range(-90,-34,5))

    def travel_pitch(self,state,goal,pitches=None,*,validate_segment=None):
        """Choose a feasible posture with less shoulder and elbow travel."""
        origin=np.asarray(state['tcp'])/1000
        carrying=pitches is None
        if carrying:
            pitches=self.carry_pitches(state,goal)
        for pitch,route in self.ranked_routes(state,origin,goal,pitches,carrying=carrying):
            try:
                self.check_carry_route(state,route,validate_segment)
            except (RuntimeError,ValueError):
                continue
            return pitch,route
        raise RuntimeError('当前关节姿态无法规划经过碰撞检查的搬运路线')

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
        if self.motion_stage=='grasp' and 'axis_xy' in self.contact:
            state=self.center_before_close(state,correct=True)
            error_mm=float(np.linalg.norm(self.goal-np.asarray(state['tcp'])/1000)*1000)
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

    def roll_above_target(self,state,pitch):
        """Resolve the half-turn symmetry at clearance, before approaching the surface."""
        if 'axis_xy' not in self.contact:
            return []
        origin=np.asarray(state['tcp'])/1000
        if origin[2]<self.contact['top_z']+.045:
            raise MotionRefused('当前高度不足以在目标上方转腕')
        start=np.asarray(state['feedback'])[:,0]
        validate=self.empty_rim_validator()
        for pulse in roll_options(self.robot.native,state,self.grasp,pitch,self.contact['axis_xy']):
            target=start.copy()
            target[4]=pulse
            try:
                self.check_joint_segment(start,target)
                if validate:
                    validate(start,target)
            except ValueError:
                continue
            if abs(pulse-start[4])<=PRECISION_TICKS:
                return []
            return [(origin,target)]
        raise MotionRefused('当前关节行程内没有可用的对齐角度')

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
                rotation=self.roll_above_target(raised_state,pitch)
                rotated=self.planned_state(raised_state,rotation) if rotation else raised_state
                first=self.plan_motion(rotated,approach_origin,aligned,pitch)
                centered=self.planned_state(rotated,first)
                last=self.plan_motion(centered,np.asarray(centered['tcp'])/1000,self.grasp,pitch)
                source=np.asarray(centered['feedback'])[:,0]
                drift=0.
                for _,pulses in last:
                    drift=max(drift,max(np.linalg.norm(point[:2]-self.grasp[:2])
                                        for point in self.segment_tcp(source,pulses)))
                    source=pulses
                descent=retreat+rotation+first+last
                at_grasp=self.planned_state(state,descent)
                descent_cost=self.route_cost(state,descent)+10000*drift
                if 'axis_xy' in self.contact:
                    descent_cost+=35*abs(pitch+90)
                if best is not None and descent_cost+20>=best[0]:
                    continue
                separation=self.carry_path(at_grasp,self.clear_goal(self.grasp),self.PICK_PITCHES)
            except (RuntimeError,ValueError):
                continue
            score=descent_cost+self.route_cost(at_grasp,separation)
            if best is None or score<best[0]:
                best=(score,descent,self.planned_state(at_grasp,separation))
        if best is None:
            raise MotionRefused('当前姿态未找到可执行的分段下探和抬升路径')
        return best[1],best[2]

    def grasp_and_separate(self,state):
        """Select grasp and departure together before descending to the object."""
        origin=np.asarray(state['tcp'])/1000
        if 'axis_xy' in self.contact:
            return self.staged_grasp(state,origin)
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
        for pitch,descent in self.ranked_routes(state,origin,self.grasp,self.PICK_PITCHES):
            descent_cost=self.route_cost(state,descent)
            if best is not None and descent_cost+20>=best[0]:
                break
            try:
                at_grasp=self.planned_state(state,descent)
                separation=self.carry_path(at_grasp,self.clear_goal(self.grasp),self.PICK_PITCHES)
            except (RuntimeError,ValueError):
                continue
            score=descent_cost+self.route_cost(at_grasp,separation)+abs(pitch+90)
            if best is None or score<best[0]:
                best=(score,descent,self.planned_state(at_grasp,separation))
        if best is None:
            raise RuntimeError('当前目标没有同时满足下探和垂直离桌的轨迹')
        return best[1],best[2]

    def approach_plan(self,state,origin):
        # Prefer a straight approach. A direct joint path can also work when
        # crossing the base axis, provided the desk and collision checks pass.
        current_pitch=float(self.robot.native.angles(state)[1:4].sum())
        failures=[]
        pitches=(current_pitch,*self.HOVER_PITCHES)
        for pitch,route in self.ranked_routes(state,origin,self.hover,pitches,failures=failures):
            try:
                self.check_carry_route(state,route,self.empty_rim_validator())
                _,at_clear=self.grasp_and_separate(self.planned_state(state,route))
                lift=self.carry_path(at_clear,self.lift)
                if self.cached_container is not None and self.container_rim_z is not None:
                    raised=self.planned_state(at_clear,lift)
                    self.reachable_release(raised,self.cached_container,self.grasp,preview=True)
            except (ValueError,RuntimeError) as exc:
                failures.append(f'{pitch:.1f}° · {exc}')
                continue
            return route,pitch
        detail='；'.join(failures[:3]) or '候选姿态均无可用逆解'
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

    def recheck_preview(self,state,route,validate_segment=None):
        """Join a one-use plan from live feedback, holding the live roll and jaws."""
        current=np.asarray(state['feedback'])[:,0]
        checked=[]
        for point,planned in route:
            target=planned.copy()
            target[4:]=current[4:]
            try:
                self.check_joint_segment(current,target)
                if validate_segment:
                    validate_segment(current,target)
            except ValueError:
                return None
            checked.append((point,target))
            current=target
        return checked

    def movement_plan(self,state,origin):
        if not self.closed and self.motion_stage=='hover':
            preview=self.hover_preview
            self.hover_preview=None
            route=None
            validate_segment=self.empty_rim_validator()
            if preview is not None and self.action_count==1:
                candidate,pitch=preview
                route=self.recheck_preview(state,candidate,validate_segment)
            reused=bool(route)
            if not reused:
                route,pitch=self.approach_plan(state,origin)
            emit(phase='path_checked',note='接近路径已选择，发出指令前按当前反馈复查。',
                 goal=self.hover.tolist(),pitch_deg=pitch,segments=len(route),preview_reused=reused)
            return route,validate_segment
        if self.motion_stage=='grasp' and not self.closed:
            route,_=self.grasp_and_separate(state)
            if 'axis_xy' in self.contact:
                q=self.robot.native.angles(self.planned_state(state,route))
                emit(phase='planning_route',note='按实测长轴转腕，夹爪沿短边合拢。',roll_deg=round(float(q[4]),1),
                     axis_xy=self.contact['axis_xy'],width_mm=round(self.contact['width_m']*1000,1))
            emit(phase='path_checked',note='按停稳后的实测位姿规划下探。',
                 actual_xyz=origin.tolist(),goal=self.grasp.tolist(),segments=len(route))
            return route,None
        if self.motion_stage in ('clear','lift','place') and self.closed:
            pitches=self.PICK_PITCHES if self.motion_stage=='clear' else None
            validate_segment=self.rim_validator(self.gripped_at)
            preview=self.place_preview
            self.place_preview=None
            route=None
            if self.motion_stage=='place' and preview and np.array_equal(self.goal,preview[-1][0]):
                route=self.recheck_preview(state,preview,validate_segment)
            reused=bool(route)
            if not reused:
                route=self.carry_path(state,self.goal,pitches,validate_segment=validate_segment)
            elbow=[int(target[2]) for _,target in route]
            emit(phase='carry_planned',note='按实测姿态选择通过路径检查的搬运路线。',
                 goal=self.goal.tolist(),j3_pulses=elbow,segments=len(route),preview_reused=reused)
            return route,validate_segment
        return super().movement_plan(state,origin)

    def preview_pick(self,state):
        if self.cached_container is None or self.container_opening is None:
            if self.verified_container_opening() is None:
                self.find_container_view()
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            self.lift[2]=max(self.lift[2],self.container_rim_z+.14)
        if (self.destination_anchor or {}).get('inner_rim'):
            polygon=np.asarray(self.container_opening,np.float32)
            if cv2.pointPolygonTest(polygon,tuple(self.grasp[:2]),False)>=0:
                raise ScenePoseError('抓取点落在放置区域内，无法独立定位待抓物，未开始抓取。')
        if (self.destination_anchor or {}).get('inner_rim') and self.contact.get('length_m'):
            outline=np.asarray(self.container_opening)
            span=float(np.linalg.norm(outline[:,None,:]-outline[None,:,:],axis=-1).max())
            if self.contact['length_m']>span:
                raise ScenePoseError(f"已定位开口，物体当前横向长度约 {self.contact['length_m']*1000:.0f} mm，"
                                     f"开口最大跨度约 {span*1000:.0f} mm。需要调整物体朝向后插入，不能直接松爪。")
        emit(phase='planning_route',note='预先检查接近、下探、离桌、抬升和放置路线。')
        started=time.monotonic()
        route,pitch=self.approach_plan(state,np.asarray(state['tcp'])/1000)
        self.hover_preview=(route,pitch)
        emit(phase='path_checked',note='已预检悬停、下探、离桌、抬升和容器上方放置。',
             goal=self.hover.tolist(),grasp_xyz=self.grasp.tolist(),pitch_deg=pitch,segments=len(route),
             planning_s=round(time.monotonic()-started,3))

    def empty_rim_validator(self):
        if self.container_opening is None or self.container_rim_z is None:
            return None
        clearance=self.container_rim_z+self.robot.config.get('minimum_tcp_clearance_m',.01)
        return lambda start,end:self.check_rim_segment(start,end,clearance)

    def view_route(self,state,origin,goal,pitches):
        validate=self.empty_rim_validator()
        for pitch in pitches:
            try:
                route=self.plan_motion(state,origin,goal,pitch)
                self.check_carry_route(state,route,validate)
                return route
            except (ValueError,RuntimeError):
                continue
        raise MotionRefused('未找到通过碰撞和净空检查的低位取景路径')

    def nearby_views(self,subject):
        """Yield after each checked move, so a successful frame ends the search."""
        initial=self.robot.state()
        self.robot.check_joint_readiness(initial)
        start=np.asarray(initial['tcp'])/1000
        table=self.robot.config['table_z_m']
        # Pull back towards the working area from the actual release position.
        # At close range first exit vertically before looking across the table.
        centre=np.asarray(LOW_VIEW_M)
        near=(start+centre)/2
        near[2]=np.clip(start[2],table+.19,centre[2])
        poses=[]
        if start[2]<table+.125:
            poses.append((np.array([*start[:2],table+.125]),None))
        poses.extend([(near,(-65.,-60.,-70.)),
                      (centre,(-55.,-60.,-50.)),
                      (centre,(-70.,-75.)),
                      (centre,(-40.,-45.))])
        seen=set()
        index=0
        for goal,pitches in poses:
            state=self.robot.state()
            self.robot.check_joint_readiness(state)
            origin=np.asarray(state['tcp'])/1000
            validate=self.empty_rim_validator()
            try:
                if pitches is None:
                    route=self.carry_path(state,goal,validate_segment=validate)
                else:
                    route=self.view_route(state,origin,goal,pitches)
            except (ValueError,RuntimeError):
                continue
            pose=tuple(route[-1][1][:5])
            if pose in seen or pose==tuple(axis[0] for axis in state['feedback'][:5]):
                continue
            seen.add(pose)
            index+=1
            emit(phase='observation_reposition',note=f'当前视野未覆盖{subject}，就近调整腕部取景。',
                 view=index,goal=goal.tolist())
            self.move_for_observation(state,route,validate)
            yield index

    def find_container_view(self):
        for _ in self.nearby_views('容器开口'):
            if self.verified_container_opening() is not None:
                return
        raise ScenePoseError(f'放置目标 {self.destination}：{self.placement_issue or "多视角未确认放置区域"}')

    def verified_container_opening(self):
        """Acquire fresh opening geometry or revalidate a previous measurement."""
        measurement=self.read_container_opening()
        if measurement is not None and not same_region(self.destination_anchor,measurement[0]):
            emit(phase='perception',note='本帧目标与抓取前的三维位置不一致，重新核对原目标。')
            measurement=None
        if measurement is None:
            try:
                match=self.match_current_opening()
            except ScenePoseError:
                return None
            emit(phase='opening_matched',note='已用当前外部画面核对容器开口。',**match)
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

    def match_current_opening(self):
        """Check a partially occluded rim only against this pick's own measurement."""
        reference=self.container_reference_rgb
        if self.scene_transfer:
            raise ScenePoseError('场景任务需要在基坐标系复核原放置区域')
        if self.cached_container is None or self.container_opening is None or reference is None:
            raise ScenePoseError('本次抓取尚未测量容器开口')
        current=self.cameras.capture('external',refresh=True).rgb
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
            after=segment_target(sam,current,self.destination,refinement=True)
            if not after:
                raise ScenePoseError('外部相机当前未确认放置目标')
            before=segment_target(sam,reference,self.destination,refinement=True)
            match=external_confirmation(reference,before,current,after)
            if match is not None:
                return match
        raise ScenePoseError('当前画面无法核对本次抓取测得的容器开口')

    def release_heights(self,state,xy,heights):
        """Order possible heights by their minimum elbow travel, then joint cost."""
        ranked=[]
        for index,z in enumerate(heights):
            target=np.array([*xy,z])
            bound=(0.,0.)
            if getattr(self.robot,'native',None) is not None:
                pitches=self.carry_pitches(state,target)
                estimates=self.pitch_bounds(state,target,pitches,carrying=False,release=True)
                if not estimates:
                    continue
                bound=estimates[0][0]
            ranked.append((bound,index,target))
        return sorted(ranked)

    def reachable_release(self,state,center,grasp=None,*,preview=False):
        self.place_preview=None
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
            best=None
            for bound,index,target in self.release_heights(state,xy,heights):
                if best is not None and bound>best[:2]:
                    break
                try:
                    route=self.carry_path(state,target,validate_segment=validate_segment)
                except (RuntimeError,ValueError):
                    continue
                # Before grasping we need a feasible exit, not the final
                # optimum for a payload pose that has not yet been measured.
                if preview:
                    return target
                elbow_travel=abs(int(route[-1][1][2])-state['feedback'][2][0])
                score=(elbow_travel,self.route_cost(state,route),index)
                if best is None or score<best[:3]:
                    best=(*score,target,route)
            if best:
                _,_,_,target,self.place_preview=best
                return target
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
        emit(phase='planning_route',note='根据实测容器开口选择搬运路线。')
        started=time.monotonic()
        self.place=self.reachable_release(self.robot.state(),self.cached_container)
        emit(phase='container_measured',place_xyz=self.place.tolist(),opening_xy=self.container_opening,
             rim_z=self.container_rim_z,destination=self.destination,
             planning_s=round(time.monotonic()-started,3),**evidence)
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
        if self.destination_anchor is None:
            self.destination_anchor=opening
        self.cached_container=opening['center'][:2]
        self.container_rim_z=opening['top_z']
        self.container_opening=opening['opening_xy']

    def read_container_opening(self):
        f=self.cameras.capture('head',refresh=True)
        _,t=self.cameras.calibration(frame=f)
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
            masks=segment_target(sam,f.rgb,'object' if self.scene_transfer else self.destination,
                                 wrist=True,refinement=self.destination_anchor is not None)
            match,masks,mouths=placement(sam,f,t,masks,self.destination!='green container',
                                         anchor=self.destination_anchor)
        trace_picture(f.rgb,f'SAM3 · {self.destination}',masks=masks)
        if mouths:
            trace_picture(f.rgb,'SAM3 · 放置区域内沿',masks=mouths)
        if match and mouths:
            emit(phase='perception',note='按完整内沿和实测边缘高度确定三维放置中心。',
                 rim_samples=match[1],center_xyz=match[0]['center'])
        if not match:
            if not masks:
                self.placement_issue='未识别到与描述匹配的放置目标'
            elif mouths and not any(full_mask(m.mask) for m in mouths):
                self.placement_issue='开口本身被画面裁切，需将完整开口移入视野'
            elif self.destination_anchor is not None:
                self.placement_issue='复测未能确认抓取前的放置区域'
            elif mouths:
                self.placement_issue='已识别内沿，边缘有效深度不足或分布不稳定'
            else:
                self.placement_issue='已找到目标，但未定位到完整开口或可用放置面'
            emit(phase='perception',note=self.placement_issue)
        return match[:3] if match else None

    def set_jaws(self,state,goal,*,closing=False):
        started=time.monotonic()
        options={'fine_close':True} if closing and 'axis_xy' in self.contact else {}
        reached=self.robot.move_jaw(state,goal,closing=closing,accept_settled=True,**options)
        actual=reached['feedback'][5][0]
        elapsed=round(time.monotonic()-started,2)
        note='接触停稳，保持开度。' if reached.get('jaw_contact') else '夹爪开合动作已停稳。'
        emit(phase='gripper_receipt',note=note,goal_pulse=goal,actual_pulse=actual,
             residual_counts=actual-goal,elapsed_s=elapsed)
        return reached

    def adopt_contact(self,selected):
        prior=self.contact
        if 'axis_xy' in prior:
            if 'axis_xy' not in selected:
                # A close view may only show a short segment of the original object.
                selected={**prior,**selected}
            elif abs(np.dot(prior['axis_xy'],selected['axis_xy']))<np.cos(np.radians(25)):
                raise ScenePoseError('悬停复测的目标轴向变化过大，无法确认原夹持方向')
        self.contact=selected
        self.grasp=np.asarray(selected['grasp_xyz'])

    def prepare_grasp(self,state,*,require_fresh=False):
        self.robot.check_joint_readiness(state)
        pulse=state['feedback'][5][0]
        # Only skip redundant preparation of an already open jaw. A release
        # over the destination still uses the normal grip() path and receipt.
        if abs(pulse-self.OPEN_PULSE)<=PRECISION_TICKS:
            emit(phase='gripper_prepared',note='夹爪已张开，直接复测抓取点。',actual_pulse=pulse,reused=True)
        else:
            opened=self.set_jaws(state,self.OPEN_PULSE)
            emit(phase='gripper_prepared',note='悬停位置已执行张开夹爪指令。',actual_pulse=opened['feedback'][5][0])
        if visual_parts(self.block)[1] in ('screwdriver','yellow screwdriver'):
            # Once hovering, do not switch to another handle or fall back to a
            # stale height when the first handle is lost.
            _,objects,_=locate(self.robot,self.cameras,self.robot.config,block=self.block,
                               destination=self.destination)
            try:
                selected=same_handle(objects,self.requested_grasp)
            except ValueError as error:
                raise ScenePoseError(str(error)) from error
            self.adopt_contact(selected)
            emit(phase='grasp_measured',note='悬停复测已确认同一手柄和桌面净空。',
                 depth_samples=selected['grasp_samples'])
            return
        try:
            _,objects,_=locate(self.robot,self.cameras,self.robot.config,block=self.block,
                               destination=self.destination,grasp_refinement=True)
        except ScenePoseError as exc:
            if require_fresh or np.linalg.norm(self.grasp[:2])<self.NEAR_BASE_M:
                raise ScenePoseError('近处目标需要在下探前重新取得有效的夹持截面') from exc
            emit(phase='grasp_measured',note=f'悬停复测时腕部视野受限，采用初始 RGB-D 抓取点。{exc}',
                 goal=self.grasp.tolist())
            return
        selected=refined_target(objects,self.requested_grasp)
        if selected is None:
            # A different camera pose may reverse the pixel order. Never redo
            # the initial left/right ranking while hovering over a target.
            _,objects,_=locate(self.robot,self.cameras,self.robot.config,block=self.block,
                               destination=self.destination)
            selected=refined_target(objects,self.requested_grasp)
            if selected is None:
                raise ScenePoseError('悬停复测未在原位置找到有效抓取截面')
        self.adopt_contact(selected)
        emit(phase='grasp_measured',note='按悬停复测的目标截面更新夹持点。',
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

    def center_before_close(self,state,*,correct=False):
        """Use actual pose, including roll error, to qualify the contact before closing."""
        low,high=self.contact['grasp_z_window_m']
        tolerance=float(np.clip(.35*self.contact['width_m'],.0025,.006))
        for attempt in range(2):
            self.robot.check_joint_readiness(state)
            angle,cross,along=contact_errors(self.robot.native,state,self.contact)
            actual=np.array(state['tcp'])/1000
            emit(phase='grasp_measured',note='实测夹爪与物体的方向和夹持偏差。',
                 angle_error_deg=round(angle,1),lateral_error_mm=round(cross*1000,2),
                 contact_z_mm=round(actual[2]*1000,2))
            if (angle<=7 and cross<=tolerance and along<=min(.016,.25*self.contact['length_m'])
                    and low<=actual[2]<=high):
                return state
            if not correct or attempt or angle>7 or np.linalg.norm(actual-self.grasp)>.015:
                break
            # Repeat only a short checked translation. Never rotate the wrist at table height.
            pitch=float(self.robot.native.angles(state)[1:4].sum())
            route=self.plan_motion(state,actual,self.grasp,pitch)
            self.action_count+=1
            state=self.follow_route(state,route,None)
        raise MotionRefused('实测夹持点或腕角偏离目标截面，已停止合爪。')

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
        if close and 'axis_xy' in self.contact:
            state=self.center_before_close(state)
        if not close:
            self.robot.check_joint_readiness(state)
            if not (self.place_settled or self.place_completed or self.release_only):
                return self.defer_release(state,'placement_required')
            if not self.release_only:
                status=self.release_status(state)
                if not status['release_ready']:
                    return self.defer_release(state,status['reason'])
            self.release_deferred=False
        goal=self.CLOSE_PULSE if close else self.OPEN_PULSE
        self.action_count+=1
        reached=self.set_jaws(state,goal,closing=close)
        pulse=reached['feedback'][5][0]
        self.closed=close;self.released=not close
        if close:
            self.gripped_at=np.array(reached['tcp'])/1000
        self.last_grip={'opening':opening,'goal_pulse':goal,'actual_pulse':pulse,
                        'contact_candidate':close and reached.get('jaw_contact',False),
                        'holding':None,'requires_visual_verification':close}
        return self.last_grip

    def check_lift(self):
        """A closed-jaw receipt alone does not prove a payload is present."""
        grip=self.last_grip or {}
        if (self.lift_checked or not self.closed or self.motion_stage!='lift' or self.scene_transfer
                or self.source_reference is None or grip.get('opening')!='close'
                or ('axis_xy' not in self.contact and (grip.get('contact_candidate')
                    or abs(grip['actual_pulse']-self.CLOSE_PULSE)>PRECISION_TICKS))):
            return
        self.lift_checked=True
        emit(phase='perception',note='正在对照抬升前后画面，核对目标是否仍在原位。')
        with Sam3Client(self.robot.config['sam3_url'],timeout_s=15) as sam:
            before=segment_target(sam,self.source_reference,self.block,refinement=True)
            if len(before)!=1:
                return
            previous=before
            for _ in range(2):
                current=self.cameras.capture('external',refresh=True).rgb
                after=segment_target(sam,current,self.block,refinement=True)
                trace_picture(current,'抬升后原位置复核',masks=after,camera='external')
                if not object_remains(before,after) or not object_remains(previous,after):
                    return
                previous=after
        self.pick_missed=True
        emit(phase='perception',note='两帧均显示物体仍在原处，取消本次搬运。')

    def dispatch(self,name,args,kwargs):
        if self.observe_only and name not in ('task','state','look','measure','things'):
            raise MotionRefused('观察阶段仅允许读取相机和状态')
        if self.pick_missed:
            raise MotionRefused('原位置仍有目标，未进入放置阶段')
        emit(phase='tool_start',name=name,args=args,kwargs=kwargs)
        try:result=self._dispatch(name,args,kwargs)
        except Exception as error:
            emit(phase='tool_end',name=name,error=f'{type(error).__name__}: {error}')
            raise
        if name=='goto' and self.motion_stage=='lift' and result and result.get('stage_complete'):
            self.check_lift()
        emit(phase='tool_end',name=name,result=result)
        return result

    def _dispatch(self,name,args,kwargs):
        if self.released and name in ('look','measure'):
            # An old model cell may include look() after open(). Do not acquire
            # new frames or run another segmentation for a completed action.
            return {'released':True,'observation_skipped':True}
        if name=='things':
            return [{'label':self.block}] if self.objects and not self.action_count else []
        if name=='task':
            if self.observe_only:
                return {'instruction':self.instruction,'stage':'observation','motion_available':False}
            if self.closed:
                instruction=f'The {self.block} is already held. Do not pick again. '
                if self.place_only:
                    instruction+=f'Measure {self.destination}, move to its returned place_xyz, inspect, then release.'
                else:
                    instruction+='Use clear_xyz then lift_xyz, observe, and transfer to the measured container.'
                return {'instruction':instruction,'block':self.block,'stage':'place' if self.place_only else 'carry',
                        'clear_xyz':self.clear.tolist(),'lift_xyz':self.lift.tolist(),
                        'place_xyz':self.place.tolist() if self.place is not None else None,'holding_sensor':False}
            return {'instruction':self.instruction,'block':self.block,'hover_xyz':self.hover.tolist(),
                    'grasp_xyz':self.requested_grasp.tolist(),'clear_xyz':self.clear.tolist(),'lift_xyz':self.lift.tolist(),
                    'position_uncertainty_mm':15,'holding_sensor':False}
        if name=='measure':
            target=str(args[0]).strip().casefold()
            alias={'pink cylinder':'pink puck','red block':'red cylinder'}.get(target)
            if alias==self.block and target!=self.destination:
                target=alias
            if target==self.destination and not (self.observe_only or self.released):
                return self.container()
            if LABEL.fullmatch(target):
                f=self.cameras.capture('external',refresh=True)
                with Sam3Client(self.robot.config['sam3_url'],timeout_s=30) as sam:
                    masks=segment_target(sam,f.rgb,target)
                    bins=segment_target(sam,f.rgb,self.destination) if target!=self.destination else []
                trace_picture(f.rgb,f'SAM3 · {target} · 外部相机',masks=masks,camera='external')
                if bins:trace_picture(f.rgb,f'SAM3 · {self.destination} · 外部相机',masks=bins,camera='external')
                region=container_footprint(bins)
                result={'camera':'external','coordinate_frame':'pixels',
                        'gripper_command':'open' if self.released else 'close' if self.closed else None,
                        'gripper_pulse':self.robot.state()['feedback'][5][0],
                        'objects':[{'box':list(map(int,m.box)),'score':float(m.score),
                                    'in_container_projection':float((m.mask&region).sum()/max(1,m.mask.sum())) if region is not None else None}
                                   for m in masks]}
                return result
            raise ValueError('请提供可识别的物体名称或方位描述')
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


def count_tools(robot,label,destination):
    """Fresh external census only. Never use RGB coordinates for a pick."""
    frame=Cameras(robot,robot.config).capture('external',refresh=True)
    with Sam3Client(robot.config['sam3_url'],timeout_s=15) as sam:
        bins=segment_target(sam,frame.rgb,destination)
        tools=segment_target(sam,frame.rgb,label)
    if len(bins)!=1 or (footprint:=container_footprint(bins)) is None:
        raise ScenePoseError('外部相机未能唯一确认绿色容器，无法清点螺丝刀')
    outside=outside_container(tools,footprint)
    return len(distinct_inventory([(label,tool) for tool in outside]))


def confirmed_count(robot,label,destination):
    previous=None
    for _ in range(3):
        current=count_tools(robot,label,destination)
        if current==previous:
            return current
        previous=current
    raise ScenePoseError('连续取景的螺丝刀数量不一致，已停止本组任务')


def run_tool_group(args,config,group):
    from nexarm_fastrua.model_runtime import ensure_models
    ensure_models(config['model_url'],lambda phase,note:emit(phase=phase,note=note))
    label=group['targets'][0]
    destination=group['destination']
    robot=Console(config)
    try:
        robot.check_joint_readiness(robot.state())
        observed=confirmed_count(robot,label,destination)
        total=group['count'] or observed
        if not observed or observed<total:
            raise ScenePoseError(f"容器外确认 {observed} 把螺丝刀，请检查遮挡和任务数量")
        emit(phase='batch_plan',note=f'容器外确认 {observed} 把螺丝刀，逐把测量并抓放 {total} 把。')
        # Bound attempts to the initial census. Re-measure, never replay a
        # previously stored grasp or count a release as a successful transfer.
        for index in range(1,total+1):
            remaining=observed-index+1
            emit(phase='batch_item',note=f'第 {index}/{total} 把螺丝刀',index=index,total=total)
            item=argparse.Namespace(**{**vars(args),
                                      'pick_reverse':group.get('order')=='right_to_left',
                                      'task':f'抓起当前选定的一把 {label}，放入绿色容器'})
            run_pick(item,config,label,auto_home=False,destination=destination)
            current=confirmed_count(robot,label,destination)
            if current!=remaining-1:
                raise ScenePoseError(f'松爪后容器外仍识别到 {current} 把，预期 {remaining-1} 把，停止继续抓取并请核对现场')
            emit(phase='perception',note=f'复核完毕，容器外还剩 {current} 把螺丝刀。')
        if getattr(args,'inventory_group',False):
            return total
        emit(phase='model_finish',verdict={'status':'completed','visual_verified':False,
             'summary':f'已执行 {total} 次松爪，盒外检测到 {current} 把螺丝刀，盒内状态待确认。'},released=True)
    finally:
        robot.close()


def run_batch(args,config,batch,*,destination='green container',following=()):
    from nexarm_fastrua.model_runtime import ensure_models
    ensure_models(config['model_url'],lambda phase,note:emit(phase=phase,note=note))
    requested,count=batch
    requested=visual_labels(requested)
    robot=Console(config)
    reset_before,reset_after=requested_resets(args.task)
    try:
        held=requested[0] if args.continue_held and args.resume_grasp and requested else None
        if args.continue_held and held is None:
            raise MotionRefused('续跑连续抓放需要指定首件，并提供实测夹持点')
        robot.check_joint_readiness(robot.state())
        right_to_left=getattr(args,'pick_reverse',requested_direction(args.task))
        categories=getattr(args,'inventory_labels',None) or all_categories(args.task,requested)
        if categories:
            targets=tabletop_inventory(robot,categories,destination=destination,right_to_left=right_to_left)
            count=None
        else:
            targets=requested or tabletop_inventory(robot,destination=destination,right_to_left=right_to_left)
        if not requested:
            targets=limit_inventory(targets,[],count)
        if not targets or (count is not None and len(targets)!=count):
            count_note=f'任务要求 {count} 个，' if count is not None else ''
            raise ScenePoseError(f'{count_note}当前识别到 {len(targets)} 个符合条件的物体')
        # Only the first group is counted and spatially sorted. Later objects
        # are localized from new RGB-D images at their own turn.
        destinations=[destination]*len(targets)+[where for _,where in following]
        targets=[*targets,*(label for label,_ in following)]
        order='' if requested else ('从右到左 · ' if right_to_left else '从左到右 · ')
        emit(phase='batch_plan',note=order+'依次抓放：'+'、'.join(ITEM_NAMES.get(target,target) for target in targets),
             targets=targets,destination=destination,destinations=destinations)
        if held:
            emit(phase='batch_resume',note=f'从仍夹持的{PICK_LABELS.get(held,held)}续跑，后续顺序不变。')
        elif reset_before:
            return_to_initial(robot,when='before_batch')
    finally:
        robot.close()
    for index,(target,destination) in enumerate(zip(targets,destinations),1):
        name=ITEM_NAMES.get(target,target)
        emit(phase='batch_item',note=f'第 {index}/{len(targets)} 个 · {name}',block=target,index=index,total=len(targets))
        continuing=held is not None and index==1
        item=argparse.Namespace(**{**vars(args),'automatic':True,'pick_reverse':right_to_left,
                                   'task':f'抓起桌面上的{name}，放入 {destination}',
                                   'continue_held':continuing,'resume_grasp':args.resume_grasp if continuing else None,
                                   'continue_place':continuing and args.continue_place,
                                   'place_goal':args.place_goal if continuing else None})
        run_pick(item,config,target,auto_home=False,destination=destination)
    summary=f'已按顺序完成 {len(targets)} 次松爪。'
    if reset_after:
        robot=Console(config)
        try:
            return_to_initial(robot,when='after_batch')
        finally:
            robot.close()
        summary+= '机械臂已执行回位轨迹并停稳。'
    if getattr(args,'inventory_group',False):
        return len(targets)
    emit(phase='model_finish',verdict={'status':'completed','summary':summary,'visual_verified':False},released=True)


def run_inventory_groups(args,config,groups):
    """Census each requested group at its turn. Every pick gets a new wrist frame."""
    emit(phase='task_plan',note='按指令分组，组内按位置逐件抓取。',plan=groups)
    for i,group in enumerate(groups,1):
        names=group['targets']
        reverse=group['order']=='right_to_left'
        item=argparse.Namespace(**{**vars(args),'pick_reverse':reverse,
                                   'inventory_labels':names or None,'inventory_group':True})
        title='、'.join(ITEM_NAMES.get(n,n) for n in names) or '积木'
        direction='从右到左' if reverse else '从左到右'
        emit(phase='batch_plan',note=f'第 {i}/{len(groups)} 组 · {title} · {direction}，每次抓取前重新测量。')
        if names in (['screwdriver'],['yellow screwdriver']):
            run_tool_group(item,config,group)
        else:
            run_batch(item,config,([],None),destination=group['destination'])
    emit(phase='model_finish',verdict={'status':'completed','visual_verified':False,
         'summary':f'已按顺序执行 {len(groups)} 组抓放，实际放置情况请以画面为准。'},released=True)


def scene_plan(cameras,config,task):
    """Resolve implicit roles once, against numbered masks in a single wrist frame."""
    frame=cameras.capture('head',refresh=True)
    with Sam3Client(config['sam3_url'],timeout_s=20) as sam:
        items=segment_target(sam,frame.rgb,'object',wrist=True)
    visible=distinct_inventory([('object',item) for item in items if full_mask(item.mask)])
    masks=sorted((item for _,item in visible),key=lambda item:sum(item.box[::2]))
    trace_picture(frame.rgb,'当前视野 · 装配候选',masks=masks)
    if len(masks)<2:
        raise ScenePoseError('当前视野未分离出两个完整部件，请让待移动部件和装配位置同时可见。')
    numbered=frame.rgb.copy()
    for i,item in enumerate(masks,1):
        contours,_=cv2.findContours(item.mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(numbered,contours,-1,(30,235,160),2)
        x,y=map(int,item.box[:2])
        cv2.putText(numbered,str(i),(x,max(22,y)),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,130,30),2)
    conversation=Conversation(
        'Identify roles using the numbered wrist image. Output JSON only, without code. '
        'Use {"action":"place","source":2,"destination":1} with the actual numeric IDs ONLY if the '
        'task is achievable by a single vertical pick and free release without orienting, '
        'inserting, pressing or fastening. For a fit, alignment or insertion use {"action":"fit"}. '
        'If uncertain or no unique pair use {"action":"unclear"}. Do not send robot commands.')
    conversation.user(task,[conversation.picture(numbered,'Numbered candidates'),
                            conversation.picture(cameras.capture('external',refresh=True).rgb,'Context only')])
    emit(phase='model_request',turn=1,note='根据当前视野判断所需动作及部件关系。')
    with httpx.Client(timeout=60,trust_env=False) as api:
        response=api.post(config['model_url']+'/v1/chat/completions',json={
            'model':config['model'],'messages':conversation.wire(),'temperature':0,'max_tokens':160
        }).raise_for_status().json()
    message=response['choices'][0]['message']
    emit(phase='model_decision',turn=1,message=message)
    try:
        a,b=parse_scene_reply(message.get('content'),len(masks))
    except ValueError as error:
        raise ScenePoseError(str(error)) from error
    src,dst=masks[a],masks[b]
    if np.count_nonzero(src.mask & dst.mask)>.1*min(src.mask.sum(),dst.mask.sum()):
        raise ScenePoseError('两个候选区域重叠，无法独立定位。')
    emit(phase='task_plan',note=f'当前画面选取第 {a+1} 件，放置到第 {b+1} 个区域；只执行可测量的自由抓放。')
    return frame,src,dst


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config');parser.add_argument('--task');parser.add_argument('--automatic',action='store_true');parser.add_argument('--verify-only',action='store_true');parser.add_argument('--resume-grasp',nargs=3,type=float);parser.add_argument('--continue-held',action='store_true');parser.add_argument('--continue-place',action='store_true');parser.add_argument('--continue-release',action='store_true');parser.add_argument('--container-center',nargs=2,type=float);parser.add_argument('--place-goal',nargs=3,type=float);args=parser.parse_args()
    if args.verify_only:args.continue_release=True
    if args.continue_release:args.continue_place=True
    if args.continue_place:args.continue_held=True
    config=load_config(args.config)
    if args.automatic and not (args.continue_held or args.resume_grasp) and scene_request(args.task):
        return run_pick(args,config,None,auto_home=False,scene=True)
    if not (args.continue_held or args.resume_grasp) and requested_park(args.task):
        robot=Console(config)
        try:
            return_to_initial(robot,when='requested')
        finally:
            robot.close()
        return
    if args.automatic and not (args.continue_held or args.resume_grasp):
        groups=tabletop_groups(args.task)
        if groups:
            return run_inventory_groups(args,config,groups)
        group=screwdriver_group(args.task)
        if group:
            return run_tool_group(args,config,group)
    batch=None if args.continue_release else requested_batch(args.task)
    block=requested_block(args.task)
    continuing=args.continue_held or args.resume_grasp
    if args.automatic and args.task and not continuing and transfer_instruction(args.task):
        grouped=grouped_transfer(config,args.task)
        if grouped is not None:
            group,following=grouped
            return run_batch(args,config,group,following=following)
    if (args.automatic and args.task and not continuing and transfer_instruction(args.task)
            and not (batch is not None and not batch[0] and
                     re.search(r'积木|木块|物体|物品|\b(?:blocks|objects|items)\b',args.task,re.I))):
        transfer=resolve_transfer(config,args.task)
        if transfer is None:
            message='未能区分抓取与放置的两个位置，请补充名称、外观或左右方位。'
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
        if all_categories(args.task,targets):
            return run_batch(args,config,(targets,None),destination=destination)
        if len(targets)>1:
            if is_unlabelled_group(targets):
                return run_batch(args,config,([],len(targets)),destination=destination)
            return run_batch(args,config,(targets,len(targets)),destination=destination)
        return run_pick(args,config,visual_labels(targets)[0],destination=destination)
    if batch is not None:
        return run_batch(args,config,batch)
    return run_pick(args,config,block)


class MissedPick(RuntimeError):
    pass


def run_pick(args,config,block,*,auto_home=True,destination='green container',scene=False):
    reference=None
    for attempt in range(2):
        try:
            return _pick_once(args,config,block,auto_home=auto_home,destination=destination,
                              scene=scene,retry_reference=reference)
        except MissedPick as miss:
            if attempt or not args.automatic or args.continue_held or args.resume_grasp or scene:
                raise ScenePoseError('未确认物体已提起，已停止搬运。请检查物体位置和夹持空间。') from None
            reference=miss.args[0]
            emit(phase='perception',note='重新采集深度并核对原抓取点，只重试一次。')


def _pick_once(args,config,block,*,auto_home,destination,scene,retry_reference):
    observe_only=bool(args.task and block is None and not scene)
    robot=Console(config);cameras=Cameras(robot,config);kernel=None
    reset_before,reset_after=requested_resets(args.task) if auto_home else (False,False)
    try:
        if args.automatic and (auto_home or scene or observe_only):
            from nexarm_fastrua.model_runtime import ensure_models
            ensure_models(config['model_url'],lambda phase,note:emit(phase=phase,note=note))
        if args.automatic and not (observe_only or args.resume_grasp or args.continue_held):
            robot.check_joint_readiness(robot.state())
            if reset_before and retry_reference is None:
                return_to_initial(robot,when='before_pick')
        if scene:
            block,destination='object','target region'
            frame,src,dst=scene_plan(cameras,config,args.task)
            frame,objects,_=locate(robot,cameras,config,block=block,destination=destination,
                                   require_grasp=True,frame=frame,regions=(src,dst))
            if 'scene_container' not in frame.metadata:
                raise ScenePoseError('未在选定区域测得完整的三维放置面，未开始抓取。')
            contact=objects[0]['grasp']
            opening=frame.metadata['scene_container']
            if 'length_m' in contact:
                radius=cv2.pointPolygonTest(np.asarray(opening['opening_xy'],np.float32),
                                            tuple(opening['center'][:2]),True)
                if contact['length_m']*.5>radius:
                    raise ScenePoseError('目标需要定向或插入，无法通过自由松爪完成装配。')
            reverse=False
        elif args.resume_grasp or args.continue_held or observe_only:
            frame=cameras.capture('head',refresh=True);objects=[]
        else:
            emit(phase='perception',note=f'SAM3 · {block} · D405')
            reverse=getattr(args,'pick_reverse',requested_direction(args.task))
            frame,objects,_=locate_for_pick(robot,cameras,config,block,automatic=args.automatic,
                                           destination=destination,right_to_left=reverse,reference=retry_reference)
        s=robot.state();current=np.array(s['tcp'])/1000
        # Onsite confirmation fixes the aligned XY. The tall block leaves ample
        # table clearance while the fingers engage its upper part.
        grasp=np.array(args.resume_grasp) if args.resume_grasp else current.copy()
        if objects:
            selected=choose_target(objects,reverse)
            if selected is None:
                raise ScenePoseError('识别到目标，但未测得高于桌面净空的有效抓取截面。')
            objects=[selected]
            measured=np.asarray(selected['grasp']['grasp_xyz'])
            grasp[2]=measured[2]
            if args.automatic:
                grasp[:2]=measured[:2]
        container=frame.metadata.get('scene_container')
        lift=grasp.copy()
        lift[2]=max(.22,grasp[2]+.12,container['top_z']+.14 if container else .22)
        resume_placement=args.continue_place or (args.continue_held and args.resume_grasp is not None
                                                and current[2]>=lift[2]-.015)
        prompt='You are Fast-RUA operating a real NexArm. The onsite operator aligned the gripper above an upright green foam block and authorized the full pick/place. Robot tools: robot.task is a dict with grasp_xyz and lift_xyz; robot.state(); robot.goto("left",xyz); robot.gripper("left","close" or "open"); robot.look("all"); robot.measure("green container") returns a dict with place_xyz. Preserve orientation: NEVER pass pitch/yaw/roll/grip/by. First Python cell: move to grasp_xyz, close, move to lift_xyz, look all. Inspect fresh images to see if the block lifted. Then measure green container, move to its place_xyz and open. End the cell after opening. No force sensor exists. Stop and report a failure if the block was not lifted. Report actual visual evidence, not assumed success.'
        prompt+='\nUse this exact first-cell API pattern, with only two positional arguments to goto:\nt=robot.task\nprint(robot.goto("left",t["grasp_xyz"]))\nprint(robot.gripper("left","close"))\nprint(robot.goto("left",t["lift_xyz"]))\nrobot.look("all")\n'
        prompt+='\nBefore lift_xyz, go to clear_xyz to lift straight clear of the table. The backend then gradually changes native wrist pitch for a reachable lift; do not provide your own pitch/yaw/roll.\n'
        if args.continue_held:
            prompt=(f'You are Fast-RUA controlling a real NexArm already holding the {block}. '
                    'Do not grasp or close again. First cell exactly: t=robot.task; print(robot.goto("left",t["clear_xyz"])); '
                    'print(robot.goto("left",t["lift_xyz"])); robot.look("all"). Once the held object is visible, '
                    'measure the green container, move to the returned place_xyz, and visually inspect before opening. '
                    'End the cell immediately after opening.')
        if resume_placement:
            prompt=(f'You are Fast-RUA continuing a real NexArm placement. The {block} is already grasped and lifted. '
                    'Move only to the measured container waypoint. Call this first Python cell:\n'
                    'p = robot.measure("green container")\nprint(p)\n'
                    'r = robot.goto("left", p["place_xyz"])\nprint(r)\n'
                    'if r.get("release_ready"):\n    print(robot.gripper("left","open"))\n'
                    'The backend checks the path to the opening. A successful placement waypoint allows the gripper to open. '
                    'goto accepts exactly two positional arguments. Never return to the grasp, clear or lift waypoint.')
        if args.continue_release:
            prompt='You are Fast-RUA finishing a real NexArm pick/place. Grasp, lift and transfer already executed. Inspect BOTH attached CURRENT camera images. Determine whether the green block held by the gripper is above the green container opening. If it is above the opening, execute exactly: print(robot.gripper("left","open")). End the cell immediately after opening. Do not move the arm or close again. If the placement is visibly unsafe, finish stuck. This is a real robot, not simulation.'
        if args.automatic and not args.continue_held:
            prompt='You are Fast-RUA controlling a REAL NexArm with wrist D405, external RGB, and SAM3. Complete the one approved task: pick the upright green foam block outside the green container and place it inside. robot.task is a dictionary with measured hover_xyz, grasp_xyz, clear_xyz, lift_xyz. All xyz are metres in NexArm base. Use ONLY robot.goto("left",xyz), robot.gripper("left","open" or "close"), robot.look("all"), robot.measure("green container"). goto has TWO positional arguments; NEVER pass pitch/yaw/roll/grip/by or a third positional argument. The NexArm backend handles native wrist pitch for the lift. First Python cell exactly:\nt=robot.task\nprint(robot.goto("left",t["hover_xyz"]))\nprint(robot.goto("left",t["grasp_xyz"]))\nprint(robot.gripper("left","close"))\nprint(robot.goto("left",t["clear_xyz"]))\nprint(robot.goto("left",t["lift_xyz"]))\nrobot.look("all")\nInspect fresh images for successful lifting. If held, next measure green container (returns dict with place_xyz), move there, and look all. Inspect above the opening before opening the gripper in the next cell. End the cell immediately after opening. No confirmation questions; valid tool calls execute immediately.'
        if args.task and not (observe_only or args.continue_held):
            prompt=(
                f'You are Fast-RUA controlling a real NexArm. Follow robot.task["instruction"]. '
                f'SAM3 and D405 measured the requested {block}; the destination is the green container. '
                'Left and right refer to the initial wrist view. Use the measured target, without reselecting by category. '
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
                '    print(robot.gripper("left","open"))\n'
                'End the cell immediately after opening. The host advances to the next target. '
                'Report the actual outcome via finish(status="success" or "failed" or "stuck",summary="..."). '
                'For instructions outside this skill, finish stuck without issuing movement.'
            )
        if observe_only:
            prompt=(
                'You are Fast-RUA observing a real NexArm. Read the user task in robot.task["instruction"]. '
                'Use robot.look("all"), robot.state() or robot.measure(target) with a concise '
                'English visual description of any requested object. '
                'Read only. No goto, home, gripper or movement. Never pass power_ok as an argument. '
                'Answer observation requests from the evidence and finish with the actual result.'
            )
        if args.verify_only:
            prompt='You are Fast-RUA inspecting the actual result of a completed physical NexArm pick/place. The gripper already opened above the green container. Inspect BOTH current real images: determine whether the transferred green block is visible inside the green container and the gripper is empty. Do NOT move anything. Tools allowed: robot.look("all"), robot.measure("green block") returns external RGB pixel detections, robot.state(). Then call finish(status="success" or "failed" or "stuck", summary="what the real images show"). Never call goto or gripper during inspection. Do not assume success merely because commands completed.'
        if not observe_only and not args.continue_release:
            prompt+='\nGoto receipts report the measured stopped pose and the residual for reference. Continue after stage_complete is true. Inspect the lifted object before transfer. No further calls after release.'
        if not (observe_only or args.continue_held or args.resume_grasp):
            prompt+='\nInspect the initial views before the first pick. If an object is already held, keep it held and report stuck without moving. Jaw aperture alone does not indicate a held object.'
        if destination!='green container':
            prompt=prompt.replace('green container',destination)
        conversation=Conversation(prompt,images_max=4,images_low=2);host=PickPlace(robot,cameras,objects,grasp,lift,conversation)
        if args.task:host.instruction=args.task
        if scene:
            host.instruction='Pick only the selected measured object and release above the verified target. No fitting or insertion.'
            host.scene_transfer=True
        if block:host.block=block
        host.destination=destination
        host.closed=args.continue_held
        if args.continue_held and args.resume_grasp:
            host.gripped_at=np.asarray(args.resume_grasp)
        host.refine_at_hover=bool(args.automatic and objects)
        host.observe_only=args.verify_only or observe_only
        host.place_only=resume_placement
        host.resume_place_goal=args.place_goal
        if args.continue_release:host.place=current.copy();host.release_only=True
        host.cached_container=args.container_center
        if container:
            host.remember_container(container)
            if args.container_center:host.cached_container=args.container_center
        if args.continue_held:host.clear[2]=max(float(host.clear[2]),float(current[2]))
        host.goal=grasp
        if args.automatic and objects:
            host.preview_pick(s)
            frame=cameras.capture('head',refresh=True)
        pictures=[conversation.picture(frame.rgb,'Current real wrist D405 view',kind='look')]
        trace_picture(frame.rgb,'智能体输入 · D405')
        external=cameras.capture('external',refresh=True);pictures.append(conversation.picture(external.rgb,'Current real external view',kind='look'))
        host.source_reference=external.rgb.copy()
        if host.cached_container is not None and host.container_reference_rgb is None:
            host.container_reference_rgb=external.rgb.copy()
        trace_picture(external.rgb,'智能体输入 · 外部相机',camera='external')
        conversation.user(json.dumps(host.dispatch('task',(),{})),pictures)
        if host.observe_only:
            emit(phase='observation',label='开始观察任务')
        else:
            emit(phase='pick_place_started',block=block,grasp_xyz=grasp.tolist(),lift_xyz=lift.tolist())

        def finish(verdict):
            if args.automatic and not host.observe_only:
                if not host.released:
                    emit(phase='model_finish',verdict=verdict,released=host.released)
                    raise MotionRefused(verdict.get('summary') or '未确认完成抓放')
                if reset_after:
                    return_to_initial(robot,when='after_pick')
            emit(phase='model_finish',verdict=verdict,released=host.released)
            return verdict

        kernel=RemoteKernel(config['model_url'],host.dispatch)
        with ThreadPoolExecutor(max_workers=1) as startup, httpx.Client(timeout=180,trust_env=False) as api:
            # Only read the task during inference. No model-generated cell
            # can run until both the first decision and setup have finished.
            setup=None if host.observe_only else startup.submit(kernel.run,'t = robot.task')
            invalid=0
            for turn in itertools.count(1):
                if host.observe_only and turn>4:
                    raise ScenePoseError('已完成取景，模型未给出明确观察结论，未下发动作。')
                emit(phase='model_request',turn=turn)
                for number in conversation.trim():
                    conversation.pictures.pop(number,None)
                response=api.post(config['model_url']+'/v1/chat/completions',json={'model':config['model'],'messages':conversation.wire(),'tools':REAL_TOOLS,'max_tokens':512,'temperature':0}).raise_for_status().json()
                if setup is not None:
                    prepared=setup.result()
                    setup=None
                    if prepared.error:
                        raise RuntimeError(f'无法初始化 Fast-RUA 的任务坐标：{prepared.error}')
                message=response['choices'][0]['message'];calls=message.get('tool_calls') or []
                emit(phase='model_decision',turn=turn,message=message,timing=response.get('timing'));conversation.assistant(message.get('content') or '',calls)
                for call in calls:
                    f=call['function'];a=json.loads(f['arguments']) if isinstance(f['arguments'],str) else f['arguments']
                    if f['name']=='finish':
                        if a.get('status')=='success' and not host.observe_only and not host.released:
                            a={**a,'status':'failed','summary':'未收到容器上方松爪的到位回执。'}
                        return finish(a)
                    issue=cell_issue(a.get('code'),host.observe_only)
                    if issue:
                        invalid+=1
                        conversation.tool(call['id'],issue)
                        emit(phase='perception',turn=turn,note='调用格式与当前阶段不符，已拦截并请求更正。')
                        if invalid>=2:
                            raise ScenePoseError('模型未按当前阶段允许的接口返回操作，未执行无效指令。')
                        continue
                    before_actions=host.action_count
                    cell=kernel.run(a['code'])
                    if host.pick_missed:
                        raise MissedPick(host.grasp.copy())
                    emit(phase='python_result',output=cell.output,error=cell.error);conversation.tool(call['id'],cell.output+('\nERROR: '+cell.error if cell.error else ''))
                    if host.released:
                        # End this item immediately, including any later calls in
                        # the same model response. The next item gets a new host.
                        return finish({'status':'completed','source':'release_receipt','visual_verified':False,
                                       'summary':f'{PICK_LABELS.get(block,block)}已松爪。'})
                    if cell.error:
                        invalid+=1
                        if host.action_count>before_actions or invalid>=2:
                            raise RuntimeError(cell.error.strip().splitlines()[-1])
                        conversation.user('Only inspect images or measure; answer with finish. Never request motion.'
                                          if host.observe_only else
                                          'Correct the tool call. Use only the current measured waypoint and '
                                          'robot.goto("left",xyz) with two positional arguments. Never pass status fields.')
                    else:
                        invalid=0
                if host.attached or host.release_deferred:
                    next_step='Fresh physical execution images. Check the actual outcome.' if host.attached else ''
                    if host.closed and not host.release_only:
                        if host.place_completed:
                            next_step+=' Live pose confirms release_ready at the measured opening. If the view agrees, end the cell with print(robot.gripper("left","open")).'
                        elif host.motion_stage=='place' or host.release_deferred:
                            next_step+=(' The jaws stayed closed. Do not pick again. Use:\n'
                                        f'p=robot.measure({destination!r})\n'
                                        'r=robot.goto("left",p["place_xyz"])\nprint(r)\n'
                                        'if r.get("release_ready"):\n    print(robot.gripper("left","open"))\n'
                                        'else:\n    robot.look("all")')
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
