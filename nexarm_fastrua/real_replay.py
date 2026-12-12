"""Shared presentation of the real run journal for live view, replay and MP4."""
from __future__ import annotations

import json

STAGES = ('初始化', '决策', '感知', '执行', '结果')
LABELS = {
    '初始化': {
        'initializing': '正在初始化', 'model_loading': '加载 Fast-RUA 与 SAM3',
        'model_ready': '模型已就绪', 'control_claimed': '已取得控制权',
        'pick_place_started': '任务已启动', 'commissioning_note': '联调记录',
    },
    '决策': {
        'model_request': 'Fast-RUA 正在推理', 'model_decision': '模型决策',
        'task_plan': '解析任务', 'batch_plan': '连续抓放计划', 'batch_resume': '恢复抓放计划',
        'task_group': '当前任务组', 'batch_item': '当前抓放目标',
        'planning_route': '规划路径', 'carry_planned': '搬运轨迹已规划',
        'path_checked': '运动路径已检查', 'j3_replan': '重新规划轨迹', 'joint_replan': '重新规划轨迹',
    },
    '感知': {
        'perception': '识别与三维测量', 'observation': '获取相机画面', 'sam3': 'SAM3 分割',
        'target_localized': '目标已定位', 'grasp_measured': '抓取点已测量',
        'container_measured': '容器位置已测量', 'container_geometry': '测量容器几何',
        'container_scene_memory': '容器场景记录', 'scene_memory': '场景记录',
        'opening_matched': '匹配容器开口', 'pick_candidates_filtered': '筛选抓取目标',
        'placement_verified': '放置检查', 'clearance_verified': '净空检查', 'release_verified': '松爪检查',
    },
    '执行': {
        'tool_start': '调用工具', 'tool_end': '工具返回', 'python_result': 'Python 返回',
        'motion_command': '下发运动指令', 'physical_waypoint': '到达路点', 'waypoint_receipt': '路点回执',
        'observation_reposition': '调整观察姿态', 'arrival_correction': '末端到位修正',
        'gripper_receipt': '夹爪回执', 'gripper_prepared': '夹爪已张开',
        'park_started': '正在复位', 'park_complete': '已复位', 'item_complete': '单件动作结束',
        'group_complete': '本组动作结束',
    },
    '结果': {
        'model_finish': '模型反馈', 'completed': '本轮执行结束', 'failed': '执行中断',
        'stopped': '任务已停止', 'interrupted': '进程已中断', 'manual': '手动记录',
    },
}
PHASES = {key: (stage, name) for stage, group in LABELS.items() for key, name in group.items()}


def read_events(folder):
    events = []
    path = folder / 'events.jsonl'
    if path.is_file():
        with path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:  # a live writer may still be appending the last line
                    continue
                if isinstance(event, dict):
                    events.append(event)
    return events


def model_code(message):
    code = []
    for call in message.get('tool_calls') or []:
        args = call.get('function', {}).get('arguments', '')
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        if isinstance(args, dict):
            args = args.get('code') or json.dumps(args, ensure_ascii=False)
        if args:
            code.append(str(args))
    return '\n\n'.join(code)



ENGLISH = {
    'initializing': 'Initializing the run', 'model_loading': 'Loading models',
    'model_ready': 'Models ready', 'control_claimed': 'Control acquired',
    'pick_place_started': 'Starting the task', 'model_request': 'Planning the next action',
    'model_decision': 'Model reply', 'task_plan': 'Identify targets and destination',
    'batch_plan': 'Plan pick sequence', 'batch_item': 'Select the next object',
    'planning_route': 'Plan a path', 'carry_planned': 'Transfer path ready',
    'path_checked': 'Path checked', 'perception': 'Detect and measure the target',
    'observation': 'Read camera frame', 'sam3': 'Segmentation results',
    'target_localized': 'Target located', 'grasp_measured': 'Grasp point measured',
    'container_measured': 'Container position measured', 'placement_verified': 'Placement check',
    'tool_start': 'Running tool', 'tool_end': 'Tool response', 'python_result': 'Python output',
    'motion_command': 'Moving to target', 'physical_waypoint': 'Measured end-effector position',
    'waypoint_receipt': 'Waypoint feedback', 'observation_reposition': 'Adjusting camera view',
    'gripper_receipt': 'Gripper feedback', 'gripper_prepared': 'Gripper open',
    'park_started': 'Returning home', 'park_complete': 'Home position reached',
    'model_finish': 'Model assessment', 'completed': 'Run complete', 'failed': 'Run interrupted',
    'stopped': 'Run stopped', 'interrupted': 'Process interrupted', 'manual': 'Manual entry',
}
MOTIONS = {
    'observation': ('调整腕部取景', 'Adjusting camera view'),
    'hover': ('移至目标上方', 'Moving above target'),
    'grasp': ('下探抓取', 'Lowering to grasp'),
    'lift': ('抬升物体', 'Lifting object'),
    'clear': ('提离桌面', 'Clearing the table'),
    'place': ('移动到放置点', 'Moving to drop-off'),
}


def measurements(event):
    """Compact real intermediate values, in their original units except for labeled XYZ."""
    rows = []
    for key in ('targets', 'destination', 'block', 'view', 'stage', 'goal', 'goal_xyz', 'grasp_xyz',
                'actual_xyz', 'error_mm', 'depth_samples', 'pitch_deg', 'tilt_deg', 'planning_s',
                'goal_pulse', 'actual_pulse', 'target_pulses', 'actual_pulses', 'elapsed_s',
                'settled', 'stage_complete', 'released'):
        value = event.get(key)
        if value is None:
            continue
        if key in ('goal', 'goal_xyz', 'actual_xyz', 'grasp_xyz') and isinstance(value, list):
            value = [round(x*1000, 1) for x in value]
            key += '_mm'
        if isinstance(value, float):
            value = round(value, 3)
        rows.append(f'{key} = {value}')
    if event.get('phase') == 'sam3':
        detections = event.get('detections') or []
        rows.append(f"{event.get('label', 'SAM3')}  ·  {len(detections)} {'mask' if len(detections)==1 else 'masks'}")
        for i, det in enumerate(detections[:3], 1):
            rows.append(f"#{i}  score={det.get('score', 0):.3f}  box= {det.get('box')}")
    if event.get('phase') == 'tool_end' and event.get('result') is not None:
        result = event['result']
        if isinstance(result, dict):
            compact = measurements({**result, 'phase': 'value'})
            if compact:
                rows.append(compact)
            else:
                rows.extend(f'{k} = {str(v)[:80]}' for k, v in list(result.items())[:4])
        else:
            rows.append(str(result)[:250])
    return '\n'.join(rows)


def process_steps(job, events):
    """Keep the source journal intact. The player can index each step back to its event."""
    steps = []
    turn = 0
    code, snippet, goal = '', '', ''
    detections = []
    cursor = 0
    view_note = ''
    for index, event in enumerate(events):
        phase = event.get('phase', '')
        stage, title = PHASES.get(phase, ('执行', phase or '运行事件'))
        turn = event.get('turn') or turn
        text = event.get('note') or event.get('label') or ''
        english = ENGLISH.get(phase, phase.replace('_', ' ').capitalize())
        output = measurements(event)
        if phase in ('model_request', 'batch_item', 'task_plan', 'model_finish', 'failed'):
            snippet, code = '', ''
        if phase == 'observation_reposition':
            goal = output
            view_note = text
        elif phase == 'motion_command':
            title, english = MOTIONS.get(event.get('stage'), (title, english))
            if event.get('stage') == 'observation' and goal:
                output = goal + '\n' + output
                text = view_note
        elif phase == 'model_request':
            text = '根据当前观测生成下一步操作。'
        elif phase == 'sam3':
            detections.append((event.get('t', 0), output))
        elif phase == 'failed':
            output = '\n'.join(row for t, row in detections[-2:] if 0 <= event.get('t', 0)-t < 2)
        extra = dict(english=english, output=output)
        if phase == 'model_decision':
            message = event.get('message') or {}
            code = model_code(message)
            cursor, snippet = 0, ''
            extra.update(code=code, reply=message.get('content') or '')
            text = extra['reply'] or f"生成 {len(message.get('tool_calls') or [])} 个工具调用"
        elif phase == 'python_result':
            extra['output'] = str(event.get('error') or event.get('output') or '')[:800]
            snippet = ''
            text = '调用出错' if event.get('error') else '已收到工具反馈'
        elif phase == 'sam3':
            title = event.get('label') or title
            text = f"识别到 {len(event.get('detections') or [])} 个实例"
        elif phase in ('tool_start', 'tool_end'):
            name = event.get('name') or ''
            if phase == 'tool_start':
                snippet = ''
                lines = code.splitlines()
                for i in range(cursor, len(lines)):
                    if '.' + name + '(' in lines[i] or (name == 'task' and '.task' in lines[i]):
                        snippet, cursor = lines[i].strip(), i+1
                        break
            if name in ('measure', 'look'):
                stage = '感知'
            title += ' · ' + name
            text = event.get('error') or text
        elif phase == 'physical_waypoint':
            title = f"运动路点 {event.get('leg', '')}"
            if event.get('actual_xyz'):
                text = 'TCP ' + ' / '.join(f'{x*1000:.1f}' for x in event['actual_xyz']) + ' mm'
            if event.get('error_mm') is not None:
                text += f" · 偏差 {event['error_mm']:.1f} mm"
        elif phase == 'model_finish':
            verdict = event.get('verdict')
            text = verdict.get('summary', '') if isinstance(verdict, dict) else str(verdict or '')
        if snippet and (stage == '执行' or phase in ('tool_start', 'tool_end')):
            extra['code'] = snippet
        if phase == 'tool_end':
            snippet = ''
        steps.append(dict(t=max(0, event.get('t') or 0), stage=stage, title=title, text=str(text),
                          turn=turn, index=index, bad=phase == 'failed' or bool(event.get('error')), **extra))
    state = job.get('state')
    if state in LABELS['结果'] and (not events or events[-1].get('phase') != state):
        end = (job.get('finished_at') or 0) - (job.get('started_at') or 0)
        text = job.get('notes') if state == 'manual' else job.get('visual_result')
        if not text and steps and steps[-1]['stage'] == '结果':
            text = steps[-1]['text']
        steps.append(dict(t=max(end, steps[-1]['t'] if steps else 0), stage='结果',
                          title=LABELS['结果'][state], english=ENGLISH[state], text=text or '', turn=turn,
                          output=steps[-1]['output'] if steps and steps[-1]['stage']=='结果' else '',
                          bad=state in ('failed', 'interrupted')))
    return sorted(steps, key=lambda item: item['t'])
