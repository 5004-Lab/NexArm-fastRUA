"""Shared intent, measurement and recovery checks for real camera runs."""
from __future__ import annotations

import ast
import json
import re

import cv2
import numpy as np

from .grasp_geometry import container_opening, match_receptacle


def scene_request(task):
    """An assembly request with implicit roles needs vision, not inspection Python."""
    text = (task or '').casefold().strip()
    if re.search(r'不要|禁止|不许|无法|不能|别|如果|假如|观察|查看|检查|是否|能否|如何|吗|[?？]'
                 r'|\b(?:if|not|inspect|check|observe|how|can|could|is|are)\b', text):
        return False
    return bool(re.search(r'装配|组装|拼装|拼合|组合起来|\bassemble\b', text)
                and not re.search(r'放入|放进|放在|放到|移入|\b(?:put|place|drop)\b', text))


def parse_scene_reply(text, count):
    try:
        data = json.loads(text.strip().removeprefix('```json').removesuffix('```').strip())
        action = data['action']
        if action == 'fit':
            raise ValueError('需要精确对位或接触装配，现有抓放动作不能验证装配到位，未移动机械臂。')
        a, b = data['source'], data['destination']
        if (action == 'place' and type(a) is int and type(b) is int and
                1 <= a <= count and 1 <= b <= count and a != b):
            return a-1, b-1
    except (json.JSONDecodeError, TypeError, KeyError, AttributeError):
        pass
    raise ValueError('当前画面无法确定装配关系，请说明要移动哪一件、放到哪里以及所需方向。')


def cell_issue(code, read_only):
    """Validate the entire tool call before any part of a cell can move the arm."""
    if not isinstance(code,str):
        return 'Missing Python cell.'
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 'Invalid Python syntax.'
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute):
            continue
        method = node.func.attr
        if read_only and method in ('goto','gripper','home'):
            return 'Read-only observation. Use look or measure, then finish. Do not request movement.'
        if method=='goto' and (len(node.args)!=2 or node.keywords):
            return 'Only robot.goto("left", measured_xyz) is valid. State fields are not arguments.'
    return ''


def full_mask(mask):
    return (mask.ndim == 2 and mask.any() and
            not (mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()))


def same_region(anchor, opening):
    """Require agreement in the robot frame, even when the camera has turned."""
    if anchor is None:
        return True
    if np.linalg.norm(np.subtract(anchor['center'][:2],opening['center'][:2])) > .035:
        return False
    if abs(anchor['top_z']-opening['top_z']) > .025:
        return False
    a,b = [cv2.convexHull(np.asarray(r['opening_xy'],np.float32)) for r in (anchor,opening)]
    area = max(cv2.contourArea(a),cv2.contourArea(b))
    return area > 0 and cv2.intersectConvexConvex(a,b)[0] >= .40*area


def measure_region(frame, transform, masks, observed_outline, anchor=None):
    k=frame.metadata['intrinsics']
    choices=[]
    for item in masks:
        if not full_mask(item.mask):
            continue
        interior=cv2.erode(item.mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        y,x=np.where(interior & np.isfinite(frame.depth) & (frame.depth>.08) & (frame.depth<1))
        if len(x)<100:
            continue
        z=frame.depth[y,x]
        xyz=np.c_[(x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z]
        points=xyz@transform[:3,:3].T+transform[:3,3]
        opening=container_opening(points,observed_outline=observed_outline)
        if opening and same_region(anchor,opening):
            dist=0 if anchor is None else np.linalg.norm(np.subtract(anchor['center'][:2],opening['center'][:2]))
            choices.append(((dist,-float(item.score)),(opening,len(points),float(item.score),item)))
    return min(choices,key=lambda x:x[0])[1] if choices else None


def external_confirmation(reference,before,current,after):
    """A stationary distractor cannot confirm a missing target in a multi-mask scene."""
    if reference.shape != current.shape:
        return None
    previous=[d.mask for d in before if full_mask(d.mask)]
    if not previous:
        return None
    remaining=[d.mask for d in after]
    matches=[]
    for mask in previous:
        options=[]
        for i,other in enumerate(remaining):
            match=match_receptacle(reference,mask,current,other)
            if match is not None:
                options.append((match['external_match_iou'],i,match))
        if not options:
            return None
        _,index,match=max(options,key=lambda option:option[0])
        remaining.pop(index)
        matches.append(match)
    return min(matches,key=lambda match:match['external_match_iou'])


def object_remains(before,after):
    """Confirm an isolated object remains at its former location despite in-plane rotation."""
    if len(before)!=1 or len(after)!=1:
        return False
    a,b=before[0].mask,after[0].mask
    if a.shape!=b.shape or not full_mask(a) or not full_mask(b):
        return False
    def shape(mask):
        points=cv2.findNonZero(mask.astype(np.uint8))
        center,axes,_=cv2.minAreaRect(points)
        return np.array(center),max(axes),float(len(points))
    p,size,area=shape(a)
    q,span,current=shape(b)
    return bool(area>=100 and .7*area<=current<=1.35*area and .8*size<=span<=1.2*size
                and np.linalg.norm(p-q)<=max(3.,size*.18))
