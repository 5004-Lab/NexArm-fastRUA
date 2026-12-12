"""Deterministic grouping and selection of measured tabletop targets."""
from collections import Counter
import math
import re


def requested_direction(task):
    return bool(re.search(r'右[往到向至]左|最右|右边的|右侧的|right.to.left|rightmost', task or '', re.I))


def tabletop_groups(task):
    """Only consume complete group instructions. Keep counts/colours for the normal parser."""
    text = re.sub(r'\s+', '', task or '').rstrip('。.!！')
    text = re.sub(r'[,，]包括(?:桌面上的?)?螺丝刀$', '', text) if re.search(r'所有物[品体]|全部物[品体]', text) else text
    clauses = re.split(r'[,，;；。]?(?:先?然后|随后|接着|最后|再)(?=把|将)', text)
    groups = []
    for clause in clauses:
        match = re.fullmatch(
            r'(?:请)?(?:先)?(?:把|将)(?:(?:桌面上?|桌子上|桌上)的?)?'
            r'(?P<items>.+?)(?:按照|按)?(?:从?(?P<direction>左[往到向至]右|右[往到向至]左)(?:的?顺序)?)?'
            r'(?P<each>都|全部|依次|依此|逐个|逐把|一个个|一把把)?'
            r'放(?:入|进|到)绿色?的?(?:盒子?|容器)(?:里面?|中|内)?', clause)
        if not match:
            return None
        order = 'right_to_left' if (match['direction'] or '').startswith('右') else 'left_to_right'
        for item in re.split(r'以及|还有|和|与|及|、|，|,', match['items']):
            item = re.sub(r'^(?:全部|所有|剩余|其余)的?', '', item)
            if item in ('积木', '木块'):
                names = []
            elif item in ('物体', '物品') and (match['direction'] or match['each'] or item != match['items']):
                if len(clauses) != 1 or re.search(r'以及|还有|和|与|及|、|，|,', match['items']):
                    return None
                names = ['blue block', 'green block', 'red cylinder', 'pink puck', 'screwdriver']
            elif item in ('螺丝刀', '黄色螺丝刀', '黄螺丝刀'):
                names = ['screwdriver' if item == '螺丝刀' else 'yellow screwdriver']
            else:
                return None
            groups.append(dict(targets=names, destination='green container', order=order, count=None))
    # A plain single screwdriver request stays a single pick. Explicit counts
    # and specific item descriptions must not silently expand to a whole group.
    if len(groups) == 1 and len(groups[0]['targets']) == 1 and not match['direction']:
        return None
    if len({tuple(g['targets']) for g in groups}) != len(groups):
        return None
    return groups


def visual_labels(labels):
    # The task translator sometimes numbers generic categories. These are
    # sequence positions, not markings visible in a camera image.
    bases = [re.sub(r'\s+#?\d+$', '', label) for label in labels]
    counts = Counter(bases)
    return [base if counts[base] > 1 or base.split()[-1] in
            ('block', 'object', 'item', 'piece', 'screwdriver') else original
            for base, original in zip(bases, labels)]


def limit_inventory(labels, requested, count):
    """When N were requested and more are visible, keep the first N, in order."""
    if requested:
        remaining = Counter(requested)
        result = []
        for label in labels:
            if remaining[label]:
                result.append(label)
                remaining[label] -= 1
        return result
    return labels[:count]


def all_categories(task, labels):
    """An explicit all-items instruction can use a fresh census for arbitrary SAM3 labels."""
    text = (task or '').casefold()
    if not re.search(r'所有|全部|剩余|其余|逐个|逐件|逐把|\ball\b|\bevery\b', text):
        return None
    if re.search(r'不要|除了|仅|只|其中|别把|禁止|不含|\b(?:except|only|not)\b|'
                 r'(?:[一二两三四五六七八九十]|\d+)\s*[件只个块把]', text):
        return None
    names = list(dict.fromkeys(visual_labels(labels)))
    if not names or any(n in ('object','item','piece','block') for n in names):
        return None
    return names


def choose_target(objects, right_to_left=False):
    """Choose one current RGB-D measurement. Never manufacture depth from RGB."""
    def rank(obj):
        x1, y1, x2, y2 = obj['pixel_box']
        x = x1 + x2
        return (-x if right_to_left else x, -obj.get('score', 0),
                -obj['grasp'].get('grasp_samples', 0), y1+y2, tuple(obj['grasp']['grasp_xyz']))

    valid = [o for o in objects if o.get('grasp') and
             len(o['grasp']['grasp_xyz']) == 3 and all(map(math.isfinite, o['grasp']['grasp_xyz']))]
    return min(valid, key=rank, default=None)


def refined_target(objects, reference):
    """Re-identify the selected object in base coordinates, irrespective of wrist rotation."""
    matches = []
    for obj in objects:
        grasp = obj.get('grasp')
        if not grasp:
            continue
        xyz = grasp['grasp_xyz']
        distance = math.dist(xyz[:2], reference[:2])
        if distance <= .035 and all(map(math.isfinite, xyz)):
            matches.append((distance, grasp))
    return min(matches, key=lambda pair: pair[0])[1] if matches else None
