"""Text-only task planning. No control capability or model-generated code here."""
from __future__ import annotations

import json
import re
import unicodedata

from .tabletop_tools import screwdriver_group
from .target_order import tabletop_groups
from .visual_transfer import LABEL as VISUAL_LABEL, literal_transfer

PROMPT = """Parse a tabletop instruction. Output only JSON. Do not write code.
Use {"kind":"observe","steps":[]} for questions and inspections. For transfers use
{"kind":"transfer","steps":[{"targets":["blue cup","red cylinder"],"destination":"green container","order":"given","count":2}]}.
One step per destination or ordered group. Use concise English SAM3 descriptions. Preserve all attributes,
object order and pairings. Accept any visual category in either role, including parts, holes, surfaces,
or relative positions. For example right object to left object is a valid transfer.
For an unnamed group of toy blocks only,
use targets=[], order=left_to_right or right_to_left, count=the requested integer or null for all.
Never infer a missing destination or item, or omit any part. For ambiguity, negations or unsupported
actions return {"kind":"clarify","steps":[]}. Never request motion or reset directly."""

ITEMS = {
    '蓝色积木':'blue block','绿色积木':'green block','红色积木':'red cylinder','红色圆柱':'red cylinder',
    '粉色积木':'pink puck','粉色圆块':'pink puck','粉色圆盘':'pink puck','螺丝刀':'screwdriver',
    '黄色螺丝刀':'yellow screwdriver','海绵':'sponge','黄色海绵':'yellow sponge','橡皮':'eraser',
    '橡皮擦':'eraser','蓝色橡皮':'blue eraser','蓝色橡皮擦':'blue eraser','红色瓶盖':'red bottle cap','瓶盖':'bottle cap',
    '白色乒乓球':'white ping pong ball','乒乓球':'ping pong ball','蓝色杯子':'blue cup',
    '胶带卷':'tape roll','胶带':'tape roll','黑色夹子':'black clip','夹子':'clip','纸团':'paper ball',
    '白色方块':'white cube','红色方块':'red cube','蓝色方块':'blue cube','黄色方块':'yellow cube',
    '黄色积木':'yellow block','红色小球':'red ball','蓝色小球':'blue ball','软木塞':'cork',
}
COLOURS={'蓝':'blue','绿':'green','红':'red','粉':'pink','黑':'black','白':'white','黄':'yellow','橙':'orange','紫':'purple'}
CONTAINERS={'容器':'container','收纳盒':'box','盒子':'box','盒':'box','箱子':'bin','筐':'basket','篮子':'basket',
            '小碗':'bowl','碗':'bowl','托盘':'tray','盘子':'tray','杯子':'cup'}
ORDER=r'从?左[往到向至]右|从?右[往到向至]左|left[ -]to[ -]right|right[ -]to[ -]left'
RESET=r'复位|归位|回位|回零|回到(?:初始位置|原位)|回原位|回到复位位置|(?:home|reset|park)(?: (?:the )?(?:robot|arm|nexarm))?|return home'
ACTION=r'放(?:进|入|到|在|回)|投(?:入|进)|装(?:入|进)|收(?:进|入)|移(?:至|到|入)|整理到|丢进'
NEG=r'不要|不准|不可以|禁止|不可|勿|除了|如果|假如|(?<!分)别(?:把|放|动|抓|拿)|排除|除去|跳过|不许|不抓|不放|不能|(?:do not|don.t|except|without|not)\b'
NUMBER={'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10}
ASK=r'观察|看看|看一下|查看|检查|盘点|统计|数一数|识别|多少|几个|哪些|是否|有没有|告诉我|描述|确认一下|请问|能否|可以吗|吗$|能不能|可不可以|[?？]|^(?:what|where|how many|is |are |check|count|inspect|describe|look|find)\b'
BLOCK=r'拆卸|拧紧|拧开|切割|旋转|推开|打开|拉开|堆叠|叠放|倒入|倾倒|递给|启动|通电|插入|按下|stack\b|pour\b|open the|turn on|hand me'
LABEL=r"[a-z0-9][a-z0-9 .'-]{0,95}"


def step(targets,destination,order='given',count=None):
    return dict(targets=targets,destination=destination,order=order,count=len(targets) if targets else count)


def checked_plan(value):
    if not isinstance(value,dict) or set(value)!={'kind','steps'} or not isinstance(value['steps'],list):
        raise ValueError('计划需要 kind 和 steps 两个字段')
    kind=value['kind']
    if kind in ('observe','clarify','park') and not value['steps']:
        return dict(kind=kind,steps=[])
    if kind!='transfer' or not value['steps']:
        raise ValueError('搬运计划缺少步骤')
    steps=[]
    for item in value['steps']:
        if not isinstance(item,dict) or set(item)!={'targets','destination','order','count'}:
            raise ValueError('每步需要 targets、destination、order 和 count')
        names,dest,order,n=item['targets'],item['destination'],item['order'],item['count']
        if not isinstance(names,list) or any(not isinstance(x,str) or not VISUAL_LABEL.fullmatch(x)
                                             for x in [*names,dest]):
            raise ValueError('请用简短的名称、外观或方位描述目标')
        if dest in names:
            raise ValueError('抓取对象和放置目标需要能相互区分')
        if order=='one_by_one':
            if (len(value['steps'])!=1 or names not in (['screwdriver'],['yellow screwdriver']) or
                    dest!='green container' or (n is not None and (type(n) is not int or n<2))):
                raise ValueError('逐件任务需要一种螺丝刀、绿色容器和有效数量')
            steps.append(dict(item))
            continue
        if order not in ('given','left_to_right','right_to_left') or (not names and order=='given'):
            raise ValueError('未指定物体时，请说明按哪个方向依次抓取积木')
        if n is not None and (type(n) is not int or n<1):
            raise ValueError('数量必须为正整数')
        if names and n is None and order in ('left_to_right','right_to_left'):
            steps.append(dict(item))
            continue
        if names and len(names)!=n:
            raise ValueError('计划数量与物体清单不一致')
        steps.append(step(names,dest,order,n))
    return dict(kind=kind,steps=steps)


def name(text,container=False):
    text=re.sub(r'^(?:请|把|将|先|再|然后|接着|随后|最后|抓取|抓起|夹起|拿起|拿走|桌面上?|桌子上|桌上|的|the |a |an )+','',text.strip())
    text=re.sub(r'(?:里[面边]?|中|内|里面|上面|上)$','',text.strip())
    if container:
        cn=re.fullmatch(r'(?:开口的?)?([蓝绿红粉黑白黄橙紫])?色?(?:的)?(收纳盒|盒子?|容器|箱子|筐|篮子|小?碗|托盘|盘子|杯子)',text)
        if cn:
            colour,shape=cn.groups()
            if colour=='绿' and shape in ('容器','盒子','盒'):
                return 'green container'
            return ' '.join(filter(None,[COLOURS.get(colour),CONTAINERS[shape]]))
    if not container:
        orientation=re.fullmatch(r'(竖立|直立|平放|横放)的?(.+)',text)
        if orientation and orientation[2] in ITEMS:
            return ('upright ' if orientation[1] in ('竖立','直立') else 'horizontal ')+ITEMS[orientation[2]]
    if text in ITEMS:
        return ITEMS[text]
    if re.fullmatch(LABEL,text) and not re.search(r'\b(?:and|then|except|only|next|into|from|put|place|drop|other|it|that|them|some|all|any|one|two|three|four|five|six|seven|eight|nine|ten|objects?|things?|items?|\d+)\b',text):
        return text
    return None


def sequence(text):
    return re.split(r'\s*(?:、|和|以及|还有|与|及|,|\band\b)\s*',text.strip(' ,'))


def literal(clause):
    order='given'
    if re.search(ORDER,clause):
        order='right_to_left' if re.search(r'右[往到向至]左|right[ -]to[ -]left',clause) else 'left_to_right'
        clause=re.sub(ORDER,'',clause)
    clause=re.sub(r'依次|依此|按顺序|逐个|一个个|分别|按放(?=入)','',clause.replace('依此按放入','依次放入'))
    parts=re.split(ACTION,clause)
    if len(parts)!=2:
        en=re.fullmatch(r'(?:please )?(?:put|place|drop|move) (.+?) (?:in|inside|into|to) (.+)',clause)
        if not en:
            return None
        parts=en.groups()
    source,goal=parts
    source=source.strip(' ,')
    source=re.sub(r'^(?:the )?([0-9]+) blocks$',r'\1个积木',source)
    destinations=[name(x,True) for x in sequence(goal)]
    if not all(destinations):
        return None
    source=re.sub(r'^(?:先|请|帮我|把|将|抓取|抓起|夹起|拿起|桌面上?|桌子上|桌上|的|剩余|其余|全部|所有|这|the )+','',source.strip())
    group=re.fullmatch(r'(?:(\d+|[一二两三四五六七八九十])\s*[个块])?\s*(?:积木|木块|blocks?)',source)
    if group and len(destinations)==1:
        raw=group[1]
        return [step([],destinations[0],order if order!='given' else 'left_to_right',
                     int(raw) if raw and raw.isdigit() else NUMBER.get(raw))]
    colours=re.fullmatch(r'(?:(\d+|[一二两三四五六七八九十])[个块])?积木按(?:照)?(.+)',source)
    if colours:
        labels=[name(s+'积木') for s in sequence(colours[2])]
        if colours[1] and (NUMBER.get(colours[1]) or int(colours[1]))!=len(labels):
            raise ValueError('积木数量和指定的颜色顺序不一致')
    else:
        labels=[name(x) for x in sequence(source)]
    if not all(labels):
        return None
    if len(destinations)==1:
        return [step(labels,destinations[0],order)]
    if len(destinations)==len(labels) and order=='given':
        return [step([x],dest) for x,dest in zip(labels,destinations)]
    raise ValueError('请逐一说明每个物体对应的容器')


def normalized(text):
    if not isinstance(text,str) or not 0<len(text.strip())<=800:
        raise ValueError('请输入 1 至 800 字的任务')
    text=unicodedata.normalize('NFKC',text).casefold().strip(' \n.!。')
    text=re.sub(r'\s+',' ',text).replace('绿色盒子内','绿色盒子里')
    return re.sub(r'([红绿蓝粉黄黑白])(?=积木|盒子?|容器|圆柱|圆块|方块|碗|筐)',r'\1色',text.replace('粉红色','粉色'))


def parse_task(task,model=None):
    text=normalized(task)
    direct=literal_transfer(task)
    if direct:
        return dict(kind='transfer',steps=[step(*direct)],source='规则',reset_before=False,reset_after=False)
    groups=tabletop_groups(task)
    if groups:
        return dict(kind='transfer',steps=groups,source='规则',reset_before=False,reset_after=False)
    group=screwdriver_group(task)
    if group:
        return dict(kind='transfer',steps=[group],source='规则',reset_before=False,reset_after=False)
    if re.fullmatch(r'(?:请|让|把|将|机械臂|机器人|真机|nexarm|\s)*(?:'+RESET+r')',text):
        return {'kind':'park','steps':[],'source':'规则'}
    if re.search(ASK,text) or re.match(r'^(?:只看|只观察|不要动|只识别)',text):
        return {'kind':'observe','steps':[],'source':'规则'}
    text=re.sub(r'(?:不要|不用|无需|不必|不|跳过)(?:再)?(?:'+RESET+r')[,; ]*','',text)
    if re.search(NEG,text) or re.search(BLOCK,text):
        raise ValueError('存在排除条件或当前未支持的动作，请明确列出要搬运的物体与放置位置')
    start=re.match(r'^(?:请)?(?:先|开始前)?(?:'+RESET+r')(?:后|,|;|再|然后|\s)+',text)
    if start:
        text=text[start.end():]
    end=re.search(r'[,; ]*(?:最后|然后|再|完成后|结束后|并|finally |then )(?:自动)?(?:'+RESET+r')$',text)
    if end:
        text=text[:end.start()]
    if not re.search(ACTION+r'|\b(?:put|place|drop|move)\b|放|投|收纳',text):
        raise ValueError('请说明要观察的内容，或指定抓取对象和放置位置')
    if re.search(r'它们?|那个|这个|同上|那里|\b(?:it|them|there)\b',text):
        raise ValueError('请写出具体的物体和目标容器，避免代词指向不明')
    parts=re.split(r'\s*[,;。]?\s*(?:然后|接着|随后|最后|再|;|\bthen\b|[,。](?=把|将))\s*',text)
    parts=[p.strip(' ,') for p in parts if p.strip(' ,')]
    steps=[]
    source='规则'
    for part in parts:
        direct=literal_transfer(part)
        items=[step(*direct)] if direct else literal(part)
        if items is None and model is None:
            fallback=literal_transfer(part,fallback=True)
            if fallback:items=[step(*fallback)]
        if items is None:
            if model is None:
                raise ValueError('需要 Fast-RUA 解析这条描述，或将指令拆为“把物体放入容器”')
            reply=checked_plan(model(part))
            if reply['kind']!='transfer':
                fallback=literal_transfer(part,fallback=True)
                if fallback and reply['kind']=='clarify':
                    steps.append(step(*fallback))
                    continue
                raise ValueError('请补充抓取对象和放置位置的名称、外观或方位')
            items=reply['steps']
            if any(x['order']=='one_by_one' or (x['targets'] and x['count'] is None) for x in items):
                raise ValueError('请明确说明要逐个搬运的物体和目标容器')
            # A fallback translation must preserve explicit order, counts and named items.
            if re.search(ORDER,part):
                direction='right_to_left' if re.search(r'右[往到向至]左|right[ -]to[ -]left',part) else 'left_to_right'
                if not all(x['order']==direction for x in items):
                    raise ValueError('模型未保留指定的空间顺序，请分步描述')
            counted=re.search(r'(\d+|[一二两三四五六七八九十])\s*[个块]\s*(?:积木|木块)',part)
            if counted:
                raw=counted[1]
                total=int(raw) if raw.isdigit() else NUMBER[raw]
                if any(not x['count'] for x in items) or sum(x['count'] for x in items)!=total:
                    raise ValueError('模型返回数量与指令不一致，请明确每件物体')
            labels=[label for x in items for label in x['targets']]
            components=re.split(ACTION,part)
            requested=components[0] if len(components)==2 else part
            for token in re.findall('|'.join(map(re.escape,sorted(ITEMS,key=len,reverse=True))),requested):
                if not any(label==ITEMS[token] or label.endswith(' '+ITEMS[token]) for label in labels):
                    raise ValueError('模型遗漏了指令中的物体，请分步描述')
            if len(components)==2:
                expected=[name(x,True) for x in sequence(components[1])]
                if all(expected) and expected!=[x['destination'] for x in items]:
                    raise ValueError('模型返回的容器与指令不一致，请明确列出分组')
            if any(not x['targets'] for x in items) and not re.search('积木|木块|blocks',part):
                raise ValueError('未识别到指定物体，无法按积木清单执行')
            source='Fast-RUA'
        steps.extend(items)
    plan=checked_plan(dict(kind='transfer',steps=steps))
    return dict(plan,source=source,reset_before=bool(start),reset_after=bool(end))


def model_parser(url):
    def translate(text):
        from .model_runtime import ensure_models
        import httpx
        ensure_models(url,lambda *args:None)
        body={'model':'Fast-RUA-4B-SFT','temperature':0,'max_tokens':768,
              'messages':[{'role':'system','content':PROMPT},{'role':'user','content':text}]}
        try:
            with httpx.Client(timeout=70,trust_env=False) as api:
                response=api.post(url.rstrip('/')+'/v1/chat/completions',json=body).raise_for_status().json()
        except (httpx.HTTPError,ValueError) as exc:
            raise ValueError('Fast-RUA 解析服务暂不可用，请检查 5090 连接') from exc
        try:
            return json.loads(response['choices'][0]['message']['content'].strip().removeprefix('```json').strip('` \n'))
        except (IndexError,KeyError,TypeError,ValueError) as exc:
            raise ValueError('模型返回的任务格式不完整，请明确指定要放入的物体与容器') from exc
    return translate
