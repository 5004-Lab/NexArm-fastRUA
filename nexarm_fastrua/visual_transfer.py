"""Visual references for pick/place. Category names are data, not a command grammar."""
import re
import unicodedata

# Translation shortcuts for generic references and common mistranslations.
# Unknown nouns still go to the translator and to open-vocabulary segmentation.
NOUNS = {
    '物体':'object', '物品':'object', '东西':'object', '那个':'object', '目标':'object',
    '零件':'part', '工件':'workpiece', '轴':'shaft', '轴杆':'shaft', '杆子':'rod', '杆':'rod',
    '连杆':'connecting rod', '孔':'hole', '孔洞':'hole', '轴孔':'hole', '圆孔':'round hole',
    '开口':'opening', '桶':'bucket', '筒':'tube', '管子':'tube', '管':'tube',
    '圆筒':'hollow cylinder', '底座':'base', '凹槽':'slot', '平台':'platform',
    '盒子':'box', '盒':'box', '容器':'container', '托盘':'tray', '螺丝刀':'screwdriver',
}
COLOURS = {'红':'red', '白':'white', '黑':'black', '蓝':'blue', '绿':'green',
           '黄':'yellow', '紫':'purple', '灰':'gray', '橙':'orange', '粉':'pink'}
SIDE = re.compile(r'^(?:(left|right)(?:most|[ -]hand(?: side)?| side)?(?:\s+|$)|(?:最)?([左右])(?:侧|边|面|方)?的?)')
LABEL = re.compile(r"[\w][\w .+/#'()-]{0,119}")


def parts(label):
    text = label.strip().casefold()
    match = SIDE.match(text)
    if not match:
        return '', text
    side = match[1] or ('left' if match[2]=='左' else 'right')
    return side, text[match.end():].strip() or 'object'


def reference(text, fallback=False):
    text = re.sub(r'^(?:(?:桌子上|桌面上?|桌上)的?|the |a |an )+', '', text.strip())
    side, noun = parts(text)
    if not noun or (not side and noun in ('那个','这个','它','那里','this','it','that')):
        return None
    colour = re.fullmatch(r'([红白黑蓝绿黄紫灰橙粉])色?的?(.+)', noun)
    if colour and colour[2] in NOUNS:
        noun = COLOURS[colour[1]]+' '+NOUNS[colour[2]]
    elif noun in NOUNS:
        noun = NOUNS[noun]
    elif not fallback and not noun.isascii():
        return None
    if noun in ('green box','green bin'):
        noun = 'green container'
    label = ' '.join(filter(None,[side,noun]))
    return label if LABEL.fullmatch(label) else None


def literal_transfer(task, fallback=False):
    """Parse a single explicit source and destination, including position-only pairs."""
    text = unicodedata.normalize('NFKC',task).casefold().strip(' \n。.!')
    if re.search(r'不|别把|禁止|如果|除了|观察|检查|是否|请问|可以吗|[?？]|'
                 r'\b(?:not|except|if|check|observe|then|and|all)\b',text):
        return None
    text = re.sub(r'^这是(?:一个)?[^,。;]{1,20}装配[,。;]\s*', '', text)
    match = re.fullmatch(r'(?:请|帮我|先)*\s*(?:把|将)\s*(.+?)\s*(?:放入|放进|放到|放在|移到|移至|放置到|放置在|投入)\s*(.+)',text)
    if not match:
        match = re.fullmatch(r'(?:please )?(?:put|place|move|drop) (.+?) (?:inside|into|onto|on|in|to) (.+)',text)
    if not match:
        return None
    source, dest = match.groups()
    if re.match(r'^(?:the )?(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s',source):
        return None
    if re.search(r'全部|所有|逐个|依次|依此|按照|然后|[、,;]|和|以及|与|[一二两三四五六七八九十\d][个把块]',source+dest):
        return None
    dest = re.sub(r'(?:里面?|中|内|上面?|之中)$','',dest.strip())
    a,b = reference(source,fallback),reference(dest,fallback)
    if a and b and a!=b:
        return [a],b
    return None


def prompts(noun):
    """Try the user's own category first, then equivalent visual descriptions."""
    aliases = {
        'connecting rod': ('rod','plastic rod','cylindrical rod'),
        'link': ('connecting rod','plastic rod'), 'shaft': ('rod','plastic rod','cylindrical rod'),
        'axis': ('shaft','plastic rod'), 'rod': ('plastic rod','cylindrical rod'),
        'pole': ('rod',), 'bucket': ('open cylinder','hollow cylinder'),
        'hole': ('round opening','tube opening'), 'opening': ('round opening','open end of a tube'),
        'cylinder': ('cylindrical object',), 'puck': ('round disk',),
        'item': ('object',), 'part': ('object',), 'workpiece': ('object',),
    }
    if noun in ('hole','round hole'):
        yield 'round opening'
    yield noun
    for suffix, options in aliases.items():
        if noun==suffix or noun.endswith(' '+suffix):
            for other in options:
                # Preserve modifiers but avoid repeated shape words in paraphrases.
                prefix = noun[:-len(suffix)].split()
                substitute = other.split()
                yield ' '.join([word for word in prefix if word not in substitute] + substitute)
            break


def segment_target(sam,rgb,label,*,min_score=.6,wrist=False,refinement=False):
    """Resolve direction in the image, not in the text embedding."""
    side,noun = parts(label)
    height,width = rgb.shape[:2]
    for prompt in dict.fromkeys(prompts(noun)):
        masks = sam.segment(rgb,text=prompt,min_score=min_score)
        if wrist:
            # The two jaws enter from the lower border of the wrist frame.
            # A generic 'object' query can rank them above the actual workpiece.
            masks = [m for m in masks if not (
                m.box[3]>=height-2 and m.box[1]>.52*height and
                (m.box[0]<.32*width or m.box[2]>.68*width))]
        if not masks:
            continue
        if len(masks)>1 and prompt!=noun and noun.endswith('bucket'):
            # A hollow-cylinder prompt also matches the loose rod. Prefer
            # the region containing a visible opening in this same frame.
            rims = sam.segment(rgb,text='round opening',min_score=min_score)
            supported = [m for m in masks if any(
                m.box[0] < (r.box[0]+r.box[2])/2 < m.box[2] and
                m.box[1] < (r.box[1]+r.box[3])/2 < m.box[3] for r in rims)]
            if supported:
                masks = supported
        if side and not refinement:
            def key(item):
                x = int(item.box[0])+int(item.box[2])
                return (-x if side=='right' else x,-float(item.score))
            return [min(masks,key=key)]
        return masks
    return []
