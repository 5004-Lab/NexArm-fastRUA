"""Task cards and curated, synthetic language supervision. No physical outcomes."""
from .task_plans import step


def card(key, title, family, texts, steps, collect, metric, *, wrong=None):
    def plan(items):
        return dict(kind='observe' if not items else 'transfer',steps=items)
    return dict(id=key,title=title,family=family,examples=texts,plan=plan(steps),
                collect=collect,metric=metric,negative=plan(wrong) if wrong is not None else None)


green='green container'
white='white bowl'
blue='blue block'
red='red cylinder'
pink='pink puck'
TASKS=[
    card('inventory','桌面盘点','观察问答',
         ['观察桌面，按颜色统计容器外的积木','数一数绿色盒子外面有哪些物体','桌面上有哪些文具？只观察'],
         [],'保留双视角帧，人工标出类别、数量和遮挡情况。','分类计数准确率、误触发动作数',
         wrong=[step([],green,'left_to_right')]),
    card('inspect','放置结果核对','观察问答',
         ['检查红色瓶盖是否在白色碗里','绿色盒子里有没有蓝色积木？','看看黄色海绵还在桌面上吗'],
         [],'同一物体分别采集容器内、容器外、挡住三种状态，遮挡标为未知。','是非准确率、未知样本误判率',
         wrong=[step(['red bottle cap'],white)]),
    card('stationery','文具收纳','单件搬运',
         ['把蓝色橡皮放进绿色盒子','请将蓝色橡皮擦放入绿色容器','Put the blue eraser in the green container'],
         [step(['blue eraser'],green)],'变化橡皮的朝向和背景，保留抓取前、离桌后、释放后的图像。','物体命中率、实际入盒率',
         wrong=[step(['blue block'],green)]),
    card('sponge','柔性物体搬运','单件搬运',
         ['把黄色海绵放进白色碗','请将黄色海绵移到白色碗里','Place the yellow sponge into the white bowl'],
         [step(['yellow sponge'],white)],'采集不同压缩量、侧放与平放状态，单列滑落和形变。','抬升保持率、无损入碗率',
         wrong=[step(['yellow sponge'],green)]),
    card('small','小件分拣','单件搬运',
         ['把红色瓶盖放入绿色盒子','请把桌面上的红色瓶盖收进绿色容器','Move the red bottle cap into the green container'],
         [step(['red bottle cap'],green)],'采集正反放置和不同高度，记录有效深度、夹持截面与空抓。','定位有效率、空抓率',
         wrong=[step(['red cylinder'],green)]),
    card('sequence','指定顺序','连续搬运',
         ['依次把红色圆柱、蓝色积木和粉色圆块放入绿色盒子','把红色圆柱、蓝色积木、粉色圆块依次放进绿色容器'],
         [step([red,blue,pink],green)],'同一组物体打乱摆放和口述顺序，逐件标注目标、实际次序和落点。','完整序列成功率、次序错误数',
         wrong=[step([blue,red,pink],green)]),
    card('ltr','左到右清台','空间顺序',
         ['把桌面上的三个积木从左到右放入绿色盒子','从左往右依次把3个积木放入绿色容器'],
         [step([],green,'left_to_right',3)],'标注外部相机中从左到右的中心位置，同一物体重复分割只计一次。','排序准确率、实例召回率',
         wrong=[step([],green,'right_to_left',3)]),
    card('rtl','反向清台','空间顺序',
         ['把桌面所有积木从右到左放进绿色盒子','从右向左把剩余积木放入绿色容器'],
         [step([],green,'right_to_left')],'加入已经入盒的积木，记录容器外实例数和操作顺序。','漏抓数、重复抓取数',
         wrong=[step([],green,'left_to_right')]),
    card('sort','双容器分类','多目标分拣',
         ['把蓝色橡皮和红色瓶盖分别放进白色碗和绿色盒子','先把蓝色橡皮放入白色碗，再把红色瓶盖放进绿色容器'],
         [step(['blue eraser'],white),step(['red bottle cap'],green)],
         '左右互换两个容器，标记每个物体的唯一目的地，保留错放反例。','物体与容器配对准确率',
         wrong=[step(['blue eraser'],green),step(['red bottle cap'],white)]),
    card('mixed','先清台再收工具','复合指令',
         ['先把桌面上的三个积木从左到右放入绿色盒子，再把螺丝刀放入绿色盒子。','把3个积木从左到右放入绿色容器，然后将螺丝刀放到绿色容器里'],
         [step([],green,'left_to_right',3),step(['screwdriver'],green)],
         '分组标注积木和工具，记录工具长度、夹持位置及容器开口。仅使用适合夹持的轻质钝头道具。','子任务覆盖率、整单完成率',
         wrong=[step([],green,'left_to_right',3)]),
    card('exclude','只取指定物体','多目标分拣',
         ['把胶带卷和黑色夹子放进白色碗','将胶带卷、黑色夹子依次放入白色碗中'],
         [step(['tape roll','black clip'],white)],'加入相似颜色的干扰物，逐件标注实际抓取实例及是否误抓。','精确率、非目标触碰数',
         wrong=[step(['tape roll'],white)]),
    card('nested','两批次归类','复合指令',
         ['先将红色圆柱和蓝色积木放入绿色盒子，再把黄色海绵放入白色碗','把红色圆柱、蓝色积木放到绿色容器里，然后将黄色海绵放入白色碗'],
         [step([red,blue],green),step(['yellow sponge'],white)],
         '保留组号、目标切换前后的画面与每件回执，分别统计两组任务结果。','分组完成率、漏执行率',
         wrong=[step([red,blue,'yellow sponge'],green)]),
]

SIM_TASKS=[
    ('libero_spatial','空间关系','改变实例位置与相对关系，比较相同任务在不同初始状态下的选择。'),
    ('libero_object','物体泛化','更换对象与干扰物，按对象划分训练和留出任务。'),
    ('libero_goal','目标条件','同类场景下改变任务目标，汇总每项条件的成功率。'),
    ('libero_10','长程操作','保留整段工具调用、失败步骤和环境终局奖励。'),
]
