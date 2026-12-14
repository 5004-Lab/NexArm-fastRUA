// Shared by the text, contents, evidence pages and exported illustrations.
export const paperTitle = '基于操作经验图谱的 Fast-RUA 连续动作生成方法'
export const subheads = {
  recognition: '示范事件时窗划分',
  trajectory: '交互点轨迹提取',
  techniques: '跨模态操作模式辨识',
  detect: '操作情境语义解析',
  patterns: '隐状态运动基元分解',
  net: '时序属性图谱构建',
  encoding: '经验路径联合编码',
  training: '图谱条件策略微调',
  learning: '样条残差轨迹解码',
}
export const stepNotes = {
  recognition: '按时间戳将讲解和字幕定位到示范画面，选取操作连续且交互点可见的区间。',
  trajectory: '以首帧为参照估计后续位移，将每段操作表示为带时间戳的 64 个二维坐标。',
  techniques: '结合局部图像、位移序列和同期讲解辨识操作模式，提取速率、幅度、频率和驻留比例。',
  detect: '从已辨识的片段中提取动作发生的局部条件，用原片和讲解标明意图推断的依据。',
  patterns: '根据运动速率、方向和转角估计四个隐状态，计算各状态的驻留时间、行程和转移次数。',
  net: '以片段为索引，将情境、动作和意图假设关联到相应的基元统计，形成可追溯的经验路径。',
  encoding: '将每条经验路径的语义描述和 24 维运动属性投影到同一特征空间。',
  training:
    '将训练图谱的路径表示注入 Fast-RUA，以示范后半段为监督信号，联合微调低秩适配器和动作预测头。',
  learning: '根据图像和前 32 个观测点估计运动趋势，用三次样条拟合整体形状，逐点修正后续 32 个位置。',
}
const chapter = (title, objective, input, output, keys, signals, equation) => [
  title,
  objective,
  input,
  output,
  [...keys.map((k, i) => [subheads[k], stepNotes[k], signals[i]]), ['输出', output, signals.at(-1)]],
  equation,
  objective,
  '',
]
export const sections = {
  overview: [
    '引言',
    '其他示范中归纳的操作经验能否改善后续动作预测？',
    '示范视频、讲解及历史观测',
    '后续操作轨迹',
    [
      ['示范观察', '提取交互点轨迹', 'P'],
      ['操作辨识', '确定操作模式', 'y'],
      ['经验表征', '建立时序经验图谱', 'G'],
      ['动作生成', '预测后续轨迹', 'Ŷ'],
    ],
    'G=C(D), \\quad \\widehat Y=f_{\\theta}(I,X,G)',
  ],
  dataset: [
    '数据集构建',
    '如何按原片划分示范？',
    '原片及时间戳',
    '分区样本',
    [
      ['来源分区', '按原片摘要隔离样本', 'v'],
      ['文稿整理', '保留真实时间区间', 'D'],
      ['轨迹提取', '均匀采样 64 点', 'P'],
      ['监督构造', '以前段预测后段', 'X,Y'],
    ],
    'D_i=(v_i,[a_i,b_i],P_i,z_i,s_i)',
  ],
  perception: chapter(
    '交互点轨迹驱动的跨模态操作辨识',
    '如何从异步讲解中确定操作发生的时段和运动模式？',
    '教学示范及讲解',
    '带语义类别的时序轨迹',
    ['recognition', 'trajectory', 'techniques'],
    ['D', 'P', 'y'],
    '\\hat y_i=R(I_i,P_i,D_i)',
  ),
  discovery: chapter(
    '基于运动基元转移的操作经验表征',
    '如何描述同一操作在不同情境下的节律差异？',
    '轨迹及其情境线索',
    '带基元属性的操作经验图谱',
    ['detect', 'patterns', 'net'],
    ['c', 'm', 'G'],
    'E_i=(c_i,a_i,m_i,r_i)',
  ),
  generation: chapter(
    '图谱条件下的 Fast-RUA 连续动作生成',
    '如何将离散的经验路径转化为连续的动作序列？',
    '训练图谱、当前图像及观测前缀',
    '未来 32 步的二维位置',
    ['encoding', 'training', 'learning'],
    ['z', 'θ', 'Ŷ'],
    '\\widehat Y=f_\\theta(I,X,G)',
  ),
  results: ['实验结果', '在同一验证集上评价各模型。'],
}
for (const [k, t] of Object.entries(subheads)) sections[k] = [t]
