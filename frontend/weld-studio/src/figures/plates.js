import { h } from 'vue'
import { sections, subheads } from '../methodBank.js'
import {
  G,
  box,
  disc,
  path,
  line,
  lst,
  math,
  title,
  left,
  image,
  arrow,
  block,
  tag,
  dotbox,
  strip,
  shell,
  fmt,
  grid,
  plot,
  sequence,
  node,
  miniGraph,
  ink,
  white,
  blue,
  green,
  peach,
  cream,
  sky,
  gold,
  state,
  navy,
  red,
} from './illustration.js'
import fillet from './fillet.png'
import attributes from './attributes.png'
const inset = (x, y, width, height, viewBox) =>
  h('svg', { x, y, width, height, viewBox, overflow: 'hidden' }, [image(attributes, 0, 0, 1536, 1024)])
import optical from './flow.png'
import operator from './operator.png'
const groupTitles = (key) => sections[key][0]
const steps = Object.values(subheads)
const letter = (x, y, s) => title(x, y, s, 27, '#bb361b')
const tip = (x, y, label) => G(block(x, y - 18, x, y + 18, 15), left(x + 27, y, label, 21, 600))
const palette = ['#0072bd', '#d95319', '#008574', '#744798']
const history = '#5e6f82',
  forecast = '#006db1',
  actual = '#b54f21'
const label = (x, y, name, c, dash = '') =>
  G(line(x, y, x + 37, y, c, 3.7, dash), left(x + 45, y, name, 20))
const xy = (x, y, w, H, r) =>
  plot(x, y, w, H, [{ data: r.xy, color: navy, points: true }], {
    xl: '横坐标  x / W',
    yl: '纵坐标  y / H',
    invert: true,
    mark: r.xy[0],
  })
const wave = (x, y, w, H, r, k, color, yl, yd = 2) =>
  plot(x, y, w, H, [{ data: r.motion[k].map((v, i) => [r.times[i] - r.times[0], v]), color }], {
    xl: '片段时间  t / s',
    yl,
    xd: 1,
    yd,
    xdom: [0, r.motion.duration],
  })
function projected(x, y, w, H, { v, p }) {
  const X = v.xy.slice(0, 32)
  return G(
    plot(
      x,
      y,
      w,
      H,
      [
        { data: X, color: history },
        { data: v.xy.slice(31), color: actual, dash: '8 5' },
        { data: [X[31], ...p.pred], color: forecast },
      ],
      { xl: '横坐标  x / W', yl: '纵坐标  y / H', mark: X[31], invert: true },
    ),
    label(x - 40, y - 34, '观测', history),
    label(x + w * 0.32 - 12, y - 34, '参照', actual, '8 5'),
    label(x + w * 0.7, y - 34, '预测', forecast),
  )
}
function glyph(x, y, w, h, t, k, src) {
  const p = t.xy[k],
    a = x + p[0] * w,
    b = y + p[1] * h
  return G(
    box(x, y, w, h, sky, '#152535', 1.5),
    src
      ? image(src, x, y, w, h)
      : G(
          line(x, b, x + w, b, '#8099aa', 1, '4 4'),
          line(a, y, a, y + h, '#8099aa', 1, '4 4'),
          math(x + w / 2, y + h * 0.84, 'p' + k),
        ),
    disc(a, b, 9, 'none', '#172731', 4),
    disc(a, b, 9, 'none', '#ffe04a', 2.5),
    disc(a, b, 2.6, '#ffdd26', 'none'),
  )
}
const networks = (x, y) =>
  G(
    [0, 1, 2].map((j) =>
      G(
        ...[0, 1, 2].map((k) => line(x, y + j * 35, x + 74, y + k * 35, '#45515d', 1.25)),
        ...[0, 1].map((k) => line(x + 74, y + j * 35, x + 141, y + 16 + k * 36, '#45515d', 1.25)),
      ),
    ),
    [0, 1, 2].map((j) => G(disc(x, y + j * 35, 10, blue), disc(x + 74, y + j * 35, 10, gold))),
    [0, 1].map((j) => disc(x + 141, y + 16 + j * 36, 10, '#efac7c')),
  )
const posterior = (t) => t.motion.posterior.map((r) => r.indexOf(Math.max(...r)))
export function intro({ t }) {
  return G(
    box(2, 2, 1436, 616),
    strip(2, 2, 1436, 53, '从局部情境辨识操作节律', blue),
    image(operator, 22, 100, 395, 264),
    title(220, 396, '操作者根据局部变化调整动作', 24),
    left(46, 445, '示范中的观察对象', 22, 700),
    left(46, 487, '相对于操作边界的位置', 22),
    left(46, 527, '换向前后的推进及短暂停留', 22),
    block(396, 261, 467, 261, 17),
    dotbox(480, 83, 419, 449, '#647d48', green),
    title(690, 119, '操作经验的可见证据', 24),
    tag(509, 155, 361, 89, '', white),
    left(528, 180, '情境线索', 21, 700, navy),
    left(528, 217, '讲解提到的观察位置', 22),
    block(689, 244, 689, 276, 13),
    tag(509, 276, 361, 90, '', white),
    left(528, 302, '行为线索', 21, 700, navy),
    left(528, 338, '交互点随时间的位移', 22),
    block(689, 366, 689, 397, 13),
    tag(509, 397, 361, 107, '', cream),
    left(528, 426, '待检验的经验关系', 21, 700, red),
    left(528, 471, '何时换向？在何处停留？', 22),
    block(902, 261, 967, 261, 17),
    title(1190, 106, '同一示范的两种描述', 24),
    tag(988, 137, 405, 57, '操作模式　' + t.decision.label, sky, 22, 700),
    title(1190, 237, '横向位移随时间的变化', 22),
    wave(1073, 278, 304, 150, t, 'd_proj', palette[0], '横向位移 / D', 3),
    lst(1198, 520, 'D 为图像对角线长度', 21),
    box(3, 558, 1434, 59, '#fdf0e3', 'none'),
    line(2, 558, 1438, 558),
    title(720, 587, '研究问题　从其他示范归纳的经验，能否改善对当前片段后续动作的预测？', 25),
  )
}
export function framework(st, frames) {
  const { t } = st
  return G(
    box(2, 2, 1436, 888),
    strip(2, 2, 1436, 54, '模块一　' + groupTitles('perception'), blue),
    dotbox(18, 74, 457, 263, '#3173a0', '#e4f0fa'),
    dotbox(491, 74, 465, 263, '#3173a0', '#e4f0fa'),
    dotbox(972, 74, 450, 263, '#3173a0', '#e4f0fa'),
    title(246, 105, 'A　' + steps[0]),
    title(723, 105, 'B　' + steps[1]),
    title(1197, 105, 'C　' + steps[2]),
    image(fillet, 35, 145, 204, 136),
    lst(137, 306, '操作示意', 20),
    tag(260, 144, 190, 47, '示范视频 V'),
    tag(260, 205, 190, 47, '时标讲解 D'),
    tag(260, 266, 190, 47, '画面字幕'),
    block(452, 212, 511, 212, 16),
    glyph(520, 141, 88, 156, t, 0, frames[0]),
    glyph(628, 141, 88, 156, t, 63, frames[3]),
    lst(618, 317, '交互点定位', 19),
    block(723, 215, 766, 215, 13),
    tag(773, 145, 158, 58, '首帧光流', white, 22, 600),
    block(852, 203, 852, 238, 12),
    tag(773, 238, 158, 57, '64 点轨迹', white, 22, 600),
    block(935, 216, 976, 216, 13),
    xy(1064, 152, 155, 113, t),
    tag(1246, 144, 154, 55, '局部图像', white, 21),
    tag(1246, 207, 154, 51, '轨迹特征', white, 21),
    tag(1246, 266, 154, 51, '操作模式', gold, 21, 700),
    line(2, 352, 1438, 352),
    line(2, 405, 1438, 405),
    tip(268, 378, '示范片段　⟨ Dᵢ , Pᵢ , ŷᵢ ⟩'),
    tip(1007, 378, '查询图像 I 及观测前缀 X'),
    box(3, 406, 708, 423, green, 'none'),
    box(713, 406, 724, 423, peach, 'none'),
    line(712, 405, 712, 889),
    letter(33, 434, 'A'),
    title(199, 436, steps[3], 22),
    letter(391, 434, 'B'),
    title(531, 436, steps[4], 22),
    dotbox(19, 462, 337, 292, '#668853', '#f8fbf5'),
    dotbox(375, 462, 320, 292, '#668853', '#f8fbf5'),
    miniGraph(66, 524, 0.98),
    lst(186, 705, '操作模式、情境及意图假设', 21),
    sequence(407, 506, 255, 38, posterior(t), state),
    lst(534, 575, '四态运动序列', 20),
    t.motion.dwell.map((v, i) =>
      G(
        disc(416 + 76 * i, 628, 19, state[i]),
        math(416 + 76 * i, 628, 'S' + (i + 1), 18),
        lst(416 + 76 * i, 672, fmt(v, 2), 19),
      ),
    ),
    lst(535, 716, '状态驻留时间 / s', 20),
    block(192, 745, 192, 779, 14),
    block(536, 745, 536, 779, 14),
    tag(62, 779, 588, 40, 'C　' + steps[5] + '　Gₜᵣ', blue, 22, 700),
    block(657, 798, 762, 798, 18),
    dotbox(733, 459, 266, 291, '#ad7348', '#fff9ee'),
    title(866, 434, 'B　' + steps[7], 22),
    networks(796, 492),
    title(866, 606, 'Fast-RUA', 24),
    tag(754, 638, 224, 42, '观测点编码', sky, 21),
    tag(754, 692, 224, 42, '未来相位查询', gold, 21),
    block(869, 774, 869, 744, 12),
    tag(770, 775, 230, 44, 'A　' + steps[6], white, 21, 700),
    block(980, 575, 1019, 575, 12),
    title(1216, 434, 'C　' + steps[8], 22),
    projected(1104, 524, 278, 162, st),
    tag(1057, 775, 333, 44, '输出　32 个未来位置', blue, 22, 700),
    strip(2, 833, 710, 57, '模块二　' + groupTitles('discovery'), '#dcecca'),
    strip(712, 833, 726, 57, '模块三　' + groupTitles('generation'), '#f9dac1'),
  )
}
export function perception({ t, train }, frames) {
  const m = t.motion,
    s = m.signatures
  const feat = [
    ['平均速率', fmt(m.speed.reduce((u, v) => u + v, 0) / 63, 4) + ' D/s'],
    ['横向幅度', fmt(s.lateral_amp, 4) + ' D'],
    ['往复频率', fmt(s.osc_freq_hz, 3) + ' Hz'],
    ['驻留比例', fmt(s.dwell_ratio * 100, 1) + '%'],
  ]
  const types = ['直线形', '锯齿形', '月牙形', '三角运条']
  return G(
    shell('模块一　' + groupTitles('perception'), steps.slice(0, 3), blue, 685, 529),
    left(23, 137, '输入　教学视频 ' + t.code, 22, 700),
    left(424, 137, '均匀抽帧（节选）', 21),
    [0, 21, 42, 63].map((k, i) =>
      G(
        glyph(40 + i * 155, 167, 105, 187, t, k, frames[i]),
        lst(93 + i * 155, 380, fmt(t.times[k], 2) + ' s', 20),
        i < 3 && arrow(149 + i * 155, 260, 189 + i * 155, 260, 2),
      ),
    ),
    box(27, 409, 622, 92, white, '#516372', 1.5, 5),
    left(44, 435, '原声转写　' + fmt(t.quote.start, 2) + '–' + fmt(t.quote.end, 2) + ' s', 20, 700),
    left(
      44,
      475,
      '“' +
        (t.quote.text.split('。').find((q) => q.includes('往一侧摆')) || t.quote.text)
          .split('，看到')[0]
          .slice(0, 25) +
        '。”',
      21,
    ),
    block(657, 310, 717, 310, 17),
    left(710, 137, '输入　首帧交互点 p₀ 及后续帧 Iₖ', 22, 700),
    title(843, 195, '首帧参照光流示意', 21),
    image(optical, 725, 200, 229, 228),
    math(732, 268, 'I₀', 21),
    math(732, 361, 'Iₖ', 21),
    math(845, 438, 'pₖ = p₀ + Δp₀ₖ', 25),
    block(951, 311, 992, 311, 13),
    title(1221, 192, '归一化交互点轨迹', 22),
    xy(1083, 232, 294, 161, t),
    lst(1073, 487, '光流以同一首帧为基准，在选定时窗内取 64 点。', 21),
    tip(208, 550, '时标讲解 Dᵢ'),
    tip(961, 550, '时序轨迹 Pᵢ'),
    title(213, 603, '局部运动特征', 23),
    feat.map(([k, v], i) =>
      G(
        box(30, 634 + i * 50, 365, 50, i % 2 ? '#f3f8fc' : white, '#697b86', 1),
        left(49, 659 + i * 50, k, 21, 600),
        left(217, 659 + i * 50, v, 21),
      ),
    ),
    block(402, 733, 460, 733, 16),
    tag(470, 634, 291, 50, '局部图像及轨迹采样点', white, 21),
    tag(470, 695, 291, 50, '时间相交的讲解', white, 21),
    block(614, 747, 614, 779, 13),
    tag(470, 780, 291, 54, '视觉语言模型判别', gold, 22, 700),
    block(769, 733, 822, 733, 16),
    title(1116, 602, '训练片段的模式分布', 23),
    types.map((name, i) => {
      const n = train.filter((r) => r.decision.label === name).length
      return G(
        left(849, 643 + i * 44, name, 21),
        box(
          959,
          630 + i * 44,
          n * 50,
          26,
          name === t.decision.label ? '#e9a055' : '#79a9cb',
          '#345068',
          1.5,
        ),
        left(969 + n * 50, 643 + i * 44, n + ' 窗', 19),
      )
    }),
    tag(841, 808, 552, 48, '输出　' + t.code + '　操作模式为' + t.decision.label, white, 22, 700),
  )
}
export function discovery({ t, labels }) {
  const m = t.motion,
    c = t.concept
  const role = (x, y, n, cap, color) => G(node(x, y, n, color, 30), lst(x, y + 55, cap, 20))
  return G(
    shell('模块二　' + groupTitles('discovery'), steps.slice(3, 6), green, 660, 530),
    left(22, 139, '输入　片段 ' + t.code + '　·　' + t.decision.label, 23, 700),
    inset(21, 202, 163, 151, '12 216 707 650'),
    lst(101, 378, '操作姿态示意', 19),
    tag(194, 178, 131, 60, '局部画面', white, 21),
    tag(194, 266, 131, 60, '示范讲解', white, 21),
    tag(194, 354, 131, 60, '交互点运动', white, 21),
    [208, 296, 384].map((y) => arrow(326, y, 355, y, 2.4)),
    dotbox(362, 160, 271, 271, '#606d82', '#fdfefe'),
    [
      ['姿态', c.posture_ctx],
      ['几何', c.geometry_ctx],
      ['相位', c.phase_ctx],
    ].map(([k, v], i) => G(left(384, 191 + i * 87, k, 21, 700, navy), left(384, 225 + i * 87, v, 22))),
    tag(27, 455, 606, 52, '情境归纳　' + c.scene, gold, 22, 700),
    left(685, 139, '输入　63 个位移区间的速率、方向及转角', 22, 700),
    title(865, 194, '四状态隐马尔可夫模型', 21),
    [0, 1, 2, 3].map((i) =>
      G(
        node(735 + 88 * i, 256, 'S' + (i + 1), state[i], 25),
        i < 3 &&
          G(
            arrow(761 + 88 * i, 250, 796 + 88 * i, 250, 1.8, ink, 9),
            arrow(796 + 88 * i, 264, 761 + 88 * i, 264, 1.8, ink, 9),
          ),
      ),
    ),
    block(865, 294, 865, 338, 16),
    sequence(706, 351, 323, 44, posterior(t), state),
    arrow(706, 409, 1031, 409, 1.6),
    left(703, 431, '0', 19),
    lst(864, 434, '时间 / s', 19),
    lst(1006, 432, fmt(m.duration, 2), 19),
    lst(868, 484, '逐区间最大后验状态', 20),
    block(1049, 317, 1090, 317, 14),
    title(1260, 195, '期望转移次数', 22),
    grid(1145, 246, 59, m.transitions, 1, true),
    tip(184, 550, '语义关系'),
    tip(910, 550, '驻留、行程及转移属性'),
    title(431, 602, '从示范证据构建有向关系', 23),
    arrow(106, 726, 245, 667),
    arrow(106, 747, 245, 799),
    arrow(307, 660, 544, 717),
    arrow(307, 799, 544, 738),
    arrow(605, 729, 771, 729),
    lst(174, 659, '归属', 19),
    lst(176, 803, '处于', 19),
    lst(425, 659, '体现', 19),
    lst(430, 806, '伴随', 19),
    lst(692, 703, '意图假设', 19),
    role(76, 737, '片段', t.code, white),
    role(276, 653, '模式', t.decision.label, blue),
    role(276, 809, '情境', c.scene.replace('情境', ''), green),
    role(575, 728, '动作', c.move, gold),
    role(802, 728, '意图', c.intent, '#f6b895'),
    line(917, 576, 917, 870, '#68825b', 2, '7 6'),
    title(1172, 602, '动作的运动基元组成', 23),
    ['状态', '运动基元', '驻留 / s', '行程 / D'].map((k, i) =>
      title([965, 1103, 1263, 1371][i], 650, k, 20),
    ),
    line(934, 670, 1414, 670, ink, 1.5),
    labels.map((v, i) =>
      G(
        disc(966, 700 + i * 47, 19, state[i]),
        math(966, 700 + i * 47, 'S' + (i + 1), 19),
        lst(1104, 700 + i * 47, v.name.replace('基元', ''), 20),
        lst(1261, 700 + i * 47, fmt(m.dwell[i], 2), 20),
        lst(1370, 700 + i * 47, fmt(m.travel[i], 3), 20),
      ),
    ),
  )
}
export function generation(st) {
  const { t } = st
  const m = t.motion,
    N = m.transitions.flat().reduce((x, y) => x + y, 0)
  const rows = m.transitions.map((r, i) => [
    m.dwell[i] / m.duration,
    m.travel[i],
    ...r.map((v) => v / N),
  ])
  return G(
    shell('模块三　' + groupTitles('generation'), steps.slice(6, 9), peach, 657, 526),
    left(25, 137, '输入　训练图谱 Gₜᵣ', 22, 700),
    left(354, 137, '逐条编码经验路径', 22),
    inset(32, 162, 143, 196, '837 86 644 891'),
    lst(252, 217, '有向关系', 21),
    lst(252, 314, '基元统计', 21),
    block(316, 217, 379, 217, 14),
    block(316, 314, 379, 314, 14),
    tag(391, 181, 238, 70, '语义路径词元', white, 22, 700),
    tag(391, 278, 238, 70, '运动属性向量', white, 22, 700),
    line(25, 372, 636, 372, navy, 1.4, '6 5'),
    math(117, 412, 'zᵢ ∈ ℝ²⁴', 28),
    lst(112, 472, '4 态 × 6 项', 20),
    rows.map((r, i) =>
      G(
        math(239 + i * 102, 397, 'S' + (i + 1), 21),
        r.map((v, j) => box(192 + i * 102 + j * 15, 417, 14, 50, state[i], ink, 1)),
        r.map((v, j) =>
          box(192 + i * 102 + j * 15, 467 - Math.sqrt(v) * 50, 14, Math.sqrt(v) * 50, navy, 'none'),
        ),
      ),
    ),
    lst(399, 494, '每态含驻留占比、行程及四项转移质量', 20),
    block(631, 219, 703, 219, 17),
    block(631, 315, 703, 315, 17),
    left(681, 137, '输入　经验路径、观测图像 I 及前缀 X', 22, 700),
    tag(712, 185, 260, 67, '图像及语义词元', white, 22),
    tag(712, 282, 260, 67, '24 维属性投影', white, 22),
    tag(712, 381, 260, 62, '32 个观测点编码', white, 21),
    tag(712, 456, 260, 52, '32 个相位查询', white, 21),
    arrow(972, 219, 1032, 219),
    arrow(972, 316, 1032, 316),
    arrow(972, 412, 1032, 412),
    arrow(972, 482, 1032, 482),
    box(1043, 172, 359, 338, '#fae6ac', ink, 2, 8),
    title(1222, 203, 'Fast-RUA-4B-SFT', 24),
    tag(1068, 236, 307, 49, '视觉语言前缀', white, 21),
    block(1220, 285, 1220, 310, 11),
    tag(1068, 310, 307, 56, '路径位置叠加属性', blue, 21, 700),
    block(1220, 366, 1220, 389, 10),
    tag(1068, 389, 307, 54, '拼接 64 个动作词元', blue, 21, 700),
    lst(1222, 478, '注入位置　语言层索引 27', 20),
    tip(160, 546, '观测序列 X'),
    tip(1035, 546, '末 32 个隐藏状态 H'),
    title(242, 604, '解码分量', 23),
    [
      ['末点及速度趋势', 'Aₖ', cream],
      ['三次 B 样条', 'Bₖ C', blue],
      ['逐点残差', '0.22 rₖ', green],
    ].map(([v, s, c], i) =>
      G(
        tag(36, 646 + i * 76, 225, 54, v, c, 21, 600),
        arrow(262, 673 + i * 76, 314, 673 + i * 76),
        tag(319, 646 + i * 76, 146, 54, '', white),
        math(392, 673 + i * 76, s, 26),
      ),
    ),
    line(465, 673, 500, 673),
    line(500, 673, 500, 825),
    line(465, 825, 500, 825),
    arrow(465, 749, 542, 749),
    disc(570, 749, 26, white),
    title(570, 749, '+', 31),
    block(596, 749, 641, 749, 14),
    tag(651, 636, 300, 221, '', white),
    title(801, 677, '输出　连续平面轨迹', 22),
    math(800, 739, 'Ŷ = A + BC + 0.22 R', 25),
    lst(802, 807, '32 个位置 × 2 个坐标', 21),
    block(955, 749, 1003, 749, 16),
    title(1215, 599, '留出片段　' + st.v.code, 22),
    label(1033, 641, '观测', history),
    label(1164, 641, '参照', actual, '8 5'),
    label(1294, 641, '预测', forecast),
    plot(
      1094,
      680,
      285,
      131,
      [
        { data: st.v.xy.slice(0, 32).map(([_, y], i) => [i + 1, y]), color: history },
        { data: st.v.xy.slice(31).map(([_, y], i) => [i + 32, y]), color: actual, dash: '8 5' },
        { data: [st.v.xy[31], ...st.p.pred].map(([_, y], i) => [i + 32, y]), color: forecast },
      ],
      {
        xl: '采样点序号',
        yl: '纵坐标  y / H',
        xdom: [1, 64],
        xt: 4,
        xd: 0,
        mark: [32, st.v.xy[31][1]],
      },
    ),
  )
}
export const figures = {
  overview: [1, 620, '操作经验的可观测性', intro],
  framework: [2, 892, '操作经验图谱引导的 Fast-RUA 动作生成框架', framework],
  perception: [3, 928, groupTitles('perception'), perception],
  discovery: [4, 928, groupTitles('discovery'), discovery],
  generation: [5, 928, groupTitles('generation'), generation],
}
export function drawPlate(topic, study, frames) {
  const [num, height, name, render] = figures[topic]
  return h(
    'svg',
    {
      xmlns: 'http://www.w3.org/2000/svg',
      width: 1440,
      height,
      viewBox: '0 0 1440 ' + height,
      role: 'img',
      'aria-label': name,
    },
    [h('title', null, name), box(0, 0, 1440, height, 'white', 'none'), render(study, frames)],
  )
}
