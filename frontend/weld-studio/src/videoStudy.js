import { series } from './paper.js'
export const variants = [
  ['model', '图条件预测', 0],
  ['linear', '线性外推', 2],
  ['zero', '图输入置零', 1],
]
export const splits = { train: '训练', validation: '验证', review: '复核', excluded: '剔除' }
export const phase = {
  graph: '构建图谱',
  loading: '载入基座',
  training: '训练',
  validation: '验证',
  done: '已完成',
  failed: '训练失败',
}
const kind = {
  原片: 'video',
  窗口: 'phase',
  识别: 'experience',
  动作段: 'primitive',
  情境: 'context',
  基元: 'feature',
}
export function neighbourhood(g, r, start = 0) {
  const ids = new Set([r.video, r.id, r.label, ...r.context])
  r.parts.slice(start, start + 5).forEach((p, i) => {
    ids.add(r.id + '-' + (start + i))
    ids.add('p' + p.kind)
  })
  const nodes = g.nodes
    .filter((n) => ids.has(n.id))
    .map((n) => ({
      ...n,
      kind: kind[n.kind] || 'feature',
      name: n.kind === '窗口' ? '窗口' : n.name,
      value: n.kind === '窗口' ? r.index + 1 : n.kind === '动作段' ? n.start.toFixed(1) + ' s' : '',
      title:
        n.start != null
          ? n.start.toFixed(2) + ' – ' + n.end.toFixed(2) + ' s'
          : n.kind + ' · ' + n.name,
    }))
  const keys = new Map(nodes.map((n, i) => [n.id, i]))
  const links = g.edges
    .filter((e) => keys.has(e.source) && keys.has(e.target) && !['转移', '共现'].includes(e.relation))
    .map((e) => [keys.get(e.source), keys.get(e.target), e.relation])
  return { nodes, links, initial: keys.get(r.id) }
}
export function historyPanels(s) {
  const byStep = s.losses.map((a) => [a.step, a.loss])
  const panels = [
    {
      title: '轨迹损失',
      xlabel: '更新步 / Step',
      ylabel: 'Smooth L1',
      integer: true,
      lines: [
        series('单步', byStep, 4),
        series(
          '逐轮均值',
          s.history.map((a) => [a.step, a.loss]),
          0,
          { dots: true },
        ),
      ],
    },
  ]
  if (s.history.length)
    panels.push({
      title: '验证窗误差',
      xlabel: '训练轮 / Epoch',
      ylabel: 'ADE / L',
      integer: true,
      lines: variants.map(([k, name, c]) =>
        series(
          name,
          s.history.map((a) => [a.epoch, a[k].ade]),
          c,
          { dots: true },
        ),
      ),
    })
  return panels
}
export function trajectoryPanels(r) {
  const key = { model: 'pred', linear: 'baseline', zero: 'off' }
  const measured = r.points.slice(32)
  return [
    {
      title: '观测和轨迹续写',
      equal: true,
      xlabel: '纵向位移 / L',
      ylabel: '横向位移 / L',
      lines: [
        series('前段', r.points.slice(0, 32), 4),
        series('后段观测', r.points.slice(31), 3),
        ...variants.map(([k, title, i]) => series(title, [r.points[31], ...r[key[k]]], i)),
      ],
    },
    {
      title: '逐点误差',
      xlabel: '原片时刻 / s',
      ylabel: '欧氏距离 / L',
      lines: variants.map(([k, title, i]) =>
        series(
          title,
          r[key[k]].map(([x, y], j) => [
            r.times[j + 32],
            Math.hypot(x - measured[j][0], y - measured[j][1]),
          ]),
          i,
        ),
      ),
    },
  ]
}
// Equal weight for each source, then exact resampling over small source sets.
export function sourceMean(rows, k) {
  const byVideo = new Map()
  for (const r of rows) {
    if (!byVideo.has(r.video)) byVideo.set(r.video, [])
    byVideo.get(r.video).push(r[k].ade)
  }
  const mean = (a) => a.reduce((a, b) => a + b, 0) / a.length
  const a = Array.from(byVideo.values(), mean)
  let ci = null
  if (a.length >= 2 && a.length <= 5) {
    let b = [0]
    for (let j = 0; j < a.length; j++) b = b.flatMap((x) => a.map((v) => x + v / a.length))
    b.sort((x, y) => x - y)
    ci = [b[Math.floor(0.025 * b.length)], b[Math.ceil(0.975 * b.length) - 1]]
  }
  return { avg: mean(a), ci, n: a.length }
}
