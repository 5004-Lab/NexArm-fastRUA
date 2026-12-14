import { panels } from './contextStudy.js'
import { disjoint } from './intentStudy.js'
import { series } from './paper.js'
export const root = '/fastrua/rl/static/teaching-audit-01/'
export const labels = {
  adaptive: '分时域校正',
  intent: '上版意图模型',
  chronos: 'Chronos-2',
  patch: 'PatchTST',
  linear: 'DLinear',
  kalman: '卡尔曼滤波',
  hold: '末点保持',
  velocity: '匀速外推',
  smooth: '去段内变化',
  shuffled: '时序错配',
  noGraph: '无跨片图谱',
  noPhase: '去停留门控',
  noPrior: '去外部先验',
  alternate: '替换先验',
}
export const sets = [
  ['基线对比', ['adaptive', 'intent', 'chronos', 'patch', 'linear', 'kalman', 'hold', 'velocity']],
  ['组件消融', ['adaptive', 'smooth', 'noPhase', 'noPrior', 'noGraph', 'shuffled', 'alternate']],
]
export function curves(r, b, i, k, ref, h) {
  const [p, other] = ['adaptive', k].map((m) => b.byWindow[m].xy[i])
  const charts = panels(r, p, other, labels[k], ref, labels.adaptive)
  for (const [j, mode] of [2, 0, 1].entries()) {
    charts[j].lines[2].data = disjoint(r, other, h, mode)
    charts[j].lines[3].data = disjoint(r, p, h, mode)
  }
  return charts
}
export function auditPlots(r, a) {
  return [
    ['back', '往返残差', '往返距离 / px', 1],
    ['sensitivity', '起点敏感度', '位移偏差 / px', 0],
  ].map(([key, title, ylabel, k]) => ({
    title,
    xlabel: '原片时间 / s',
    ylabel,
    limits: [0, undefined],
    lines: [
      series(
        title,
        a[key].slice(1).map((v, i) => [r.times[i + 1], v]),
        k,
        { dash: '' },
      ),
    ],
  }))
}
export function summary(rows) {
  const back = rows.flatMap((r) => r.back.slice(1)).sort((a, b) => a - b)
  return {
    total: back.length,
    median: back[Math.floor(back.length / 2)],
    worst: back.at(-1),
    over: back.filter((e) => e > 10).length,
    camera: rows.flatMap((v) => v.camera.slice(1)).filter(Number.isFinite).length,
  }
}
export function grouped(refs, d) {
  const groups = [[], []]
  refs.forEach((r, i) =>
    d.truth[i].forEach((t, j) => {
      const start = 31 + j * 4
      const missing = r.actual
        .slice(start + 1, start + 5)
        .some((time, k) => time <= r.actual[start + k])
      groups[+missing].push([t, d.byWindow.adaptive.phase[i][j]])
    }),
  )
  return groups
    .filter((g) => g.length)
    .map((g) => {
      const hit = g.filter(([a, b]) => a === 2 && b === 2).length
      const actual = g.filter(([a]) => a === 2).length
      const pred = g.filter(([, b]) => b === 2).length
      return { n: g.length, actual, pred, f1: (2 * hit) / Math.max(1, actual + pred) }
    })
}
