import { series } from './paper.js'
import { panels } from './contextStudy.js'

export const root = '/fastrua/rl/static/teaching-intent-01b/'
export const splits = { test: '教学测试集', legacy: '光流复核集', validation: '教学验证集' }
export const names = {
  intent: '意图引导',
  shuffled: '时序错配',
  none: '无图谱',
  prior: '上版情境策略',
  trend: '上版推进趋势',
  multi: '上版多尺度',
  ar: '自回归',
  local: '片内检索',
  noLocal: '去片内记忆',
  hold: '末点保持',
  velocity: '匀速外推',
  noIntent: '去意图分支',
  noTiming: '去时机分支',
  noExtent: '去范围损失',
  raw: '网络直接输出',
  unguided: '去阶段执行',
}
export const phases = ['推进', '换向', '停留']
export const horizons = { 4: '分段预测', 32: '整段预测' }
export async function loadIntent(split, directory = root) {
  if (!Object.hasOwn(splits, split)) throw Error('未知样本集')
  const res = await fetch(directory + split + '.json')
  if (!res.ok) throw Error('读取轨迹失败 ' + res.status)
  const d = await res.json()
  if (
    !d.references?.length ||
    !d.references.every(
      (r, i) =>
        r.xy.length === 64 &&
        r.times.length === 64 &&
        [4, 32].every(
          (h) =>
            d[h].truth[i].length === 8 &&
            Object.values(d[h].byWindow).every(
              (v) => v.xy[i].length === 32 && v.phase[i].length === 8,
            ),
        ),
    )
  )
    throw Error('实验数据不完整')
  return d
}

export function orderCases(d, h, k, sort, method = 'intent') {
  const arms = d[h].byWindow
  return d.references
    .map((r, i) => {
      const ade = (a) =>
        arms[a].xy[i].reduce(
          (total, [x, y], j) => total + Math.hypot(x - r.xy[32 + j][0], y - r.xy[32 + j][1]) / 32,
          0,
        )
      const e = ade(method)
      return { i, code: r.code, e, gain: ade(k) - e }
    })
    .sort((a, b) =>
      sort === 'loss'
        ? a.gain - b.gain
        : sort === 'gain'
          ? b.gain - a.gain
          : sort === 'error'
            ? b.e - a.e
            : a.i - b.i,
    )
}

// A feedback correction must not be drawn as a displacement made by the model.
export function disjoint(r, points, h, mode) {
  const out = []
  const point = ([x, y], i) => (mode === 2 ? [x, 1 - y] : [r.times[i], mode ? y : x])
  for (let i = 0; i < 32; i += h) {
    if (i) out.push(null)
    out.push(point(r.xy[i + 31], i + 31))
    for (let j = 0; j < h; j++) out.push(point(points[i + j], i + j + 32))
  }
  return out
}
export function figure(r, p, control, k, ref, h) {
  const charts = panels(r, p, control, names[k], ref, names.intent)
  for (const [n, mode] of [2, 0, 1].entries()) {
    charts[n].lines[2].data = disjoint(r, control, h, mode)
    charts[n].lines[3].data = disjoint(r, p, h, mode)
  }
  return charts
}
export function gallery(d, indices, h, k, ref) {
  const a = d[h].byWindow
  return indices.map((i) => {
    const r = d.references[i]
    const origin = r.xy[31]
    const relative = (pts) =>
      pts.map((p) => (p ? [p[0] - origin[0], p[1] - (1 - origin[1])] : null))
    return {
      title: r.code,
      xlabel: 'Δx / W',
      ylabel: '−Δy / H',
      equal: true,
      marker: [0, 0],
      lines: [
        series('历史', relative(r.xy.slice(0, 32).map(([x, y]) => [x, 1 - y])), 4),
        series(ref, relative(disjoint(r, r.xy.slice(32), 32, 2)), 2, { dash: '' }),
        series(names[k], relative(disjoint(r, a[k].xy[i], h, 2)), 1, { width: 1.8 }),
        series(names.intent, relative(disjoint(r, a.intent.xy[i], h, 2)), 0, { dash: '6 3' }),
      ],
    }
  })
}
export function direction(r, pred, h, j) {
  const t = j * 4
  const angle = (a, b) => {
    const dx = (b[0] - a[0]) * r.width,
      dy = (a[1] - b[1]) * r.height
    return Math.hypot(dx, dy) < 1e-6 ? null : (Math.atan2(dy, dx) * 180) / Math.PI
  }
  const x = angle(r.xy[31 + t], r.xy[35 + t])
  const y = angle(t % h === 0 ? r.xy[31 + t] : pred[t - 1], pred[t + 3])
  return { x, y, gap: x === null || y === null ? null : Math.abs(((x - y + 540) % 360) - 180) }
}
