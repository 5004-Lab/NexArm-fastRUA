import { series } from './paper.js'
import { score } from './forecast.js'

export const contextRoot = '/fastrua/rl/static/teaching-context-02b/'
export const experiments = { test: '教学测试集', legacy: '先导光流案例', validation: '教学验证集' }
export const arms = {
  real: '局部情境',
  trend: '长时推进',
  crossed: '错配推进',
  multiscale: '多尺度续写',
  detail: '示范残差',
  scrambled: '错相残差',
  shuffled: '打乱续段',
  none: '独立无图',
  motion: '仅按运动检索',
  uncalibrated: '关闭在线校正',
  hold: '末点保持',
  velocity: '匀速外推',
  previous: '原图条件策略',
}
export const modes = { 1: '逐点更新', 4: '每 4 点更新', 32: '整段预测' }
const cache = new Map()
export async function contextData(split) {
  if (!Object.hasOwn(experiments, split)) throw Error('未知分组')
  if (!cache.has(split))
    cache.set(
      split,
      fetch(contextRoot + split + '.json')
        .then(async (r) => {
          if (!r.ok) throw Error('轨迹文件读取失败 ' + r.status)
          const d = await r.json()
          if (
            !d.references?.length ||
            !d.references.every(
              (x, i) =>
                x.xy.length === 64 &&
                x.matches.length === 32 &&
                x.times.length === 64 &&
                [1, 4, 32].every((h) => d.examples[h].real[i]?.length === 32),
            )
          )
            throw Error('轨迹版本不完整')
          return d
        })
        .catch((e) => {
          cache.delete(split)
          throw e
        }),
    )
  return cache.get(split)
}

export function sameWindow(data, r) {
  return (
    data?.references.findIndex(
      (t) =>
        t.code === r.code &&
        t.times.every((u, j) => Math.abs(u - r.times[j]) < 1e-6) &&
        t.xy.every(([x, y], j) => Math.hypot(x - r.xy[j][0], y - r.xy[j][1]) < 1e-6),
    ) ?? -1
  )
}

export function trackMeasures(r, p) {
  const ref = r.xy.slice(32)
  const length = (arr) =>
    arr.reduce((s, [x, y], i) => {
      const q = i ? arr[i - 1] : r.xy[31]
      return s + Math.hypot(x - q[0], y - q[1])
    }, 0)
  const extent = (points) =>
    Math.max(...points.map(([x, y]) => Math.hypot(x - r.xy[31][0], y - r.xy[31][1])))
  return {
    ...score(p, ref),
    reach: extent(p) / Math.max(1e-10, extent(ref)),
    length: length(p) / Math.max(1e-10, length(ref)),
  }
}

export function panels(r, pred, other, name, reference, method = '情境选取') {
  const tracks = [
    ['历史观测', r.xy.slice(0, 32), 4],
    [reference, r.xy.slice(32), 2],
    [name, other, 1],
    [method, pred, 0],
  ]
  const curves = (mode) =>
    tracks.map(([label, xy, k]) => {
      const history = k === 4
      const points = history ? xy : [r.xy[31], ...xy]
      return series(
        label,
        points.map(([x, y], i) =>
          mode === 2 ? [x, 1 - y] : [r.times[history ? i : i + 31], mode ? y : x],
        ),
        k,
        k === 2 ? { dash: '', width: 2.5 } : k === 0 ? { dash: '7 3', width: 2.1 } : {},
      )
    })
  return [
    {
      title: '平面轨迹',
      xlabel: 'x / W',
      ylabel: '1 − y / H',
      equal: true,
      marker: [r.xy[31][0], 1 - r.xy[31][1]],
      lines: curves(2),
    },
    ...['水平位置', '垂直位置'].map((title, i) => ({
      title,
      xlabel: '原片时间 / s',
      ylabel: i ? 'y / H' : 'x / W',
      lines: curves(i),
    })),
    {
      title: '逐点位置偏差',
      xlabel: '原片时间 / s',
      ylabel: '归一化距离',
      limits: [0, undefined],
      lines: tracks.slice(2).map(([label, xy, k]) =>
        series(
          label,
          trackMeasures(r, xy).e.map((v, i) => [r.times[32 + i], v]),
          k,
        ),
      ),
    },
  ]
}

export function directPanels(r, runs, index) {
  const armsToPlot = [runs.previous ? 'previous' : 'none', 'trend', 'multiscale']
  const pivot = r.xy[31]
  function project(pts) {
    return [pivot, ...pts].map(([x, y]) => [x - pivot[0], pivot[1] - y])
  }
  const truth = project(r.xy.slice(32))
  const cloud = [...truth, ...armsToPlot.flatMap((k) => project(runs[k][index]))]
  function range(j) {
    const vals = cloud.map((v) => v[j]),
      a = Math.min(...vals),
      b = Math.max(...vals),
      margin = Math.max((b - a) * 0.08, 1e-5)
    return [a - margin, b + margin]
  }
  return armsToPlot.map((k) => {
    const xy = runs[k][index]
    return {
      title: arms[k] + ' · ' + trackMeasures(r, xy).length.toFixed(2) + '×',
      xlabel: 'Δx / W',
      ylabel: '−Δy / H',
      equal: true,
      marker: [0, 0],
      domain: range(0),
      limits: range(1),
      lines: [
        series('后段参照', truth, 2, { dash: '', width: 2.1 }),
        series('整段预测', project(xy), 0, { dash: '8 3', width: 2.25 }),
      ],
    }
  })
}
