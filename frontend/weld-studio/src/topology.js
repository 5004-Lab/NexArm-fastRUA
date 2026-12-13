import { series } from './paper.js'
export const states = ['S1', 'S2', 'S3', 'S4']
const sum = (a) => a.reduce((x, y) => x + y, 0)
const mean = (a) => sum(a) / a.length
const labels = (a) => Array.from(new Set(a.map((r) => r.decision.label)))
const pointStyle = { onlyDots: true, r: 3.4 }
export function phase(r) {
  const m = r.motion,
    t = r.times.slice(1),
    speed = m.speed
  const panel = (title, ylabel, ys) => ({
    title,
    xlabel: '原片时间 / s',
    ylabel,
    lines: [
      series(
        title,
        t.map((x, i) => [x, ys[i]]),
      ),
    ],
  })
  return [
    panel('交互点速率', 'v / D·s⁻¹', speed),
    panel('离散曲率', 'κ / D⁻¹', m.curvature),
    {
      title: '运动相图',
      xlabel: 'v / D·s⁻¹',
      ylabel: 'κ / D⁻¹',
      lines: [
        series(
          '相轨迹',
          speed.map((x, i) => [x, m.curvature[i]]),
          1,
          { dots: true, width: 1, dash: '', r: 1.9 },
        ),
      ],
    },
    ...states.map((s, k) => ({
      title: s + ' 占用后验',
      xlabel: '原片时间 / s',
      ylabel: '状态概率',
      lines: [
        series(
          s,
          t.map((x, i) => [x, m.posterior[i][k]]),
          k,
          { dash: '' },
        ),
      ],
    })),
  ]
}
export function population(rows) {
  const groups = labels(rows)
  const stat = rows.map((r) => {
    const m = r.motion
    return [
      m.path / m.duration,
      Math.hypot(...r.xy[63].map((x, i) => (x - r.xy[0][i]) * [r.width, r.height][i])) /
        Math.hypot(r.width, r.height),
      ...m.dwell.map((v) => v / m.duration),
    ]
  })
  return [
    [0, 1, '速率与净位移', '平均速率 / D·s⁻¹', '净位移 / D'],
    [2, 3, '运动组成 Ⅰ', 'S1 时间占比', 'S2 时间占比'],
    [4, 5, '运动组成 Ⅱ', 'S3 时间占比', 'S4 时间占比'],
  ].map(([a, b, title, xlabel, ylabel]) => ({
    title,
    xlabel,
    ylabel,
    lines: groups.map((k, i) =>
      series(
        k,
        rows.flatMap((r, j) => (r.decision.label === k ? [[stat[j][a], stat[j][b]]] : [])),
        i,
        pointStyle,
      ),
    ),
  }))
}
export function occupation(rows) {
  const names = labels(rows)
  return {
    x: states,
    y: names.map((k) => k + ' · ' + rows.filter((r) => r.decision.label === k).length),
    values: names.map((k) =>
      states.map((_, j) =>
        mean(
          rows.filter((r) => r.decision.label === k).map((r) => r.motion.dwell[j] / r.motion.duration),
        ),
      ),
    ),
  }
}
export function transition(records) {
  return {
    x: states,
    y: states,
    values: states.map((_, i) => {
      const vector = states.map((_, j) => sum(records.map((r) => r.motion.transitions[i][j])))
      const z = sum(vector)
      return vector.map((v) => (z ? v / z : 0))
    }),
  }
}
export function spatial(r) {
  const x = r.xy.map((p) => p[0]),
    y = r.xy.map((p) => p[1])
  const bin = (arr, v, n) =>
    Math.min(
      n - 1,
      Math.floor((n * (v - Math.min(...arr))) / (Math.max(...arr) - Math.min(...arr) || 1)),
    )
  const grid = Array.from({ length: 6 }, () => Array(8).fill(0))
  r.motion.dt.forEach((dt, i) => {
    grid[bin(y, (y[i] + y[i + 1]) / 2, 6)][bin(x, (x[i] + x[i + 1]) / 2, 8)] += dt
  })
  return { x: grid[0].map((_, i) => 'x' + (i + 1)), y: grid.map((_, i) => 'y' + (i + 1)), values: grid }
}
export function degrees(g, split) {
  const counts = new Map(g.nodes.filter((n) => n.split === split).map((n) => [n.id, new Set()]))
  for (const e of g.edges)
    if (e.split === split && e.source !== e.target) {
      counts.get(e.source).add(e.target)
      counts.get(e.target).add(e.source)
    }
  const sizes = [...counts.values()].map((x) => x.size)
  const deg = [...new Set(sizes)].sort((a, b) => a - b)
  return [
    {
      title: '邻接度分布',
      xlabel: '非自邻居数',
      ylabel: '节点数',
      integer: true,
      lines: [
        series(
          '节点数',
          deg.map((k) => [k, sizes.filter((n) => n === k).length]),
          0,
          { dots: true, solid: true },
        ),
      ],
    },
    {
      title: '训练基元的似然收敛',
      xlabel: 'EM 迭代',
      ylabel: '对数似然',
      integer: true,
      lines: [
        series(
          '训练',
          g.kinetic.scores.map((s, i) => [i + 1, s]),
          2,
          { dash: '' },
        ),
      ],
    },
  ]
}
export function contrasts(g, p, metric, byLabel) {
  const items = p.rows.map((r) => ({
    ...r,
    label: g.rows.find((s) => s.code === r.code).decision.label,
  }))
  const groups = byLabel ? [...new Set(items.map((x) => x.label))] : items.map((x) => x.code)
  const methods = [
    ['model', '图条件'],
    ['control', '独立无图'],
    ['semantic', '仅语义'],
    ['without', '推理去图'],
    ['still', '末点持有'],
  ].filter(([k]) => items.every((r) => r[k]))
  const sets = groups.map((k) => items.filter((r) => (byLabel ? r.label : r.code) === k))
  return {
    x: methods.map((v) => v[1]),
    y: groups.map((k, i) => (byLabel ? k + ' · ' + sets[i].length : k)),
    values: sets.map((rows) => methods.map(([key]) => mean(rows.map((r) => r[key][metric])))),
  }
}
