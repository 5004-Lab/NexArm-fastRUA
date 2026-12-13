import { series } from './paper.js'
export const splits = { train: '训练', validation: '验证', review: '待审', excluded: '剔除' }
export const methods = {
  model: '图条件',
  control: '独立无图',
  semantic: '仅语义',
  without: '推理去图',
  still: '末点持有',
}
export function inventory(rows) {
  return Object.entries(splits).map(([k, name]) => {
    const a = rows.filter((r) => r.split === k)
    return [
      name,
      new Set(a.map((r) => r.sha256)).size,
      a.length,
      a.filter((r) => r.plan.tool === 'zoom').length,
      a.filter((r) => r.plan.first !== r.decision.label).length,
      a.filter((r) => r.quote).length,
    ]
  })
}
export function paths(g, code) {
  const nodes = new Map(g.nodes.map((n) => [n.id, n.name]))
  const a = new Map()
  for (const e of g.edges) {
    if (e.split !== 'train' || e.code === code) continue
    if (!a.has(e.code)) a.set(e.code, {})
    a.get(e.code)[e.relation] = nodes.get(e.target)
  }
  return [...a.entries()].map(([c, v]) => [
    c,
    v['手法归属'] ?? v['复核'],
    v['处于'],
    v['体现'],
    ...(g.kinetic ? [v['涉及']] : []),
    v['意图假设'],
  ])
}
// Map schema keys only when labelling a figure. Paths and exports retain source identifiers.
const graphTerm = (key) =>
  ({
    工艺边界: '物理约束',
    手法: '操作类别',
    手法归属: '类别归属',
    复核: '归类',
  })[key] ?? key

export function localGraph(g, r) {
  const map = {
    运动基元: 'track',
    工艺边界: 'condition',
    片段: 'video',
    手法: 'experience',
    情境: 'context',
    姿态情境: 'context',
    几何情境: 'context',
    相位情境: 'context',
    节律簇: 'track',
    动作: 'primitive',
    意图: 'text',
  }
  const edges = g.edges.filter((e) => e.code === r.code && e.relation !== '时序演化')
  const ids = new Set(edges.flatMap((e) => [e.source, e.target]))
  const ns = g.nodes.filter((n) => ids.has(n.id))
  const anchors = {
    工艺边界: [486, 478],
    片段: [82, 260],
    手法: [236, 82],
    情境: [224, 370],
    姿态情境: [348, 320],
    几何情境: [348, 405],
    相位情境: [348, 488],
    动作: [505, 250],
    节律簇: [648, 165],
    意图: [495, 68],
  }
  const nodes = ns.map((n) => ({
    kind: map[n.kind] || 'context',
    name:
      n.kind === '片段'
        ? n.name.split('-').slice(-2).join('-')
        : n.name.length > 6
          ? n.name.slice(0, 5) + '…'
          : n.name,
    title: graphTerm(n.kind) + ' · ' + n.name + ' · ' + n.codes.length + ' 个窗口',
    value: graphTerm(n.kind),
    anchor:
      n.kind === '运动基元'
        ? [798, 64 + 141 * (Number(n.name[1]) - 1)]
        : anchors[n.kind] || [360, 260],
    r: g.kinetic ? 49 : 65,
    codes: n.codes,
  }))
  return {
    nodes,
    links: edges.map((e) => [
      ns.findIndex((n) => n.id === e.source),
      ns.findIndex((n) => n.id === e.target),
      e.relation === '运动组成' ? e.dwell.toFixed(2) + ' s' : graphTerm(e.relation),
    ]),
  }
}
export function movement(r) {
  const t = r.times,
    xy = r.xy
  return ['水平位置', '垂直位置', '水平速度', '垂直速度'].map((title, k) => {
    const data = t.map((s, i) => {
      const j = k % 2
      const v =
        k < 2 ? xy[i][j] : !i || s === t[i - 1] ? null : (xy[i][j] - xy[i - 1][j]) / (s - t[i - 1])
      return [s, v]
    })
    return {
      title,
      xlabel: '原片时间 / s',
      ylabel: ['x / W', 'y / H', 'vₓ / W s⁻¹', 'vᵧ / H s⁻¹'][k],
      lines: [series(title, data, k, { dash: '' })],
    }
  })
}
export function curves(s) {
  const sets = [s, s.control]
  const train = {
    title: '逐步训练损失',
    xlabel: 'Step',
    ylabel: 'MSE',
    integer: true,
    lines: sets.flatMap((x, i) =>
      x?.losses?.length
        ? [
            series(
              ['图条件', '独立无图'][i],
              x.losses.map((d) => [d.step, d.loss]),
              i,
              { width: 1.6 },
            ),
          ]
        : [],
    ),
  }
  const panels = [train]
  if (s.history.length)
    for (const key of ['ade', 'fde']) {
      panels.push({
        title: '验证集 ' + key.toUpperCase(),
        xlabel: 'Epoch',
        ylabel: key.toUpperCase() + ' / 归一化坐标',
        integer: true,
        lines: Object.keys(methods).flatMap((k, i) => {
          const items = ((k === 'control' ? s.control : s)?.history || []).filter(
            (d) => d[k === 'control' ? 'model' : k],
          )
          return items.length
            ? [
                series(
                  methods[k],
                  items.map((d) => [d.epoch, d[k === 'control' ? 'model' : k][key]]),
                  i,
                  { solid: true, r: 3 },
                ),
              ]
            : []
        }),
      })
    }
  return panels
}
export function predictionPanels(r, p) {
  const seriesList = [
    ['前段', r.xy.slice(0, 32), 4],
    ['光流观测', r.xy.slice(32), 2],
    [methods.model, p.pred, 0],
    [methods.control, p.independent, 1],
    [methods.without, p.off, 3],
    [methods.semantic, p.words, 6],
  ]
  const base = r.xy[31]
  const reference = r.xy.slice(32)
  const lines = seriesList.filter((v) => v[1])
  const plot = (j) =>
    lines.map(([name, pts, i]) =>
      series(
        name,
        pts.map(([x, y], k) => (j === 2 ? [x, 1 - y] : [r.times[k + (i === 4 ? 0 : 32)], j ? y : x])),
        i,
        i === 2 ? { dash: '', width: 2.5 } : {},
      ),
    )
  return [
    { title: '画面平面轨迹', xlabel: 'x / W', ylabel: '1 − y / H', equal: true, lines: plot(2) },
    ...['水平位置', '垂直位置'].map((title, i) => ({
      title,
      xlabel: '原片时间 / s',
      ylabel: i ? 'y / H' : 'x / W',
      lines: plot(i),
    })),
    {
      title: '后段位置误差',
      xlabel: '原片时间 / s',
      ylabel: '欧氏距离',
      lines: [...lines.slice(2), [methods.still, Array(32).fill(base), 5]].map(([name, pts, j]) =>
        series(
          name,
          pts.map(([x, y], i) => [
            r.times[i + 32],
            Math.hypot(x - reference[i][0], y - reference[i][1]),
          ]),
          j,
        ),
      ),
    },
  ]
}

export function revisions(rows, split) {
  const batches = new Map()
  for (const r of rows) {
    if (r.split !== split) continue
    if (!batches.has(r.revision)) batches.set(r.revision, [])
    batches.get(r.revision).push(r)
  }
  const vocab = ['scene', 'move', 'intent'].map((k) => [k, new Set()])
  return Array.from(batches, ([id, group]) => {
    for (const [k, seen] of vocab) for (const r of group) seen.add(r.concept[k])
    return { id, codes: group.map((r) => r.code), sizes: vocab.map(([, seen]) => seen.size) }
  })
}
