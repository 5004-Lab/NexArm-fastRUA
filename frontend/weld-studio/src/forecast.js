// Recalculate from coordinates; cached summary scores are never substituted for missing tracks.
export const avg = (a) => a.reduce((s, x) => s + x, 0) / a.length
const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1])
export const measures = [
  ['ade', 'ADE', '逐步欧氏距离的均值'],
  ['fde', 'FDE', '第 32 步欧氏距离'],
  ['rmse', 'RMSE', '逐步欧氏距离的均方根'],
  ['dtw', 'DTW / T', '累积欧氏代价最小的单调匹配路径，代价除以预测步数'],
  ['frechet', 'dF', '离散 Fréchet 距离，在所有保序匹配路径中取最大配对距离的最小值'],
  ['delta', 'Δv', '相邻预测点增量相对参考增量的平均偏差，含前缀末点'],
  ['p95', 'P95', '窗口内第 95 百分位距离，取最近秩'],
]
function valid(a) {
  return (
    Array.isArray(a) && a.length === 32 && a.every((p) => p?.length === 2 && p.every(Number.isFinite))
  )
}
export function score(points, ref) {
  if (!valid(points) || !valid(ref)) return null
  const e = points.map((p, i) => dist(p, ref[i]))
  const delta = points.map((p, i) =>
    dist(
      p.map((v, j) => v - ref[i][j]),
      i ? points[i - 1].map((v, j) => v - ref[i - 1][j]) : [0, 0],
    ),
  )
  const d = Array(33).fill(Infinity)
  const f = Array(33).fill(Infinity)
  f[0] = 0
  d[0] = 0
  for (const p of points) {
    let diag = f[0]
    f[0] = Infinity
    let prev = d[0]
    d[0] = Infinity
    for (let j = 1; j <= 32; j++) {
      const old = d[j]
      const cost = dist(p, ref[j - 1])
      const above = f[j]
      f[j] = Math.max(cost, Math.min(above, f[j - 1], diag))
      diag = above
      d[j] = cost + Math.min(old, d[j - 1], prev)
      prev = old
    }
  }
  return {
    e,
    ade: avg(e),
    fde: e.at(-1),
    rmse: Math.sqrt(avg(e.map((x) => x * x))),
    dtw: d[32] / 32,
    frechet: f[32],
    delta: avg(delta),
    p95: [...e].sort((a, b) => a - b)[30],
  }
}
export function compare(g, p, s) {
  if (!g || !p?.rows?.length) return null
  const byCode = new Map(g.rows.filter((r) => r.split === 'validation').map((r) => [r.code, r]))
  const refs = p.rows.map((r) => byCode.get(r.code))
  if (refs.some((r) => !r) || new Set(refs).size !== byCode.size || refs.length !== byCode.size)
    return null
  const groups = [...new Set(refs.map((r) => r.sha256))]
  if (
    !groups.length ||
    groups.some((k) => !k || g.rows.some((r) => r.split === 'train' && r.sha256 === k))
  )
    return null
  const summarize = (name, type, tracks) => {
    const windows = tracks.map((x, i) => score(x, refs[i].xy.slice(32)))
    if (windows.some((v) => !v)) return null
    const means = Object.fromEntries(measures.map(([k]) => [k, avg(windows.map((w) => w[k]))]))
    const perSource = groups.map((k) =>
      avg(windows.filter((_, i) => refs[i].sha256 === k).map((w) => w.ade)),
    )
    const omissions =
      groups.length < 2
        ? []
        : groups.map((k) => {
            const left = windows.filter((_, i) => refs[i].sha256 !== k)
            return left[0].e.map((_, j) => avg(left.map((w) => w.e[j])))
          })
    return { name, type, tracks, windows, perSource, omissions, macro: avg(perSource), ...means }
  }
  const model = summarize(
    '图条件策略',
    '图像、前缀、训练图',
    p.rows.map((r) => r.pred),
  )
  if (!model) return null
  const ablations = [
    model,
    summarize(
      '屏蔽运动编码',
      '相同权重，保留语义路径',
      p.rows.map((r) => r.words),
    ),
    summarize(
      '屏蔽全部图信息',
      '相同权重，移除图输入',
      p.rows.map((r) => r.off),
    ),
    summarize(
      '无图重训',
      '独立训练，不读取路径',
      p.rows.map((r) => r.independent),
    ),
  ].filter(Boolean)
  const all = [
    model,
    summarize(
      '末点保持',
      '前缀末点',
      refs.map((r) => Array(32).fill(r.xy[31])),
    ),
  ]
  for (const [id, name, type] of [
    ['Linear', '线性外推', '前缀'],
    ['MLP', 'MLP', '前缀'],
    ['GRU', 'GRU', '前缀'],
    ['Transformer', 'Transformer', '前缀'],
    ['NoSpline', '逐点回归', '前缀、相位'],
    ['ConditionalFlow', '条件流匹配', '前缀'],
    ['Qwen3VL_ZeroShot', 'Qwen3-VL', '图像、稀疏前缀，零样本'],
  ]) {
    const from = new Map((s.benchmarks?.[id]?.rows || []).map((r) => [r.code, r.pred]))
    const m = summarize(
      name,
      type,
      refs.map((r) => from.get(r.code)),
    )
    if (m) all.push(m)
  }
  for (const a of new Set([...all, ...ablations])) {
    a.wins = a.windows.filter((v, i) => v.ade < model.windows[i].ade).length
    a.diff = a.ade - model.ade
  }
  return { refs, groups, model, ablations, all, best: all.reduce((a, b) => (a.ade <= b.ade ? a : b)) }
}
