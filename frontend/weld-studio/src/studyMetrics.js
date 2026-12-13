import { align } from './audit.js'
// The validation unit is the source, not a frame. Do not treat a missing
// measurement (e.g. amplitude for a straight stroke) as a measured zero.
export const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null)
export function quantile(a, p) {
  if (!a.length) return null
  const z = [...a].sort((x, y) => x - y),
    i = (z.length - 1) * p,
    j = Math.floor(i)
  return z[j] + (i - j) * (z[Math.ceil(i)] - z[j])
}
export function groupInterval(values) {
  const n = values.length
  if (n < 2) return null
  // Exact enumeration of the empirical bootstrap for up to five groups.
  if (n > 5) return null
  const stats = []
  function draw(i, s) {
    if (i === n) {
      stats.push(s / n)
      return
    }
    for (const v of values) draw(i + 1, s + v)
  }
  draw(0, 0)
  // The enumerated distribution is discrete. Take its inverse CDF directly.
  stats.sort((a, b) => a - b)
  return [0.025, 0.975].map((p) => stats[Math.ceil(p * stats.length) - 1])
}
export const fields = ['advance', 'amplitude', 'frequency', 'dwell']
export function standardizer(train) {
  return fields.map((key) => {
    const a = train.map((r) => r.features?.[key]).filter(Number.isFinite)
    const mu = mean(a) ?? 0,
      sd = Math.sqrt(mean(a.map((x) => (x - mu) ** 2)) ?? 0)
    return { key, n: a.length, mu, sd }
  })
}
export function batchRow(row, stats, source) {
  const z = [],
    mask = []
  for (const { key, mu, sd } of stats) {
    const value = row.features?.[key],
      valid = Number.isFinite(value)
    z.push(valid && sd > 0 ? (value - mu) / sd : 0)
    mask.push(+valid)
  }
  const records = (source?.document || []).filter((s) => s.start < row.end && s.end > row.start)
  return {
    id: row.id,
    video: row.video,
    start: row.start,
    end: row.end,
    x: row.x,
    z,
    mask,
    records,
    u: source && row.end > row.start ? align(row, source) : null,
    y: row.y,
  }
}
const dot = (x, w) => x.reduce((s, v, j) => s + v * w[j], 0)
const softmax = (q) => {
  const peak = Math.max(...q),
    p = q.map((v) => Math.exp(v - peak)),
    s = p.reduce((a, b) => a + b, 0)
  return p.map((v) => v / s)
}
// Deterministic small-data audit. No text tokens or file identifiers are predictors.
function fit(train, val, width, encode) {
  const tx = train.map(encode),
    vx = val.map(encode)
  const w = Array.from({ length: width }, () => tx[0].map(() => 0))
  const probability = (x) => softmax(w.map((row) => dot(x, row)))
  const loss = []
  for (let epoch = 0; epoch <= 120; epoch++) {
    const probs = tx.map(probability)
    loss.push([epoch, -mean(probs.map((p, i) => Math.log(Math.max(1e-15, p[train[i].y]))))])
    if (epoch === 120) break
    for (let k = 0; k < width; k++) {
      const dw = w[k].map(() => 0)
      for (let i = 0; i < tx.length; i++) {
        const error = (probs[i][k] - Number(train[i].y === k)) / tx.length
        for (let j = 0; j < dw.length; j++) dw[j] += error * tx[i][j]
      }
      for (let j = 0; j < dw.length; j++) w[k][j] -= 0.2 * dw[j]
    }
  }
  return {
    loss,
    pred: vx.map((x) => {
      const p = probability(x)
      return p.indexOf(Math.max(...p))
    }),
  }
}
export function evaluate(d) {
  const train = d.rows.filter((r) => r.split === 'train'),
    val = d.rows.filter((r) => r.split === 'validation')
  if (!train.length || !val.length) return null
  const sources = new Map((d.sources || []).map((s) => [s.id, s]))
  const group = (r) => sources.get(r.video)?.sha256 || r.video
  const trainSources = new Set(train.map(group))
  if (val.some((r) => trainSources.has(group(r))))
    return { issue: '训练集和验证集含同一原片，已暂停计算以避免数据泄漏。' }
  const stats = standardizer(train),
    K = d.classes.length
  const freq = d.classes.map((_, i) => train.filter((r) => r.y === i).length)
  const most = freq.indexOf(Math.max(...freq))
  function encode(r) {
    const { z, mask } = batchRow(r, stats)
    return [1, ...r.x.flat().map((x) => x / Math.sqrt(d.steps)), ...z, ...mask]
  }
  const models = [
    { title: '训练集多数类', pred: val.map(() => most) },
    { title: '仅轨迹', ...fit(train, val, K, (r) => encode(r).slice(0, 1 + 2 * d.steps)) },
    { title: '仅特征与掩码', ...fit(train, val, K, (r) => [1, ...encode(r).slice(1 + 2 * d.steps)]) },
    { title: '轨迹与特征', ...fit(train, val, K, encode) },
  ]
  if ([...train, ...val].every((r) => sources.has(r.video) && r.end > r.start)) {
    models.push({
      title: '轨迹、特征及时窗',
      ...fit(train, val, K, (r) => [...encode(r), ...align(r, sources.get(r.video)).flat()]),
    })
  }
  const ids = [...new Set(val.map(group))]
  for (const m of models) {
    m.correct = val.map((r, i) => +(m.pred[i] === r.y))
    m.count = m.correct.reduce((x, y) => x + y, 0)
    m.source = ids.map((id) => mean(m.correct.filter((v, i) => group(val[i]) === id)))
    m.average = mean(m.source)
    m.ci = groupInterval(m.source)
  }
  return { models, train, val, ids, stats }
}
export function measured(text) {
  const lines = text.trim().split(/\r?\n/)
  const header = 't_s,ref_x_mm,ref_y_mm,ref_z_mm,tcp_x_mm,tcp_y_mm,tcp_z_mm'
  if (lines.shift()?.replaceAll('"', '').trim() !== header) throw Error('表头应为 ' + header)
  if (lines.length < 2 || lines.length > 100000) throw Error('需提供 2 至 100000 行同时间戳记录')
  let last = -Infinity
  const points = lines.map((line, i) => {
    const a = line
      .split(',')
      .map((v) => v.trim().replace(/^"|"$/g, ''))
      .map((v) => (v.trim() ? Number(v) : NaN))
    if (a.length !== 7 || a.some((v) => !Number.isFinite(v)) || a[0] <= last)
      throw Error('第 ' + (i + 2) + ' 行无效，请检查数值和时间顺序。')
    last = a[0]
    const e = Math.hypot(...a.slice(1, 4).map((v, j) => v - a[4 + j]))
    if (!Number.isFinite(e)) throw Error('位移超出数值范围')
    return [...a, e]
  })
  const err = points.map((p) => p[7])
  return { points, ade: mean(err), fde: err.at(-1), p95: quantile(err, 0.95) }
}
